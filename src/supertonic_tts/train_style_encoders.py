"""Training script for TTLStyleEncoder and DPStyleEncoder.

Trains both style encoders jointly against golden-dataset targets using a
combination of cosine-embedding loss and MSE loss.

Pipeline per step:
  1. Pass spectrogram through frozen SpeechEncoder → latent (B, lat_ch, T)
  2. Compress with TemporalLatentCompressor → (B, lat_ch×n_cb, T_lat)
  3. Sample a random crop mask (matching SpeechGenerator.sample_crop_mask)
  4. TTLStyleEncoder(compressed[:, :, seg_msk]) → pred_ttl
  5. DPStyleEncoder(compressed) → pred_dp
  6. loss = (cos + mse)(pred_ttl, target_ttl) + (cos + mse)(pred_dp, target_dp)

Usage
-----
python -m supertonic_tts.train_style_encoders \\
    --golden-dataset /data/golden_dataset/golden_dataset.jsonl \\
    --encoder encoder.pt \\
    --output-dir runs/style_encoders
"""
from __future__ import annotations

import argparse
import logging
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

import lightning
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from rich.logging import RichHandler

from supertonic_tts.data.dataset import (
    Batch,
    GoldenUtteranceDataset,
    UtteranceCollate,
)
from supertonic_tts.models.modules.duration.encoders import DPStyleEncoder
from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechEncoder
from supertonic_tts.models.modules.text_to_latent_encoding.encoders import TTLStyleEncoder
from supertonic_tts.models.modules.text_to_latent_encoding.temporal_compressor import (
    TemporalLatentCompressor,
)


_LOGGER = logging.getLogger("supertonic_tts.train_style_encoders")


def _load_speech_encoder(path: str) -> SpeechEncoder:
    """Load a SpeechEncoder from a standalone .pt or a Lightning .ckpt."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, SpeechEncoder):
        return obj
    # Compiled encoder: torch.compile wraps the module; unwrap _orig_mod
    if hasattr(obj, "_orig_mod") and isinstance(obj._orig_mod, SpeechEncoder):
        return obj._orig_mod
    if isinstance(obj, dict):
        # Lightning checkpoint — reconstruct model and extract encoder
        from supertonic_tts.lightning import SpeechAutoencoderModel
        model = SpeechAutoencoderModel.load_from_checkpoint(path, map_location="cpu")
        return model.encoder
    raise ValueError(
        f"Cannot load SpeechEncoder from {path!r}: unexpected type {type(obj).__name__}"
    )


# ---------------------------------------------------------------------------
# Terminal logging callback
# ---------------------------------------------------------------------------

class TerminalMetricsCallback(lightning.Callback):
    _KEYS = (
        "loss_ttl", "loss_dp", "loss_total",
        "val_loss_ttl", "val_loss_dp", "val_loss_total",
    )

    def __init__(self, log_every_n_steps: int = 200) -> None:
        self.log_every_n_steps = log_every_n_steps
        self._t_last: float = 0.0
        self._batches_since_log: int = 0
        self._total_batches: int = 0

    def on_train_batch_start(self, trainer, _pl_module, _batch, _batch_idx) -> None:  # type: ignore[override]
        if self._t_last == 0.0:
            self._t_last = time.perf_counter()

    def on_train_batch_end(self, trainer, _pl_module, _outputs, _batch, _batch_idx) -> None:  # type: ignore[override]
        self._batches_since_log += 1
        self._total_batches += 1
        if self._total_batches % self.log_every_n_steps != 0:
            return
        now = time.perf_counter()
        sps = (now - self._t_last) / max(self._batches_since_log, 1)
        self._t_last = now
        self._batches_since_log = 0
        m = trainer.callback_metrics
        parts = [
            f"epoch={trainer.current_epoch}  step={trainer.global_step + 1}",
            f"s/step={sps:.2f}",
        ]
        for key in self._KEYS:
            if key in m:
                parts.append(f"{key}={m[key]:.4f}")
        _LOGGER.info("  |  ".join(parts))

    def on_validation_epoch_end(self, trainer, _pl_module) -> None:  # type: ignore[override]
        m = trainer.callback_metrics
        parts = [f"[val] epoch={trainer.current_epoch}"]
        for key in self._KEYS:
            if key in m:
                parts.append(f"{key}={m[key]:.4f}")
        if len(parts) > 1:
            _LOGGER.info("  |  ".join(parts))


# ---------------------------------------------------------------------------
# Data module
# ---------------------------------------------------------------------------

class GoldenDataModule(lightning.LightningDataModule):
    def __init__(
        self,
        manifest_path: str | Path,
        val_split: float = 0.05,
        batch_size: int = 16,
        num_workers: int = 4,
        segment_size: int = 8192,
    ) -> None:
        super().__init__()
        self.manifest_path = Path(manifest_path)
        self.val_split = val_split
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.collate_fn = UtteranceCollate(segment_size=segment_size)
        self._train_ds: torch.utils.data.Dataset | None = None
        self._val_ds: torch.utils.data.Dataset | None = None

    def setup(self, stage: str | None = None) -> None:
        full_ds = GoldenUtteranceDataset(self.manifest_path)
        n_val = max(1, int(len(full_ds) * self.val_split))
        n_train = len(full_ds) - n_val
        self._train_ds, self._val_ds = random_split(
            full_ds,
            [n_train, n_val],
            generator=torch.Generator().manual_seed(42),
        )
        _LOGGER.info(
            "Golden dataset: %d train / %d val items", n_train, n_val
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self._train_ds,  # type: ignore[arg-type]
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self.collate_fn,
            num_workers=self.num_workers,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self._val_ds,  # type: ignore[arg-type]
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.collate_fn,
            num_workers=self.num_workers,
            drop_last=False,
        )


# ---------------------------------------------------------------------------
# Lightning module
# ---------------------------------------------------------------------------

class StyleEncoderModel(lightning.LightningModule):
    """Jointly trains TTLStyleEncoder and DPStyleEncoder against golden targets."""

    def __init__(
        self,
        encoder_path: str,
        # latent geometry — must match the SpeechEncoder that was trained
        lat_channels: int = 24,
        lat_n_codebooks: int = 6,
        # TTL style encoder architecture
        ttl_embed_dim: int = 256,
        ttl_ffnet_dim: int = 1024,
        ttl_n_style: int = 50,
        ttl_stl_dim: int = 256,
        ttl_n_cn_layers: int = 6,
        # DP style encoder architecture
        dp_embed_dim: int = 64,
        dp_ffnet_dim: int = 256,
        dp_n_style: int = 8,
        dp_stl_dim: int = 16,
        dp_n_cn_layers: int = 4,
        # crop length for TTL (must match SpeechGenerator.lat_crop_len)
        crop_len: int = 50,
        # optimiser
        learning_rate: float = 1e-4,
        betas: tuple[float, float] = (0.8, 0.99),
        lr_decay: float = 0.999875,
        grad_clip: float = 1.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        compressed_dim = lat_channels * lat_n_codebooks

        # Frozen speech encoder — loaded from .pt or Lightning .ckpt
        speech_encoder = _load_speech_encoder(encoder_path)
        speech_encoder.requires_grad_(False)
        speech_encoder.eval()
        self.speech_encoder = speech_encoder

        # Lossless compressor — no parameters
        self.temporal_compressor = TemporalLatentCompressor(
            input_dim=lat_channels,
            output_dim=compressed_dim,
        )

        # Trainable style encoders
        self.ttl_style_encoder = TTLStyleEncoder(
            input_dim=compressed_dim,
            embed_dim=ttl_embed_dim,
            ffnet_dim=ttl_ffnet_dim,
            n_style=ttl_n_style,
            stl_dim=ttl_stl_dim,
            n_cn_layers=ttl_n_cn_layers,
        )
        self.dp_style_encoder = DPStyleEncoder(
            input_dim=compressed_dim,
            embed_dim=dp_embed_dim,
            ffnet_dim=dp_ffnet_dim,
            n_style=dp_n_style,
            stl_dim=dp_stl_dim,
            n_cn_layers=dp_n_cn_layers,
        )

        self.crop_len = crop_len

    # ------------------------------------------------------------------
    # Checkpoint helpers — exclude frozen encoder to keep checkpoints small
    # ------------------------------------------------------------------

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        for key in list(checkpoint["state_dict"].keys()):
            if key.startswith("speech_encoder."):
                del checkpoint["state_dict"][key]

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        # Re-inject current encoder weights so Lightning's load_state_dict
        # finds all keys and doesn't error on the missing speech_encoder entries.
        for key, val in self.speech_encoder.state_dict().items():
            checkpoint["state_dict"][f"speech_encoder.{key}"] = val

    # ------------------------------------------------------------------
    # Crop mask (mirrors SpeechGenerator.sample_crop_mask)
    # ------------------------------------------------------------------

    def _sample_crop_mask(self, lat_msk: torch.Tensor) -> torch.Tensor:
        """(B, 1, T) → (T,) boolean mask selecting crop_len consecutive frames."""
        T = lat_msk.size(-1)
        min_len = int(lat_msk.sum(dim=-1).min().item())
        min_len = max(min_len, self.crop_len)
        idx = random.randint(0, min_len - self.crop_len)
        mask = torch.zeros(T, dtype=torch.bool, device=lat_msk.device)
        mask[idx : idx + self.crop_len] = True
        return mask

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    @staticmethod
    def _style_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.to(pred)
        loss_cos = 1.0 - F.cosine_similarity(pred, target, dim=-1).mean()
        loss_mse = F.mse_loss(pred, target)
        return loss_cos + loss_mse

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _forward(
        self, batch: Batch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (loss_ttl, loss_dp, loss_total)."""
        x_spect = batch.spect_sequence          # (B, n_mels, T_spect)
        target_ttl = batch.style_ttl            # (B, n_style_ttl, stl_dim_ttl)
        target_dp = batch.style_dp              # (B, n_style_dp,  stl_dim_dp)

        assert target_ttl is not None, "Batch is missing style_ttl — not a golden batch?"
        assert target_dp  is not None, "Batch is missing style_dp  — not a golden batch?"

        # Encode with frozen speech encoder
        with torch.no_grad():
            latent = self.speech_encoder(x_spect)                        # (B, lat_ch, T)
            compressed, lat_msk = self.temporal_compressor.compress(latent)  # (B, C, T_lat)

        # TTL: random-crop the latent before passing through the style encoder
        seg_msk = self._sample_crop_mask(lat_msk)                        # (T_lat,) bool
        pred_ttl = self.ttl_style_encoder(compressed[:, :, seg_msk])    # (B, n_style, stl_dim)

        # DP: full latent (no crop)
        pred_dp = self.dp_style_encoder(compressed)                      # (B, n_style, stl_dim)

        loss_ttl   = self._style_loss(pred_ttl, target_ttl)
        loss_dp    = self._style_loss(pred_dp,  target_dp)
        loss_total = loss_ttl + loss_dp
        return loss_ttl, loss_dp, loss_total

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def training_step(self, batch: Batch, _batch_idx: int) -> torch.Tensor:
        loss_ttl, loss_dp, loss_total = self._forward(batch)
        B = batch.spect_sequence.size(0)
        self.log_dict(
            {"loss_ttl": loss_ttl, "loss_dp": loss_dp, "loss_total": loss_total},
            batch_size=B,
            on_step=True,
            on_epoch=False,
        )
        return loss_total

    def validation_step(self, batch: Batch, _batch_idx: int) -> None:
        loss_ttl, loss_dp, loss_total = self._forward(batch)
        B = batch.spect_sequence.size(0)
        self.log_dict(
            {
                "val_loss_ttl":   loss_ttl,
                "val_loss_dp":    loss_dp,
                "val_loss_total": loss_total,
            },
            batch_size=B,
            prog_bar=True,
            sync_dist=True,
        )

    def configure_optimizers(self):
        params = (
            list(self.ttl_style_encoder.parameters())
            + list(self.dp_style_encoder.parameters())
        )
        optimizer = torch.optim.AdamW(
            params,
            lr=self.hparams.learning_rate,
            betas=self.hparams.betas,
        )
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=self.hparams.lr_decay
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
            "gradient_clip_val": self.hparams.grad_clip,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, ttl_path: str, dp_path: str) -> None:
        """Save each style encoder as a standalone .pt file."""
        torch.save(self.ttl_style_encoder, ttl_path)
        torch.save(self.dp_style_encoder, dp_path)
        _LOGGER.info("Saved TTL style encoder → %s", ttl_path)
        _LOGGER.info("Saved DP  style encoder → %s", dp_path)

    @staticmethod
    def load_ttl_encoder(path: str, map_location: str = "cpu") -> TTLStyleEncoder:
        return torch.load(path, weights_only=False, map_location=map_location)

    @staticmethod
    def load_dp_encoder(path: str, map_location: str = "cpu") -> DPStyleEncoder:
        return torch.load(path, weights_only=False, map_location=map_location)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train TTLStyleEncoder and DPStyleEncoder on golden-dataset targets",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ------------------------------------------------------------------ data
    data = parser.add_argument_group("data")
    data.add_argument(
        "--golden-dataset",
        dest="golden_dataset",
        type=Path,
        required=True,
        metavar="PATH",
        help="Path to golden_dataset.jsonl produced by generate_golden_dataset",
    )
    data.add_argument(
        "--val-split",
        type=float,
        default=0.05,
        help="Fraction of golden dataset held out for validation",
    )
    data.add_argument("--batch-size", type=int, default=16)
    data.add_argument("--num-workers", type=int, default=4)
    data.add_argument(
        "--segment-size",
        type=int,
        default=8192,
        help="Minimum padded audio length in the collator (samples)",
    )

    # ----------------------------------------------------------- speech encoder
    enc = parser.add_argument_group("speech encoder (frozen)")
    enc.add_argument(
        "--encoder",
        dest="encoder_path",
        type=str,
        required=True,
        metavar="PATH",
        help="Path to trained SpeechEncoder .pt file",
    )
    enc.add_argument(
        "--lat-channels",
        type=int,
        default=24,
        help="Uncompressed latent channels output by SpeechEncoder",
    )
    enc.add_argument(
        "--lat-n-codebooks",
        type=int,
        default=6,
        help="Temporal compression factor (compressed_dim = lat-channels × lat-n-codebooks)",
    )

    # ------------------------------------------------- TTL style encoder arch
    ttl = parser.add_argument_group("TTL style encoder architecture")
    ttl.add_argument("--ttl-embed-dim",   type=int, default=256)
    ttl.add_argument("--ttl-ffnet-dim",   type=int, default=1024)
    ttl.add_argument("--ttl-n-style",     type=int, default=50)
    ttl.add_argument("--ttl-stl-dim",     type=int, default=256)
    ttl.add_argument("--ttl-n-cn-layers", type=int, default=6)
    ttl.add_argument(
        "--crop-len",
        type=int,
        default=50,
        help="Number of compressed latent frames used as TTL input (must match "
             "SpeechGenerator lat_crop_len)",
    )

    # -------------------------------------------------- DP style encoder arch
    dp = parser.add_argument_group("DP style encoder architecture")
    dp.add_argument("--dp-embed-dim",   type=int, default=64)
    dp.add_argument("--dp-ffnet-dim",   type=int, default=256)
    dp.add_argument("--dp-n-style",     type=int, default=8)
    dp.add_argument("--dp-stl-dim",     type=int, default=16)
    dp.add_argument("--dp-n-cn-layers", type=int, default=4)

    # --------------------------------------------------------------- optimiser
    opt = parser.add_argument_group("optimiser")
    opt.add_argument("--learning-rate", type=float, default=1e-4)
    opt.add_argument("--lr-decay",      type=float, default=0.999875)
    opt.add_argument("--grad-clip",     type=float, default=1.0)

    # --------------------------------------------------------------- trainer
    tr = parser.add_argument_group("trainer")
    tr.add_argument("--max-epochs", type=int, default=200)
    tr.add_argument("--gpus",       type=int, default=1)
    tr.add_argument(
        "--precision",
        choices=("32", "16-mixed", "bf16-mixed"),
        default="bf16-mixed",
    )
    tr.add_argument("--accumulate-grad-batches", type=int, default=1)
    tr.add_argument(
        "--val-check-interval",
        type=int,
        default=500,
        metavar="STEPS",
        help="Run validation every N training steps",
    )
    tr.add_argument(
        "--compile",
        action="store_true",
        default=False,
        help="Apply torch.compile to both style encoders",
    )

    # ---------------------------------------------------------------- output
    out = parser.add_argument_group("output")
    out.add_argument("--output-dir", type=Path, required=True)
    out.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Resume training from a Lightning checkpoint",
    )
    out.add_argument(
        "--checkpoint-every-n-steps",
        type=int,
        default=1000,
        metavar="N",
    )

    # --------------------------------------------------------------- logging
    log = parser.add_argument_group("logging")
    log.add_argument("--wandb-project",  default=None)
    log.add_argument("--wandb-run-name", default=None)
    log.add_argument(
        "--terminal-log-every",
        type=int,
        default=100,
        metavar="N",
    )
    log.add_argument("--debug", action="store_true")

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(name)s: %(message)s",
        handlers=[RichHandler(rich_tracebacks=True, show_time=False)],
    )
    torch.set_float32_matmul_precision("high")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ data
    data_module = GoldenDataModule(
        manifest_path=args.golden_dataset,
        val_split=args.val_split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        segment_size=args.segment_size,
    )

    # ----------------------------------------------------------------- model
    model = StyleEncoderModel(
        encoder_path=str(args.encoder_path),
        lat_channels=args.lat_channels,
        lat_n_codebooks=args.lat_n_codebooks,
        ttl_embed_dim=args.ttl_embed_dim,
        ttl_ffnet_dim=args.ttl_ffnet_dim,
        ttl_n_style=args.ttl_n_style,
        ttl_stl_dim=args.ttl_stl_dim,
        ttl_n_cn_layers=args.ttl_n_cn_layers,
        dp_embed_dim=args.dp_embed_dim,
        dp_ffnet_dim=args.dp_ffnet_dim,
        dp_n_style=args.dp_n_style,
        dp_stl_dim=args.dp_stl_dim,
        dp_n_cn_layers=args.dp_n_cn_layers,
        crop_len=args.crop_len,
        learning_rate=args.learning_rate,
        lr_decay=args.lr_decay,
        grad_clip=args.grad_clip,
    )

    if args.compile:
        model.ttl_style_encoder = torch.compile(model.ttl_style_encoder)  # type: ignore[assignment]
        model.dp_style_encoder  = torch.compile(model.dp_style_encoder)   # type: ignore[assignment]
        _LOGGER.info("torch.compile applied to both style encoders")

    # --------------------------------------------------------------- callbacks
    best_ckpt = ModelCheckpoint(
        dirpath=args.output_dir / "checkpoints",
        filename="best-{epoch:04d}-{val_loss_total:.4f}",
        monitor="val_loss_total",
        mode="min",
        save_top_k=5,
        save_last=True,
    )
    periodic_ckpt = ModelCheckpoint(
        dirpath=args.output_dir / "checkpoints",
        filename="periodic-{step:07d}",
        every_n_train_steps=args.checkpoint_every_n_steps,
        save_top_k=-1,
    )
    callbacks = [
        best_ckpt,
        periodic_ckpt,
        LearningRateMonitor(logging_interval="step"),
        TerminalMetricsCallback(log_every_n_steps=args.terminal_log_every),
    ]

    # ---------------------------------------------------------------- logger
    if args.wandb_project:
        logger = WandbLogger(
            project=args.wandb_project,
            name=args.wandb_run_name,
            save_dir=str(args.output_dir),
        )
    else:
        logger = True  # default TensorBoard logger

    # --------------------------------------------------------------- trainer
    trainer = lightning.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu" if args.gpus > 0 else "cpu",
        devices=args.gpus if args.gpus > 0 else 1,
        precision=args.precision,
        accumulate_grad_batches=args.accumulate_grad_batches,
        val_check_interval=args.val_check_interval,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=10,
    )

    _LOGGER.info("Starting style encoder training — output dir: %s", args.output_dir)
    trainer.fit(
        model,
        datamodule=data_module,
        ckpt_path=str(args.resume_from) if args.resume_from else None,
    )

    # -------------------------------------------- export best style encoders
    if best_ckpt.best_model_path:
        _LOGGER.info("Loading best checkpoint: %s", best_ckpt.best_model_path)
        model = StyleEncoderModel.load_from_checkpoint(best_ckpt.best_model_path)

    model.save(
        str(args.output_dir / "ttl_style_encoder.pt"),
        str(args.output_dir / "dp_style_encoder.pt"),
    )


if __name__ == "__main__":
    main()
