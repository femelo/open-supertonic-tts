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
import os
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
    LatentBatch,
    LatentCollate,
    LatentDataset,
    UtteranceCollate,
)
from supertonic_tts.models.modules.duration.encoders import DPStyleEncoder
from supertonic_tts.models.modules.duration.duration_prediction import DurationPredictorWrapper
from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechEncoder
from supertonic_tts.models.modules.text_to_latent_encoding.encoders import TTLStyleEncoder
from supertonic_tts.models.modules.text_to_latent_encoding.batch_expander import BatchExpander
from supertonic_tts.models.modules.text_to_latent_encoding.latent_encoder import TextToLatentWrapper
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


def _style_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = target.to(pred)
    if target.dim() != pred.dim():
        target = target.view_as(pred)
    loss_cos = 1.0 - F.cosine_similarity(pred, target, dim=-1).mean()
    loss_mse = F.mse_loss(pred, target)
    return loss_cos + loss_mse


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
        # loss weights
        lambda_ttl: float = 0.975,
        # optimiser
        learning_rate: float = 1e-4,
        betas: tuple[float, float] = (0.8, 0.99),
        lr_decay: float = 0.999875,
        grad_clip: float = 1.0,
        warm_start_pt_dir: str | None = None,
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

        if warm_start_pt_dir is not None:
            ttl_se_path = os.path.join(warm_start_pt_dir, "ttl-style-encoder.pt")
            dp_se_path  = os.path.join(warm_start_pt_dir, "dp-style-encoder.pt")
            if os.path.exists(ttl_se_path) and os.path.exists(dp_se_path):
                self.ttl_style_encoder.load_state_dict(
                    torch.load(ttl_se_path, map_location="cpu", weights_only=False).state_dict()
                )
                self.dp_style_encoder.load_state_dict(
                    torch.load(dp_se_path, map_location="cpu", weights_only=False).state_dict()
                )
                _LOGGER.info(
                    "Warm-starting style encoders from %s/{ttl,dp}-style-encoder.pt",
                    warm_start_pt_dir,
                )
            else:
                _LOGGER.warning(
                    "warm_start_pt_dir=%s but ttl-style-encoder.pt / dp-style-encoder.pt "
                    "not found — starting from random init",
                    warm_start_pt_dir,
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

        loss_ttl   = _style_loss(pred_ttl, target_ttl)
        loss_dp    = _style_loss(pred_dp,  target_dp)
        loss_total = self.hparams.lambda_ttl * loss_ttl + (1.0 - self.hparams.lambda_ttl) * loss_dp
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
# CFM data module
# ---------------------------------------------------------------------------

class LatentDataModule(lightning.LightningDataModule):
    """Data module for CFM-based style encoder training on pre-computed latents."""

    def __init__(
        self,
        manifest_path: str | Path,
        val_split: float = 0.05,
        batch_size: int = 16,
        num_workers: int = 4,
        min_lat_frames: int = 50,
        cross_utterance: bool = False,
    ) -> None:
        super().__init__()
        self.manifest_path = Path(manifest_path)
        self.val_split = val_split
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.min_lat_frames = min_lat_frames
        self.cross_utterance = cross_utterance
        self._train_ds: torch.utils.data.Dataset | None = None
        self._val_ds:   torch.utils.data.Dataset | None = None

    def setup(self, stage: str | None = None) -> None:
        from torch.utils.data import random_split
        full_ds = LatentDataset(self.manifest_path, min_lat_frames=self.min_lat_frames, cross_utterance=self.cross_utterance)
        n_val   = max(1, int(len(full_ds) * self.val_split))
        n_train = len(full_ds) - n_val
        self._train_ds, self._val_ds = random_split(
            full_ds, [n_train, n_val],
            generator=torch.Generator().manual_seed(42),
        )
        _LOGGER.info("Latent dataset: %d train / %d val items", n_train, n_val)

    def train_dataloader(self):
        from torch.utils.data import DataLoader
        return DataLoader(
            self._train_ds,  # type: ignore[arg-type]
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=LatentCollate(),
            num_workers=self.num_workers,
            drop_last=True,
        )

    def val_dataloader(self):
        from torch.utils.data import DataLoader
        return DataLoader(
            self._val_ds,  # type: ignore[arg-type]
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=LatentCollate(),
            num_workers=self.num_workers,
            drop_last=False,
        )


# ---------------------------------------------------------------------------
# CFM Lightning module
# ---------------------------------------------------------------------------

class StyleEncoderTTLModel(lightning.LightningModule):
    """Trains only TTLStyleEncoder via frozen VFE flow-matching loss.

    The VectorFieldEstimator and TTLTextEncoder are loaded from ``pt_dir`` and
    kept frozen.  Only TTLStyleEncoder receives gradient updates.
    DPStyleEncoder and the DurationPredictor are not involved.

    Text transcriptions are **required** in every batch.

    To prevent phonetic leakage from the crop into the style embedding, the
    crop is time-reversed with probability 0.5 during training.  Timbre is
    time-invariant; phonetic sequence is not — so the frozen VFE cannot exploit
    any phonetic shortcut through the style encoder.

    The CFM loss is the masked L1 norm on non-crop frames (paper §3.2.4):
      L_TTL = E‖m·(v̂ − dz_t)‖₁
    """

    def __init__(
        self,
        pt_dir: str,
        # latent geometry — must match the SpeechEncoder that produced the latents
        lat_channels: int = 24,
        lat_n_codebooks: int = 6,
        # TTL style encoder architecture
        ttl_embed_dim: int = 256,
        ttl_ffnet_dim: int = 1024,
        ttl_n_style: int = 50,
        ttl_stl_dim: int = 256,
        ttl_n_cn_layers: int = 6,
        # training
        crop_len: int = 50,
        max_lat_frames: int | None = 900,
        max_txt_tokens: int | None = 900,
        lambda_golden: float = 100.0,
        encoder_path: str | None = None,
        learning_rate: float = 1e-4,
        betas: tuple[float, float] = (0.8, 0.99),
        lr_decay: float = 0.999875,
        grad_clip: float = 1.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        compressed_dim = lat_channels * lat_n_codebooks

        # ---- Frozen generation head (VFE + text encoder) --------------------
        lat_wrapper = TextToLatentWrapper()
        lat_wrapper.load_from_pt(pt_dir)

        _txt_emb_dim = lat_wrapper.text_encoder.text_encoder.char_embedder.embedding_dim
        _old_ba = lat_wrapper.bat_expander
        lat_wrapper.bat_expander = BatchExpander(
            expansion_factor=1,
            prob_both_uncond=0.0,
            prob_text_uncond=0.0,
            stl_emb_dim=_old_ba.stl_emb_dim,
            txt_emb_dim=_txt_emb_dim,
        )
        _LOGGER.info(
            "Replaced bat_expander: e_factor=1, uncond probs=0, txt_emb_dim=%d",
            _txt_emb_dim,
        )

        lat_wrapper.requires_grad_(False)
        lat_wrapper.eval()

        # ---- Trainable TTL style encoder only -------------------------------
        self.ttl_style_encoder = TTLStyleEncoder(
            input_dim=compressed_dim,
            embed_dim=ttl_embed_dim,
            ffnet_dim=ttl_ffnet_dim,
            n_style=ttl_n_style,
            stl_dim=ttl_stl_dim,
            n_cn_layers=ttl_n_cn_layers,
        )

        # Inject trainable encoder into the frozen wrapper.
        lat_wrapper.style_encoder = self.ttl_style_encoder

        # Warm-start from existing ttl-style-encoder.pt if present.
        ttl_se_path = os.path.join(pt_dir, "ttl-style-encoder.pt")
        if os.path.exists(ttl_se_path):
            self.ttl_style_encoder.load_state_dict(
                torch.load(ttl_se_path, map_location="cpu", weights_only=False).state_dict()
            )
            _LOGGER.info("Warm-starting TTL style encoder from %s", ttl_se_path)
        else:
            _LOGGER.info("No ttl-style-encoder.pt found in %s — using random init", pt_dir)

        self.lat_wrapper = lat_wrapper
        self.crop_len = crop_len
        self.max_lat_frames = max_lat_frames
        self.max_txt_tokens = max_txt_tokens
        self.lambda_golden = lambda_golden

        # Lossless compressor — no parameters
        self.temporal_compressor = TemporalLatentCompressor(
            input_dim=lat_channels,
            output_dim=compressed_dim,
        )

        # Optional frozen speech encoder for golden-batch interleaving
        self._golden_loader: DataLoader | None = None
        self._golden_iter = None
        self._golden_every: int = 3

        if encoder_path is not None:
            speech_encoder = _load_speech_encoder(encoder_path)
            speech_encoder.requires_grad_(False)
            speech_encoder.eval()
            self.speech_encoder: SpeechEncoder | None = speech_encoder
        else:
            self.speech_encoder = None

    # ------------------------------------------------------------------
    # Training hooks
    # ------------------------------------------------------------------

    def on_train_batch_start(self, batch, batch_idx) -> None:
        self.lat_wrapper.eval()
        if self.speech_encoder is not None:
            self.speech_encoder.eval()

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        for key in list(checkpoint["state_dict"].keys()):
            if key.startswith("speech_encoder."):
                del checkpoint["state_dict"][key]
            elif key.startswith("lat_wrapper."):
                if not key.startswith("lat_wrapper.style_encoder."):
                    del checkpoint["state_dict"][key]

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        for key, val in self.lat_wrapper.state_dict().items():
            full_key = f"lat_wrapper.{key}"
            if full_key not in checkpoint["state_dict"]:
                checkpoint["state_dict"][full_key] = val
        if self.speech_encoder is not None:
            for key, val in self.speech_encoder.state_dict().items():
                full_key = f"speech_encoder.{key}"
                if full_key not in checkpoint["state_dict"]:
                    checkpoint["state_dict"][full_key] = val

    # ------------------------------------------------------------------
    # Crop mask (mirrors SpeechGenerator.sample_crop_mask)
    # ------------------------------------------------------------------

    def _sample_crop_mask(self, lat_msk: torch.Tensor) -> torch.Tensor:
        T = lat_msk.size(-1)
        min_len = int(lat_msk.sum(dim=-1).min().item())
        min_len = max(min_len, self.crop_len)
        idx = random.randint(0, min_len - self.crop_len)
        mask = torch.zeros(T, dtype=torch.bool, device=lat_msk.device)
        mask[idx : idx + self.crop_len] = True
        return mask

    # ------------------------------------------------------------------
    # Golden-batch interleaving
    # ------------------------------------------------------------------

    def set_golden_loader(
        self, loader: DataLoader, golden_every: int = 3
    ) -> None:
        assert self.speech_encoder is not None, (
            "Pass encoder_path to StyleEncoderTTLModel.__init__ to enable golden interleaving"
        )
        self._golden_loader = loader
        self._golden_every = golden_every
        self._golden_iter = iter(loader)

    def _next_golden_batch(self) -> Batch:
        try:
            return next(self._golden_iter)  # type: ignore[arg-type]
        except StopIteration:
            self._golden_iter = iter(self._golden_loader)  # type: ignore[arg-type]
            return next(self._golden_iter)  # type: ignore[arg-type]

    def _forward_golden(self, batch: Batch) -> torch.Tensor:
        """Distillation loss on a golden batch — anchors TTL encoder to known-good targets."""
        assert batch.style_ttl is not None
        assert self.speech_encoder is not None and self.temporal_compressor is not None

        x_spect    = batch.spect_sequence.to(self.device)
        target_ttl = batch.style_ttl.to(self.device)

        with torch.no_grad():
            latent = self.speech_encoder(x_spect)
            compressed, lat_msk = self.temporal_compressor.compress(latent)

        seg_msk      = self._sample_crop_mask(lat_msk)
        latent_crop  = compressed[:, :, seg_msk]
        if self.training and torch.rand(1).item() > 0.5:
            latent_crop = latent_crop.flip(dims=[-1])
        pred_ttl = self.ttl_style_encoder(latent_crop)
        return _style_loss(pred_ttl, target_ttl)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _forward(self, batch: LatentBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (loss_cfm, loss_total)."""
        assert batch.txt_ids is not None, (
            "TTL training requires text transcriptions in every batch."
        )

        compressed = batch.latent
        lat_msk    = batch.lat_msk
        txt_ids    = batch.txt_ids
        txt_msk    = batch.txt_msk

        T_lat = compressed.size(-1)
        if self.max_lat_frames is not None and T_lat > self.max_lat_frames:
            min_valid = int(lat_msk.sum(dim=-1).min().item())
            max_start = min(T_lat - self.max_lat_frames,
                            max(0, min_valid - self.crop_len))
            start = random.randint(0, max_start) if max_start > 0 else 0
            end = start + self.max_lat_frames
            compressed = compressed[:, :, start:end]
            lat_msk    = lat_msk[:, :, start:end]
            T_lat      = compressed.size(-1)

        if self.max_txt_tokens is not None and txt_ids.size(1) > self.max_txt_tokens:
            txt_ids = txt_ids[:, :self.max_txt_tokens]
            txt_msk = txt_msk[:, :, :self.max_txt_tokens]

        if batch.style_latent is not None:
            # Cross-utterance: style comes from a different utterance of the same speaker.
            # Crop the reference latent for TTLStyleEncoder; use the full primary latent
            # for the VFE so the CFM loss covers every frame.
            style_compressed = batch.style_latent.to(compressed)
            style_lat_msk    = batch.style_lat_msk.to(compressed.device)
            style_seg_msk    = self._sample_crop_mask(style_lat_msk)
            latent_crop      = style_compressed[:, :, style_seg_msk]
            if self.training and torch.rand(1).item() > 0.5:
                latent_crop = latent_crop.flip(dims=[-1])
            # All-False seg_msk tells the VFE to process all T_lat frames and return them all.
            seg_msk     = torch.zeros(T_lat, dtype=torch.bool, device=compressed.device)
            noncrop_msk = lat_msk  # all valid frames participate in the loss
        else:
            # Same-utterance: crop from primary latent, exclude crop from VFE loss.
            seg_msk     = self._sample_crop_mask(lat_msk)
            latent_crop = compressed[:, :, seg_msk]
            # Time-reversal blindfold: timbre is time-invariant but phonetics are not.
            if self.training and torch.rand(1).item() > 0.5:
                latent_crop = latent_crop.flip(dims=[-1])
            noncrop_msk = lat_msk[:, :, ~seg_msk]

        v_hat, dz_t = self.lat_wrapper(
            txt_ids, compressed, seg_msk, txt_msk, lat_msk,
            latent_crop=latent_crop,
        )
        n_valid = noncrop_msk.sum() * v_hat.size(1)
        loss_cfm = (
            (v_hat - dz_t).abs() * noncrop_msk
        ).sum() / n_valid.clamp(min=1)

        return loss_cfm, loss_cfm  # loss_total == loss_cfm (no duration term)

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def training_step(self, batch: LatentBatch, _batch_idx: int) -> torch.Tensor:
        loss_cfm, loss_total = self._forward(batch)
        B = batch.latent.size(0)

        log_dict: dict[str, torch.Tensor] = {
            "loss_cfm": loss_cfm, "loss_total": loss_total,
        }
        if (self._golden_loader is not None and
                self.global_step % self._golden_every == 0):
            loss_golden = self._forward_golden(self._next_golden_batch())
            loss_total = loss_total + self.lambda_golden * loss_golden
            log_dict["loss_golden"] = loss_golden

        self.log_dict(log_dict, batch_size=B, on_step=True, on_epoch=False)
        return loss_total

    def validation_step(self, batch: LatentBatch, _batch_idx: int) -> None:
        loss_cfm, loss_total = self._forward(batch)
        B = batch.latent.size(0)
        self.log_dict(
            {"val_loss_cfm": loss_cfm, "val_loss_total": loss_total},
            batch_size=B, prog_bar=True, sync_dist=True,
        )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.ttl_style_encoder.parameters(),
            lr=self.hparams["learning_rate"],
            betas=self.hparams["betas"],
        )
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=self.hparams["lr_decay"]
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, ttl_path: str) -> None:
        torch.save(self.ttl_style_encoder, ttl_path)
        _LOGGER.info("Saved TTL style encoder → %s", ttl_path)

    @staticmethod
    def load_ttl_encoder(path: str, map_location: str = "cpu") -> TTLStyleEncoder:
        return torch.load(path, weights_only=False, map_location=map_location)


# ---------------------------------------------------------------------------
# TTL terminal logging
# ---------------------------------------------------------------------------

class TTLTerminalMetricsCallback(TerminalMetricsCallback):
    _KEYS = (
        "loss_cfm", "loss_golden", "loss_total",
        "val_loss_cfm", "val_loss_total",
    )


# ---------------------------------------------------------------------------
# DP mode — trains only DPStyleEncoder via frozen DurationPredictor
# ---------------------------------------------------------------------------

class StyleEncoderDPModel(lightning.LightningModule):
    """Trains only DPStyleEncoder via frozen DurationPredictor loss.

    The DurationPredictorWrapper is loaded from ``pt_dir`` and kept frozen.
    Only DPStyleEncoder receives gradient updates.
    No VFE, no text-to-latent path, no crop — the full compressed latent is
    passed directly to the style encoder and then to the duration predictor.
    """

    def __init__(
        self,
        pt_dir: str,
        lat_channels: int = 24,
        lat_n_codebooks: int = 6,
        dp_embed_dim: int = 64,
        dp_ffnet_dim: int = 256,
        dp_n_style: int = 8,
        dp_stl_dim: int = 16,
        dp_n_cn_layers: int = 4,
        max_lat_frames: int | None = 900,
        max_txt_tokens: int | None = 900,
        learning_rate: float = 1e-4,
        betas: tuple[float, float] = (0.8, 0.99),
        lr_decay: float = 0.999875,
        grad_clip: float = 1.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        compressed_dim = lat_channels * lat_n_codebooks

        dur_wrapper = DurationPredictorWrapper()
        dur_wrapper.load_from_pt(pt_dir)
        dur_wrapper.requires_grad_(False)
        dur_wrapper.eval()

        self.dp_style_encoder = DPStyleEncoder(
            input_dim=compressed_dim,
            embed_dim=dp_embed_dim,
            ffnet_dim=dp_ffnet_dim,
            n_style=dp_n_style,
            stl_dim=dp_stl_dim,
            n_cn_layers=dp_n_cn_layers,
        )
        dur_wrapper.style_encoder = self.dp_style_encoder

        dp_se_path = os.path.join(pt_dir, "dp-style-encoder.pt")
        if os.path.exists(dp_se_path):
            self.dp_style_encoder.load_state_dict(
                torch.load(dp_se_path, map_location="cpu", weights_only=False).state_dict()
            )
            _LOGGER.info("Warm-starting DP style encoder from %s", dp_se_path)
        else:
            _LOGGER.info("No dp-style-encoder.pt found in %s — using random init", pt_dir)

        self.dur_wrapper = dur_wrapper
        self.max_lat_frames = max_lat_frames
        self.max_txt_tokens = max_txt_tokens

        self.temporal_compressor = TemporalLatentCompressor(
            input_dim=lat_channels,
            output_dim=compressed_dim,
        )

    def on_train_batch_start(self, batch, batch_idx) -> None:
        self.dur_wrapper.eval()

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        for key in list(checkpoint["state_dict"].keys()):
            if key.startswith("dur_wrapper.") and not key.startswith("dur_wrapper.style_encoder."):
                del checkpoint["state_dict"][key]

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        for key, val in self.dur_wrapper.state_dict().items():
            full_key = f"dur_wrapper.{key}"
            if full_key not in checkpoint["state_dict"]:
                checkpoint["state_dict"][full_key] = val

    def _forward(self, batch: LatentBatch) -> torch.Tensor:
        assert batch.txt_ids is not None, "DP training requires text transcriptions."
        compressed = batch.latent
        lat_msk    = batch.lat_msk
        gt_dur     = batch.duration
        txt_ids    = batch.txt_ids
        txt_msk    = batch.txt_msk

        T_lat = compressed.size(-1)
        if self.max_lat_frames is not None and T_lat > self.max_lat_frames:
            compressed = compressed[:, :, :self.max_lat_frames]
            lat_msk    = lat_msk[:, :, :self.max_lat_frames]

        if self.max_txt_tokens is not None and txt_ids.size(1) > self.max_txt_tokens:
            txt_ids = txt_ids[:, :self.max_txt_tokens]
            txt_msk = txt_msk[:, :, :self.max_txt_tokens]

        pred_dur = self.dur_wrapper(txt_ids, compressed, txt_msk)
        return F.l1_loss(
            pred_dur.clamp(min=1e-3).log(),
            gt_dur.to(compressed).clamp(min=1e-3).log(),
        )

    def training_step(self, batch: LatentBatch, _batch_idx: int) -> torch.Tensor:
        loss_dur = self._forward(batch)
        self.log("loss_dur", loss_dur, batch_size=batch.latent.size(0), on_step=True, on_epoch=False)
        return loss_dur

    def validation_step(self, batch: LatentBatch, _batch_idx: int) -> None:
        loss_dur = self._forward(batch)
        self.log("val_loss_dur", loss_dur, batch_size=batch.latent.size(0), prog_bar=True, sync_dist=True)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.dp_style_encoder.parameters(),
            lr=self.hparams["learning_rate"],
            betas=self.hparams["betas"],
        )
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=self.hparams["lr_decay"]
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def save(self, dp_path: str) -> None:
        torch.save(self.dp_style_encoder, dp_path)
        _LOGGER.info("Saved DP style encoder → %s", dp_path)

    @staticmethod
    def load_dp_encoder(path: str, map_location: str = "cpu") -> DPStyleEncoder:
        return torch.load(path, weights_only=False, map_location=map_location)


class DPTerminalMetricsCallback(TerminalMetricsCallback):
    _KEYS = ("loss_dur", "val_loss_dur")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train TTLStyleEncoder and DPStyleEncoder",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ------------------------------------------------------------------ mode
    parser.add_argument(
        "--mode",
        choices=("distill", "ttl", "dp"),
        default="distill",
        help=(
            "distill: train both style encoders against golden-dataset targets; "
            "ttl: train only TTLStyleEncoder via frozen VFE flow-matching loss "
            "(uses time-reversal crop blindfold, ground-truth duration is implicit); "
            "dp: train only DPStyleEncoder via frozen DurationPredictor log-L1 loss"
        ),
    )

    # ------------------------------------------------------------------ data
    data = parser.add_argument_group("data (distill mode)")
    data.add_argument(
        "--golden-dataset",
        dest="golden_dataset",
        type=Path,
        default=None,
        metavar="PATH",
        help="Path to golden_dataset.jsonl produced by generate_golden_dataset "
             "(required for distill mode; optional for cfm mode — interleaves golden "
             "batches every --golden-every steps to prevent embedding-space drift)",
    )
    data.add_argument(
        "--golden-every",
        type=int,
        default=3,
        metavar="N",
        help="Inject a golden batch every N training steps "
             "(ttl mode with --golden-dataset)",
    )

    cfm_data = parser.add_argument_group("data (ttl / dp mode)")
    cfm_data.add_argument(
        "--latent-dataset",
        dest="latent_dataset",
        type=Path,
        default=None,
        metavar="PATH",
        help="Path to latents_dataset.jsonl produced by precompute_latents.py "
             "(required for ttl / dp mode)",
    )
    cfm_data.add_argument(
        "--pt-dir",
        dest="pt_dir",
        type=Path,
        default=None,
        metavar="PATH",
        help="Directory with frozen PT modules: ttl_encoder.pt, dur_predictor.pt "
             "(required for ttl / dp mode)",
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
    enc = parser.add_argument_group("speech encoder (frozen, distill mode only)")
    enc.add_argument(
        "--encoder",
        dest="encoder_path",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to trained SpeechEncoder .pt file (required for distill mode)",
    )
    enc.add_argument(
        "--warm-start-pt-dir",
        type=Path,
        default=None,
        metavar="PATH",
        help="Directory containing ttl-style-encoder.pt and dp-style-encoder.pt to "
             "warm-start from before distill training (optional)",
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

    # ------------------------------------------- distill loss weights
    dloss = parser.add_argument_group("loss weights (distill mode)")
    dloss.add_argument(
        "--lambda-ttl",
        type=float,
        default=0.975,
        help="Weight w for the TTL loss; DP loss gets (1 - w). "
             "Range [0, 1]. Default 0.975 weights TTL much more heavily than DP.",
    )

    # ---------------------------------------- ttl / dp mode options
    td = parser.add_argument_group("ttl / dp mode options")
    td.add_argument(
        "--lambda-golden",
        type=float,
        default=100.0,
        help="Weight for the golden distillation loss when --golden-dataset is used (ttl mode)",
    )
    td.add_argument(
        "--cross-utterance",
        action="store_true",
        default=False,
        help=(
            "ttl mode: feed a second latent from the same speaker into TTLStyleEncoder "
            "instead of a crop from the primary latent, allowing the VFE to use all frames "
            "(requires speaker_id in the latent dataset)"
        ),
    )
    td.add_argument(
        "--min-lat-frames",
        type=int,
        default=50,
        help="Minimum compressed-latent frames; shorter items are dropped from the dataset",
    )
    td.add_argument(
        "--max-lat-frames",
        type=int,
        default=900,
        help="Window latents longer than this many frames (must be < VFE max_positions=1000; "
             "set to 0 to disable)",
    )
    td.add_argument(
        "--max-txt-tokens",
        type=int,
        default=900,
        help="Truncate text token sequences longer than this (must be < VFE max_positions=1000; "
             "set to 0 to disable)",
    )

    # --------------------------------------------------------------- optimiser
    opt = parser.add_argument_group("optimiser")
    opt.add_argument("--learning-rate", type=float, default=1e-4)
    opt.add_argument("--lr-decay",      type=float, default=0.999875)
    opt.add_argument("--grad-clip",     type=float, default=1.0)

    # --------------------------------------------------------------- trainer
    tr = parser.add_argument_group("trainer")
    tr.add_argument("--max-epochs", type=int, default=10)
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

def _build_trainer(args: argparse.Namespace, callbacks: list) -> lightning.Trainer:
    if args.wandb_project:
        logger = WandbLogger(
            project=args.wandb_project,
            name=args.wandb_run_name,
            save_dir=str(args.output_dir),
        )
    else:
        logger = True
    return lightning.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu" if args.gpus > 0 else "cpu",
        devices=args.gpus if args.gpus > 0 else 1,
        precision=args.precision,
        accumulate_grad_batches=args.accumulate_grad_batches,
        gradient_clip_val=args.grad_clip,
        val_check_interval=args.val_check_interval,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=10,
    )


def _build_checkpoints(args: argparse.Namespace, monitor: str = "val_loss_total"):
    best_ckpt = ModelCheckpoint(
        dirpath=args.output_dir / "checkpoints",
        filename=f"best-{{epoch:04d}}-{{{monitor}:.4f}}",
        monitor=monitor,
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
    return best_ckpt, periodic_ckpt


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

    # ================================================================ distill
    if args.mode == "distill":
        if args.golden_dataset is None:
            parser.error("--golden-dataset is required for --mode distill")
        if args.encoder_path is None:
            parser.error("--encoder is required for --mode distill")

        data_module = GoldenDataModule(
            manifest_path=args.golden_dataset,
            val_split=args.val_split,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            segment_size=args.segment_size,
        )
        model: StyleEncoderModel | StyleEncoderTTLModel | StyleEncoderDPModel = StyleEncoderModel(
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
            lambda_ttl=args.lambda_ttl,
            learning_rate=args.learning_rate,
            lr_decay=args.lr_decay,
            grad_clip=args.grad_clip,
            warm_start_pt_dir=str(args.warm_start_pt_dir) if args.warm_start_pt_dir else None,
        )
        if args.compile:
            model.ttl_style_encoder = torch.compile(model.ttl_style_encoder)  # type: ignore[assignment]
            model.dp_style_encoder  = torch.compile(model.dp_style_encoder)   # type: ignore[assignment]
            _LOGGER.info("torch.compile applied to both style encoders")

        terminal_cb = TerminalMetricsCallback(log_every_n_steps=args.terminal_log_every)
        ckpt_cls = StyleEncoderModel

    # ================================================================ ttl
    elif args.mode == "ttl":
        if args.latent_dataset is None:
            parser.error("--latent-dataset is required for --mode ttl")
        if args.pt_dir is None:
            parser.error("--pt-dir is required for --mode ttl")

        ttl_encoder_path: str | None = args.encoder_path
        if args.golden_dataset is not None and ttl_encoder_path is None:
            ttl_encoder_path = str(args.pt_dir / "speech-encoder.pt")

        data_module = LatentDataModule(
            manifest_path=args.latent_dataset,
            val_split=args.val_split,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            min_lat_frames=args.min_lat_frames,
            cross_utterance=args.cross_utterance,
        )
        model = StyleEncoderTTLModel(
            pt_dir=str(args.pt_dir),
            lat_channels=args.lat_channels,
            lat_n_codebooks=args.lat_n_codebooks,
            ttl_embed_dim=args.ttl_embed_dim,
            ttl_ffnet_dim=args.ttl_ffnet_dim,
            ttl_n_style=args.ttl_n_style,
            ttl_stl_dim=args.ttl_stl_dim,
            ttl_n_cn_layers=args.ttl_n_cn_layers,
            crop_len=args.crop_len,
            max_lat_frames=args.max_lat_frames if args.max_lat_frames > 0 else None,
            max_txt_tokens=args.max_txt_tokens if args.max_txt_tokens > 0 else None,
            lambda_golden=args.lambda_golden,
            encoder_path=ttl_encoder_path,
            learning_rate=args.learning_rate,
            lr_decay=args.lr_decay,
            grad_clip=args.grad_clip,
        )
        if args.compile:
            model.ttl_style_encoder = torch.compile(model.ttl_style_encoder)  # type: ignore[assignment]
            _LOGGER.info("torch.compile applied to TTL style encoder")

        if args.golden_dataset is not None:
            golden_ds = GoldenUtteranceDataset(args.golden_dataset)
            golden_loader = DataLoader(
                golden_ds,
                batch_size=args.batch_size,
                shuffle=True,
                collate_fn=UtteranceCollate(segment_size=args.segment_size),
                num_workers=args.num_workers,
                drop_last=False,
            )
            model.set_golden_loader(golden_loader, golden_every=args.golden_every)
            _LOGGER.info(
                "Golden dataset: %s  (interleaving every %d steps, λ_golden=%.3f)",
                args.golden_dataset, args.golden_every, args.lambda_golden,
            )

        terminal_cb = TTLTerminalMetricsCallback(log_every_n_steps=args.terminal_log_every)
        ckpt_cls = StyleEncoderTTLModel

    # ================================================================ dp
    else:
        if args.latent_dataset is None:
            parser.error("--latent-dataset is required for --mode dp")
        if args.pt_dir is None:
            parser.error("--pt-dir is required for --mode dp")

        data_module = LatentDataModule(
            manifest_path=args.latent_dataset,
            val_split=args.val_split,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            min_lat_frames=args.min_lat_frames,
        )
        model = StyleEncoderDPModel(
            pt_dir=str(args.pt_dir),
            lat_channels=args.lat_channels,
            lat_n_codebooks=args.lat_n_codebooks,
            dp_embed_dim=args.dp_embed_dim,
            dp_ffnet_dim=args.dp_ffnet_dim,
            dp_n_style=args.dp_n_style,
            dp_stl_dim=args.dp_stl_dim,
            dp_n_cn_layers=args.dp_n_cn_layers,
            max_lat_frames=args.max_lat_frames if args.max_lat_frames > 0 else None,
            max_txt_tokens=args.max_txt_tokens if args.max_txt_tokens > 0 else None,
            learning_rate=args.learning_rate,
            lr_decay=args.lr_decay,
            grad_clip=args.grad_clip,
        )
        if args.compile:
            model.dp_style_encoder = torch.compile(model.dp_style_encoder)  # type: ignore[assignment]
            _LOGGER.info("torch.compile applied to DP style encoder")

        terminal_cb = DPTerminalMetricsCallback(log_every_n_steps=args.terminal_log_every)
        ckpt_cls = StyleEncoderDPModel

    # --------------------------------------------------------------- callbacks
    best_ckpt, periodic_ckpt = _build_checkpoints(args)
    callbacks = [
        best_ckpt,
        periodic_ckpt,
        LearningRateMonitor(logging_interval="step"),
        terminal_cb,
    ]

    data_module.setup("fit")
    n_train_batches = len(data_module.train_dataloader())
    if args.val_check_interval > n_train_batches:
        _LOGGER.warning(
            "val_check_interval=%d exceeds training batches per epoch (%d) — clamping",
            args.val_check_interval, n_train_batches,
        )
        args.val_check_interval = n_train_batches

    trainer = _build_trainer(args, callbacks)

    _LOGGER.info(
        "Starting style encoder training [mode=%s] — output dir: %s",
        args.mode, args.output_dir,
    )
    trainer.fit(
        model,
        datamodule=data_module,
        ckpt_path=str(args.resume_from) if args.resume_from else None,
    )

    # -------------------------------------------- export best style encoders
    if best_ckpt.best_model_path:
        _LOGGER.info("Loading best checkpoint: %s", best_ckpt.best_model_path)
        model = ckpt_cls.load_from_checkpoint(best_ckpt.best_model_path)

    if args.mode == "distill":
        assert isinstance(model, StyleEncoderModel)
        model.save(
            str(args.output_dir / "ttl_style_encoder.pt"),
            str(args.output_dir / "dp_style_encoder.pt"),
        )
    elif args.mode == "ttl":
        assert isinstance(model, StyleEncoderTTLModel)
        model.save(str(args.output_dir / "ttl_style_encoder.pt"))
    else:  # dp
        assert isinstance(model, StyleEncoderDPModel)
        model.save(str(args.output_dir / "dp_style_encoder.pt"))


if __name__ == "__main__":
    main()
