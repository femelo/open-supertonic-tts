"""Training script for TTLStyleEncoder and DPStyleEncoder.

Trains both style encoders jointly against golden-dataset targets using a
combination of cosine-embedding loss and MSE loss.

Pipeline per step:
  1. Pass spectrogram through frozen SpeechEncoder → latent (B, lat_ch, T)
  2. Compress with TemporalLatentCompressor → (B, lat_ch×n_cb, T_lat)
  3. Sample one reference crop per item: 0.2–9 s, at most half the utterance
     (paper §4.2, same sampler as SpeechGenerator.ttl_forward)
  4. TTLStyleEncoder(crop, crop_msk) → pred_ttl   (padding is masked out)
  5. DPStyleEncoder(compressed, lat_msk) → pred_dp
  6. loss = (cos + mse)(pred_ttl, target_ttl) + (cos + mse)(pred_dp, target_dp)

Usage
-----
python -m open_supertonic_tts.training.train_style_encoders \\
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

from open_supertonic_tts.data.dataset import (
    Batch,
    GoldenUtteranceDataset,
    LatentBatch,
    LatentCollate,
    LatentDataset,
    UtteranceCollate,
)
from open_supertonic_tts.models.modules.duration.encoders import DPStyleEncoder
from open_supertonic_tts.models.modules.duration.duration_prediction import DurationPredictorWrapper
from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechEncoder
from open_supertonic_tts.models.modules.text_to_latent_encoding.encoders import (
    TTLStyleEncoder,
    load_ttl_prototypes,
)
from open_supertonic_tts.models.modules.text_to_latent_encoding.batch_expander import BatchExpander
from open_supertonic_tts.models.modules.text_to_latent_encoding.latent_encoder import TextToLatentWrapper
from open_supertonic_tts.models.modules.text_to_latent_encoding.temporal_compressor import (
    TemporalLatentCompressor,
)
from open_supertonic_tts.models.modules.text_to_latent_encoding.reference_crop import (
    sample_reference_crops,
    seconds_to_latent_frames,
)
from open_supertonic_tts.models.modules.helpers import length_to_mask


_LOGGER = logging.getLogger("open_supertonic_tts.training.train_style_encoders")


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
        from open_supertonic_tts.lightning import SpeechAutoencoderModel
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


def _load_matching(module: torch.nn.Module, source: str, label: str) -> None:
    """Warm-start ``module`` from a pickled module at ``source``.

    Copies every tensor whose name and shape match; anything else (e.g. the
    DP attention after the move to tts.json sizes) keeps its fresh init.
    """
    src = torch.load(source, map_location="cpu", weights_only=False)
    src_sd = (src._orig_mod if hasattr(src, "_orig_mod") else src).state_dict()
    own_sd = module.state_dict()
    loaded = {k: v for k, v in src_sd.items() if k in own_sd and own_sd[k].shape == v.shape}
    module.load_state_dict(loaded, strict=False)
    skipped = sorted(set(own_sd) - set(loaded))
    _LOGGER.info("Warm-started %s from %s (%d/%d tensors)", label, source, len(loaded), len(own_sd))
    if skipped:
        _LOGGER.warning("%s: %d tensors not in the checkpoint or reshaped, kept fresh: %s",
                        label, len(skipped), ", ".join(skipped))


def _load_speaker_set(path: Path | None) -> set[str] | None:
    """Speaker keys from a JSON list or {"speakers": [...]} file."""
    if path is None:
        return None
    import json
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    keys = set(data["speakers"] if isinstance(data, dict) else data)
    _LOGGER.info("Excluding %d held-out speakers listed in %s", len(keys), path)
    return keys


def _spect_to_latent_mask(
    spect_lengths: torch.Tensor, n_codebooks: int, T_lat: int
) -> torch.Tensor:
    """(B,) spectrogram lengths → (B, 1, T_lat) float mask of compressed-latent frames.

    The speech encoder preserves length, and the compressor groups
    ``n_codebooks`` frames (right-padding the last group), so an utterance
    of ``n`` spectrogram frames has ``ceil(n / n_codebooks)`` latent frames.
    The compressor's own non-zero mask cannot be used here: the encoder
    output on padded spectrogram frames is not zero.
    """
    lat_len = torch.div(spect_lengths + n_codebooks - 1, n_codebooks, rounding_mode="floor")
    return length_to_mask(lat_len.clamp(max=T_lat), T_lat).float()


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
        dp_prototype_dim: int | None = 64,
        dp_n_units: int | None = 64,
        # Query the TTL encoder with the VF estimator's prototypes P
        # (read from prototype_pt_dir/vector_estimator.pt, else warm_start_pt_dir)
        tie_prototypes: bool = True,
        prototype_pt_dir: str | None = None,
        # TTL reference crop in compressed-latent frames (0.2 s / 9 s at ≈14.36 fps)
        ref_min_frames: int = 3,
        ref_max_frames: int = 129,
        ref_max_ratio: float = 0.5,
        crop_len: int | None = None,  # deprecated, ignored (kept so old checkpoints load)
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
            prototype_dim=dp_prototype_dim,
            n_units=dp_n_units,
        )

        if warm_start_pt_dir is not None:
            ttl_se_path = os.path.join(warm_start_pt_dir, "ttl-style-encoder.pt")
            dp_se_path  = os.path.join(warm_start_pt_dir, "dp-style-encoder.pt")
            if os.path.exists(ttl_se_path) and os.path.exists(dp_se_path):
                _load_matching(self.ttl_style_encoder, ttl_se_path, "TTL style encoder")
                _load_matching(self.dp_style_encoder, dp_se_path, "DP style encoder")
            else:
                _LOGGER.warning(
                    "warm_start_pt_dir=%s but ttl-style-encoder.pt / dp-style-encoder.pt "
                    "not found — starting from random init",
                    warm_start_pt_dir,
                )

        # After the warm start, which would otherwise overwrite the queries
        if tie_prototypes:
            proto_dir = prototype_pt_dir or warm_start_pt_dir
            if proto_dir is None or not os.path.exists(os.path.join(proto_dir, "vector_estimator.pt")):
                raise ValueError(
                    "tie_prototypes needs vector_estimator.pt in prototype_pt_dir or "
                    "warm_start_pt_dir (pass --pt-dir), or disable it (--no-tie-prototypes)"
                )
            self.ttl_style_encoder.tie_prototypes(load_ttl_prototypes(proto_dir))
            _LOGGER.info("TTL style encoder queries tied to VF prototypes from %s", proto_dir)

        self.ref_min_frames = ref_min_frames
        self.ref_max_frames = ref_max_frames
        self.ref_max_ratio = ref_max_ratio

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
            compressed, _ = self.temporal_compressor.compress(latent)    # (B, C, T_lat)
            lat_msk = _spect_to_latent_mask(
                batch.spect_seq_length.to(compressed.device),
                self.hparams.lat_n_codebooks, compressed.size(-1),
            )                                                            # (B, 1, T_lat)
            # TTL: one random reference crop per item (0.2–9 s, ≤ half the utterance)
            crop, crop_msk, _ = sample_reference_crops(
                compressed, lat_msk,
                self.ref_min_frames, self.ref_max_frames, self.ref_max_ratio,
            )
        pred_ttl = self.ttl_style_encoder(crop, crop_msk)               # (B, n_style, stl_dim)

        # DP: full latent (no crop), padding masked
        pred_dp = self.dp_style_encoder(compressed, lat_msk)             # (B, n_style, stl_dim)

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

def _public_style_anchor(voice_styles_dir: str, n_style: int, stl_dim: int) -> torch.Tensor:
    """Per-token mean direction (n_style, stl_dim) of the public voice styles.

    Each released voice style token has unit norm, and a token of any voice is
    within cos ≈ 0.93 of this mean; styles far from it are outside what the
    frozen TTS was trained on.
    """
    import glob
    import json
    files = sorted(glob.glob(os.path.join(voice_styles_dir, "*.json")))
    if not files:
        raise FileNotFoundError(f"no voice style JSON files in {voice_styles_dir}")
    styles = torch.stack([
        torch.tensor(json.load(open(f))["style_ttl"]["data"], dtype=torch.float32).view(n_style, stl_dim)
        for f in files
    ])
    return F.normalize(styles.mean(0), dim=-1)


def _public_styles(voice_styles_dir: str, n_style: int, stl_dim: int) -> torch.Tensor:
    """All public voice styles, (n_voices, n_style, stl_dim)."""
    import glob
    import json
    files = sorted(glob.glob(os.path.join(voice_styles_dir, "*.json")))
    return torch.stack([
        torch.tensor(json.load(open(f))["style_ttl"]["data"], dtype=torch.float32).view(n_style, stl_dim)
        for f in files
    ])


class _SeededItems(torch.utils.data.Dataset):
    """Seeds Python's RNG with the index before each item, so the dataset's
    random choices (reference utterance, degraded copy) repeat at every
    validation run."""

    def __init__(self, base: torch.utils.data.Dataset) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)  # type: ignore[arg-type]

    def __getitem__(self, i: int):
        random.seed(i)
        return self.base[i]


class LatentDataModule(lightning.LightningDataModule):
    """Data module for CFM-based style encoder training on pre-computed latents."""

    def __init__(
        self,
        manifest_path: str | Path,
        val_split: float = 0.05,
        batch_size: int = 16,
        num_workers: int = 4,
        min_lat_frames: int = 6,
        cross_utterance: bool = False,
        same_utterance_prob: float = 0.0,
        exclude_speakers: set[str] | None = None,
        ref_degrade_prob: float = 0.0,
    ) -> None:
        super().__init__()
        self.same_utterance_prob = same_utterance_prob
        self.exclude_speakers = exclude_speakers
        self.ref_degrade_prob = ref_degrade_prob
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
        full_ds = LatentDataset(
            self.manifest_path,
            min_lat_frames=self.min_lat_frames,
            cross_utterance=self.cross_utterance,
            same_utterance_prob=self.same_utterance_prob,
            exclude_speakers=self.exclude_speakers,
            ref_degrade_prob=self.ref_degrade_prob,
        )
        n_val   = max(1, int(len(full_ds) * self.val_split))
        n_train = len(full_ds) - n_val
        self._train_ds, val_ds = random_split(
            full_ds, [n_train, n_val],
            generator=torch.Generator().manual_seed(42),
        )
        self._val_ds = _SeededItems(val_ds)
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
        # Query with the frozen VF estimator's prototypes P
        tie_prototypes: bool = True,
        # K_e (noise, t) pairs scored per style embedding (paper §3.2.2)
        expansion_factor: int = 4,
        # Keep style tokens where real Supertonic styles are: hinge on the cosine
        # of each token to the per-token mean of the public voice styles
        voice_styles_dir: str | None = None,
        manifold_tau: float = 0.88,
        lambda_manifold: float = 10.0,
        # Train on time steps t ~ U(0, t_max) only (see BatchExpander)
        t_max: float = 1.0,
        # Keep the frozen vector field's output gain: the mean |v̂| per sample
        # with the learned style must match that with a public voice style
        lambda_gain: float = 0.0,
        # TTL reference crop in compressed-latent frames (0.2 s / 9 s at ≈14.36 fps)
        ref_min_frames: int = 3,
        ref_max_frames: int = 129,
        ref_max_ratio: float = 0.5,
        crop_len: int | None = None,  # deprecated, ignored (kept so old checkpoints load)
        # training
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
            expansion_factor=expansion_factor,
            prob_both_uncond=0.0,
            prob_text_uncond=0.0,
            stl_emb_dim=_old_ba.stl_emb_dim,
            txt_emb_dim=_txt_emb_dim,
            t_max=t_max,
        )
        _LOGGER.info(
            "Replaced bat_expander: e_factor=%d, uncond probs=0, txt_emb_dim=%d, t ~ U(0, %.2f)",
            expansion_factor, _txt_emb_dim, t_max,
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
            _load_matching(self.ttl_style_encoder, ttl_se_path, "TTL style encoder")
        else:
            _LOGGER.info("No ttl-style-encoder.pt found in %s — using random init", pt_dir)

        # After the warm start, which would otherwise overwrite the queries
        if tie_prototypes:
            self.ttl_style_encoder.tie_prototypes(load_ttl_prototypes(lat_wrapper.vector_field))
            _LOGGER.info("TTL style encoder queries tied to the frozen VF prototypes")

        self.lat_wrapper = lat_wrapper
        self.manifold_tau = manifold_tau
        self.lambda_gain = lambda_gain
        self.register_buffer(
            "public_styles",
            _public_styles(voice_styles_dir, ttl_n_style, ttl_stl_dim) if (voice_styles_dir and lambda_gain > 0) else None,
            persistent=False,
        )
        self.lambda_manifold = lambda_manifold if voice_styles_dir else 0.0
        anchor = _public_style_anchor(voice_styles_dir, ttl_n_style, ttl_stl_dim) if voice_styles_dir else None
        self.register_buffer("style_anchor", anchor, persistent=False)
        if anchor is not None:
            _LOGGER.info("Style manifold penalty: cos to public mean ≥ %.2f (λ=%.1f)",
                         manifold_tau, self.lambda_manifold)
        self.ref_min_frames = ref_min_frames
        self.ref_max_frames = ref_max_frames
        self.ref_max_ratio = ref_max_ratio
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
    # Reference crops (same sampler as SpeechGenerator.ttl_forward)
    # ------------------------------------------------------------------

    def _sample_crops(
        self, latent: torch.Tensor, lat_msk: torch.Tensor, max_ratio: float,
        source: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-item crops of 0.2–9 s; time-reversed with p=0.5 while training.
        ``source``: frame-aligned tensor (degraded copy) the content is cut from."""
        with torch.no_grad():
            return sample_reference_crops(
                latent, lat_msk,
                min_frames=self.ref_min_frames,
                max_frames=self.ref_max_frames,
                max_ratio=max_ratio,
                reverse_prob=0.5 if self.training else 0.0,
                source=source,
            )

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
            compressed, _ = self.temporal_compressor.compress(latent)
            lat_msk = _spect_to_latent_mask(
                batch.spect_seq_length.to(compressed.device),
                self.hparams["lat_n_codebooks"], compressed.size(-1),
            )

        crop, crop_msk, _ = self._sample_crops(compressed, lat_msk, self.ref_max_ratio)
        pred_ttl = self.ttl_style_encoder(crop, crop_msk)
        return _style_loss(pred_ttl, target_ttl)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _prepare(self, batch: LatentBatch) -> tuple[torch.Tensor, ...]:
        """Window the batch and cut the reference crops.

        Returns (compressed, lat_msk, txt_ids, txt_msk, latent_crop, crop_msk, seg_msk).
        """
        assert batch.txt_ids is not None, (
            "TTL training requires text transcriptions in every batch."
        )

        compressed = batch.latent
        lat_msk    = batch.lat_msk
        txt_ids    = batch.txt_ids
        txt_msk    = batch.txt_msk
        # What same-utterance crops are cut from: a degraded copy where the
        # dataset drew one, else the clean target itself
        self_ref = batch.self_ref_latent.to(compressed) if batch.self_ref_latent is not None else None

        T_lat = compressed.size(-1)
        if self.max_lat_frames is not None and T_lat > self.max_lat_frames:
            min_valid = int(lat_msk.sum(dim=-1).min().item())
            # keep at least 2× the shortest crop valid in every item, so the
            # crop (≤ half) leaves frames for the loss
            max_start = min(T_lat - self.max_lat_frames,
                            max(0, min_valid - 2 * self.ref_min_frames))
            start = random.randint(0, max_start) if max_start > 0 else 0
            end = start + self.max_lat_frames
            compressed = compressed[:, :, start:end]
            lat_msk    = lat_msk[:, :, start:end]
            if self_ref is not None:
                self_ref = self_ref[:, :, start:end]
            T_lat      = compressed.size(-1)

        if self.max_txt_tokens is not None and txt_ids.size(1) > self.max_txt_tokens:
            txt_ids = txt_ids[:, :self.max_txt_tokens]
            txt_msk = txt_msk[:, :, :self.max_txt_tokens]

        # Time-reversal blindfold (p=0.5 per item): timbre is time-invariant,
        # phonetic order is not.
        # Same-utterance crops: at most half the utterance, excluded from the loss.
        crop_s, msk_s, seg_s = self._sample_crops(
            compressed, lat_msk, self.ref_max_ratio, source=self_ref
        )
        if batch.style_latent is None:
            latent_crop, crop_msk, seg_msk = crop_s, msk_s, seg_s
        else:
            # Cross-utterance crops: another utterance of the same speaker.  The
            # half-utterance limit only exists to leave frames for the loss, so it
            # does not apply, and every valid frame of the target is scored.
            # Items flagged style_same (no other utterance of their speaker, or the
            # same-utterance share) keep the same-utterance crop.
            crop_x, msk_x, _ = self._sample_crops(
                batch.style_latent.to(compressed), batch.style_lat_msk.to(compressed),
                max_ratio=1.0,
            )
            B = compressed.size(0)
            same = (
                batch.style_same if batch.style_same is not None
                else torch.zeros(B, dtype=torch.bool)
            ).to(compressed.device).view(B, 1, 1)
            T_ref = max(crop_s.size(-1), crop_x.size(-1))
            pad = lambda t: F.pad(t, (0, T_ref - t.size(-1)))  # noqa: E731
            latent_crop = torch.where(same, pad(crop_s), pad(crop_x))
            crop_msk    = torch.where(same, pad(msk_s), pad(msk_x))
            seg_msk     = seg_s * same
        return compressed, lat_msk, txt_ids, txt_msk, latent_crop, crop_msk, seg_msk

    def _style_penalties(self, stl: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Manifold penalty (0 when disabled) and style statistics."""
        stl_f = F.normalize(stl.float(), dim=-1)
        stats = {
            # how different the styles of the batch are (0 = one style for all)
            "style_spread": (stl_f - stl_f.mean(0, keepdim=True)).norm(dim=-1).mean().detach(),
        }
        if self.style_anchor is None:
            return stl.new_zeros(()).float(), stats
        cos = (stl_f * self.style_anchor[None]).sum(-1)  # (B, n_style)
        stats["style_cos"] = cos.mean().detach()
        loss_man = F.relu(self.manifold_tau - cos).mean()
        stats["loss_manifold"] = loss_man.detach()
        return self.lambda_manifold * loss_man, stats

    def _forward(self, batch: LatentBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (loss_cfm, loss_total); style statistics go to self._style_stats."""
        compressed, lat_msk, txt_ids, txt_msk, latent_crop, crop_msk, seg_msk = self._prepare(batch)
        stl = self.ttl_style_encoder(latent_crop, crop_msk)  # (B, n_style, stl_dim)
        ref = None
        if self.public_styles is not None:
            pick = torch.randint(0, self.public_styles.size(0), (stl.size(0),), device=stl.device)
            ref = self.public_styles[pick].to(stl.dtype)
        out = self.lat_wrapper(
            txt_ids, compressed, seg_msk, txt_msk, lat_msk,
            latent_crop=latent_crop, crop_msk=crop_msk, stl_emb=stl, ref_stl_emb=ref,
        )
        v_hat, dz_t, loss_msk = out[:3]
        n_valid = loss_msk.sum() * v_hat.size(1)
        loss_cfm = (
            (v_hat - dz_t).abs() * loss_msk
        ).sum() / n_valid.clamp(min=1)

        penalty, stats = self._style_penalties(stl)
        loss_total = loss_cfm + penalty
        if ref is not None:
            lm = torch.repeat_interleave(lat_msk, v_hat.size(0) // lat_msk.size(0), dim=0)
            n = (lm.sum((1, 2)) * v_hat.size(1)).clamp(min=1)
            gain = (v_hat.float().abs() * lm).sum((1, 2)) / n
            gain_ref = (out[3].float().abs() * lm).sum((1, 2)) / n
            loss_gain = ((gain - gain_ref) / gain_ref.clamp(min=1e-3)).pow(2).mean()
            stats["gain_ratio"] = (gain / gain_ref.clamp(min=1e-3)).mean().detach()
            stats["loss_gain"] = loss_gain.detach()
            loss_total = loss_total + self.lambda_gain * loss_gain
        self._style_stats = stats
        return loss_cfm, loss_total

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def training_step(self, batch: LatentBatch, _batch_idx: int) -> torch.Tensor:
        loss_cfm, loss_total = self._forward(batch)
        B = batch.latent.size(0)

        log_dict: dict[str, torch.Tensor] = {
            "loss_cfm": loss_cfm, "loss_total": loss_total, **self._style_stats,
        }
        if (self._golden_loader is not None and
                self.global_step % self._golden_every == 0):
            loss_golden = self._forward_golden(self._next_golden_batch())
            loss_total = loss_total + self.lambda_golden * loss_golden
            log_dict["loss_golden"] = loss_golden

        self.log_dict(log_dict, batch_size=B, on_step=True, on_epoch=False)
        return loss_total

    def validation_step(self, batch: LatentBatch, batch_idx: int) -> None:
        # Same crops, time steps and noise at every validation run, so the
        # loss is comparable across checkpoints
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(batch_idx)
            st = random.getstate()
            random.seed(batch_idx)
            loss_cfm, loss_total = self._forward(batch)
            random.setstate(st)
        B = batch.latent.size(0)
        self.log_dict(
            {"val_loss_cfm": loss_cfm, "val_loss_total": loss_total,
             **{f"val_{k}": v for k, v in self._style_stats.items()}},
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
        "loss_cfm", "loss_golden", "loss_total", "style_cos", "style_spread", "gain_ratio",
        "val_loss_cfm", "val_loss_total", "val_style_cos", "val_style_spread",
    )


# ---------------------------------------------------------------------------
# DP mode — trains only DPStyleEncoder via frozen DurationPredictor
# ---------------------------------------------------------------------------

class StyleEncoderDPModel(lightning.LightningModule):
    """Trains only DPStyleEncoder via frozen DurationPredictor loss.

    The DurationPredictorWrapper is loaded from ``pt_dir`` and kept frozen.
    Only DPStyleEncoder receives gradient updates.
    No VFE, no text-to-latent path.  The reference is a whole utterance, as
    at inference.  With a cross-utterance data module it is *another*
    utterance of the speaker (the target's own latent would give away its
    speaking rate, which a reference at inference cannot); items whose
    speaker has no other utterance fall back to their own latent.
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
        dp_prototype_dim: int | None = 64,
        dp_n_units: int | None = 64,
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
            prototype_dim=dp_prototype_dim,
            n_units=dp_n_units,
        )
        dur_wrapper.style_encoder = self.dp_style_encoder

        dp_se_path = os.path.join(pt_dir, "dp-style-encoder.pt")
        if os.path.exists(dp_se_path):
            _load_matching(self.dp_style_encoder, dp_se_path, "DP style encoder")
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

        if batch.style_latent is not None:
            compressed = batch.style_latent.to(compressed)
            lat_msk = batch.style_lat_msk.to(compressed)

        T_lat = compressed.size(-1)
        if self.max_lat_frames is not None and T_lat > self.max_lat_frames:
            start = random.randint(0, T_lat - self.max_lat_frames) if self.training else 0
            compressed = compressed[:, :, start:start + self.max_lat_frames]
            lat_msk    = lat_msk[:, :, start:start + self.max_lat_frames]

        if self.max_txt_tokens is not None and txt_ids.size(1) > self.max_txt_tokens:
            txt_ids = txt_ids[:, :self.max_txt_tokens]
            txt_msk = txt_msk[:, :, :self.max_txt_tokens]

        pred_dur = self.dur_wrapper(txt_ids, compressed, txt_msk, lat_msk=lat_msk)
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
        help="Directory with frozen PT modules: text_encoder.pt, vector_estimator.pt, "
             "duration_predictor.pt (required for ttl / dp mode; in distill mode its "
             "vector_estimator.pt supplies the TTL prototypes P)",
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
        "--no-tie-prototypes",
        dest="tie_prototypes",
        action="store_false",
        help="Learn the TTL encoder's 50 query prototypes freely instead of "
             "using the VF estimator's prototypes P (frozen) — distill/ttl modes",
    )
    ttl.add_argument(
        "--ref-min-sec",
        type=float,
        default=0.2,
        help="Shortest TTL reference crop in seconds (paper §4.2)",
    )
    ttl.add_argument(
        "--ref-max-sec",
        type=float,
        default=9.0,
        help="Longest TTL reference crop in seconds (paper §4.2)",
    )
    ttl.add_argument(
        "--ref-max-ratio",
        type=float,
        default=0.5,
        help="A same-utterance crop covers at most this fraction of the utterance "
             "(cross-utterance crops may use the whole reference)",
    )

    # -------------------------------------------------- DP style encoder arch
    dp = parser.add_argument_group("DP style encoder architecture")
    dp.add_argument("--dp-embed-dim",   type=int, default=64)
    dp.add_argument("--dp-ffnet-dim",   type=int, default=256)
    dp.add_argument("--dp-n-style",     type=int, default=8)
    dp.add_argument("--dp-stl-dim",     type=int, default=16)
    dp.add_argument("--dp-n-cn-layers", type=int, default=4)
    dp.add_argument("--dp-prototype-dim", type=int, default=64,
                    help="Size of the 8 learnable query prototypes (tts.json prototype_dim)")
    dp.add_argument("--dp-n-units", type=int, default=64,
                    help="Attention width, split over 2 heads (tts.json n_units)")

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
        "--expansion-factor",
        type=int,
        default=4,
        help="ttl mode: K_e (noise, time) pairs scored per style embedding (paper §3.2.2)",
    )
    td.add_argument(
        "--voice-styles-dir",
        type=Path,
        default=None,
        help="ttl mode: public voice style JSONs (F1.json …); enables the penalty that keeps "
             "style tokens near the per-token mean of those styles",
    )
    td.add_argument("--manifold-tau", type=float, default=0.88,
                    help="Minimum cosine of a style token to the public per-token mean")
    td.add_argument("--lambda-manifold", type=float, default=10.0)
    td.add_argument(
        "--lambda-gain", type=float, default=0.0,
        help="ttl mode (needs --voice-styles-dir): penalty keeping the frozen vector field's "
             "mean |v̂| with the learned style equal to that with a public voice style on the "
             "same noisy latents — forbids damping the field to lower the L1 loss",
    )
    td.add_argument(
        "--t-max", type=float, default=1.0,
        help="ttl mode: train on flow time steps t ~ U(0, t_max).  Near t = 1 the frozen "
             "vector field's target is unpredictable and the style encoder learns to damp "
             "the field there (lower L1, mumbled speech); 0.5 avoids it",
    )
    td.add_argument(
        "--cross-utterance",
        action="store_true",
        default=False,
        help=(
            "ttl mode: feed a second latent from the same speaker into TTLStyleEncoder "
            "instead of a crop from the primary latent, allowing the VFE to use all frames "
            "(speakers are matched on corpus + speaker; see open_supertonic_tts.data.speakers)"
        ),
    )
    td.add_argument(
        "--exclude-speakers",
        type=Path,
        default=None,
        metavar="JSON",
        help="Held-out speakers to leave out of training (heldout_speakers.json from "
             "open_supertonic_tts.training.build_style_eval_set)",
    )
    td.add_argument(
        "--ref-degrade-prob",
        type=float,
        default=0.0,
        help="ttl mode: probability of reading a reference from a channel-degraded copy "
             "(degraded_latent_paths, from open_supertonic_tts.training.precompute_degraded_latents); the "
             "target stays clean",
    )
    td.add_argument(
        "--same-utterance-prob",
        type=float,
        default=0.3,
        help="With --cross-utterance: share of items that still use a crop of their own "
             "utterance (excluded from the loss).  Items whose speaker has no other "
             "utterance always do.",
    )
    td.add_argument(
        "--min-lat-frames",
        type=int,
        default=6,
        help="Minimum compressed-latent frames (≈14.36/s); shorter items are dropped. 6 = "
             "two of the shortest (0.2 s) reference crops, so a same-utterance crop leaves "
             "as many frames for the loss",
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

    # Reference crop bounds: seconds → compressed-latent frames
    # (44.1 kHz, hop 512, ×lat_n_codebooks temporal compression)
    ref_min_frames = seconds_to_latent_frames(
        args.ref_min_sec, compression_factor=args.lat_n_codebooks
    )
    ref_max_frames = seconds_to_latent_frames(
        args.ref_max_sec, compression_factor=args.lat_n_codebooks
    )
    _LOGGER.info(
        "TTL reference crop: %d–%d latent frames (%.2f–%.2f s), ≤ %.0f%% of the utterance",
        ref_min_frames, ref_max_frames, args.ref_min_sec, args.ref_max_sec,
        100 * args.ref_max_ratio,
    )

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
            dp_prototype_dim=args.dp_prototype_dim,
            dp_n_units=args.dp_n_units,
            tie_prototypes=args.tie_prototypes,
            prototype_pt_dir=str(args.pt_dir) if args.pt_dir else None,
            ref_min_frames=ref_min_frames,
            ref_max_frames=ref_max_frames,
            ref_max_ratio=args.ref_max_ratio,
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
            same_utterance_prob=args.same_utterance_prob,
            exclude_speakers=_load_speaker_set(args.exclude_speakers),
            ref_degrade_prob=args.ref_degrade_prob,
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
            tie_prototypes=args.tie_prototypes,
            expansion_factor=args.expansion_factor,
            voice_styles_dir=str(args.voice_styles_dir) if args.voice_styles_dir else None,
            manifold_tau=args.manifold_tau,
            lambda_manifold=args.lambda_manifold,
            t_max=args.t_max,
            lambda_gain=args.lambda_gain,
            ref_min_frames=ref_min_frames,
            ref_max_frames=ref_max_frames,
            ref_max_ratio=args.ref_max_ratio,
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
            cross_utterance=args.cross_utterance,
            same_utterance_prob=args.same_utterance_prob,
            exclude_speakers=_load_speaker_set(args.exclude_speakers),
            ref_degrade_prob=args.ref_degrade_prob,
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
            dp_prototype_dim=args.dp_prototype_dim,
            dp_n_units=args.dp_n_units,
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
    best_ckpt, periodic_ckpt = _build_checkpoints(
        args, monitor="val_loss_dur" if args.mode == "dp" else "val_loss_total"
    )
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
            str(args.output_dir / "ttl-style-encoder.pt"),
            str(args.output_dir / "dp-style-encoder.pt"),
        )
    elif args.mode == "ttl":
        assert isinstance(model, StyleEncoderTTLModel)
        model.save(str(args.output_dir / "ttl-style-encoder.pt"))
    else:  # dp
        assert isinstance(model, StyleEncoderDPModel)
        model.save(str(args.output_dir / "dp-style-encoder.pt"))


if __name__ == "__main__":
    main()
