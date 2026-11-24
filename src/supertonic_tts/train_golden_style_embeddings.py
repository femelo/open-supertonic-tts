"""Gradient-based inverse optimisation to extract per-speaker style embeddings.

For each utterance in the filtered latent dataset (text + speaker_id required),
a per-utterance learnable ``style_ttl`` is optimised via gradient descent.
All pipeline components are frozen; only the embeddings receive updates.

Duration is taken directly from the ground-truth pre-computed latent shape —
no duration predictor is involved.  ``style_dp`` is not used.

Loss (two terms):
  1. Latent-space guiding loss:
       masked L1 between the ODE-integrated latent and the GT latent
  2. WavLM speaker-identity loss:
       1 − cosine-similarity of WavLM Layer-3 (mean ‖ std) features between
       vocoder-decoded generated audio and real audio

Pipeline per step:
  1. Look up learnable style_ttl (nn.Embedding, per utterance)
  2. Run differentiable ODE solve  → generated compressed latent
  3. Latent loss vs GT latent      (cheap, strong gradient signal)
  4. Decode with frozen vocoder    → generated waveform
  5. WavLM loss vs real audio      (perceptual speaker-identity)

Initialisation:
  For each speaker, WavLM Layer-3 features of a sample of their audios are
  compared against WavLM features of every golden-dataset entry.  The closest
  golden entry's style_ttl is used to seed the learnable embedding.

Post-training:
  Per-utterance style_ttl are averaged per speaker, saved as .pt files, and
  all manifest entries (including text-less ones with a known speaker) are
  written to golden_dataset_real_data.jsonl.

Usage
-----
python -m supertonic_tts.train_golden_style_embeddings \\
    --latent-dataset tts_datasets/precomputed_latents/latents_dataset_with_speaker_ids.jsonl \\
    --golden-dataset tts_datasets/golden/golden_dataset.jsonl \\
    --pt-dir output/assets/pt \\
    --output-dir runs/golden_embeddings
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import random
from collections import Counter
import time
from dataclasses import dataclass
from pathlib import Path

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch import Tensor
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from tqdm import tqdm

import lightning
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from torch.optim.lr_scheduler import LinearLR, SequentialLR
from rich.logging import RichHandler
from transformers import AutoModel

from supertonic_tts.models.modules.helpers import length_to_mask
from supertonic_tts.models.modules.text_vectorizer import TextVectorizer
from supertonic_tts.models.modules.text_to_latent_encoding.latent_encoder import (
    TextToLatentWrapper,
)
from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechDecoder
from supertonic_tts.models.modules.duration.duration_prediction import DurationPredictor

_LOGGER = logging.getLogger("supertonic_tts.train_golden_style_embeddings")

_VECTORIZER: TextVectorizer | None = None


def _get_vectorizer() -> TextVectorizer:
    global _VECTORIZER
    if _VECTORIZER is None:
        _VECTORIZER = TextVectorizer()
    return _VECTORIZER


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

_PATH_FIELDS = ("audio_path", "spect_path", "latent_path", "input_wave_path")


def _resolve_entry(e: dict, base_dir: Path | None) -> dict:
    """Make all path fields in an entry absolute, resolving against base_dir."""
    if base_dir is None:
        return e
    out = dict(e)
    for field in _PATH_FIELDS:
        v = out.get(field)
        if v and not os.path.isabs(v):
            out[field] = str(base_dir / v)
    return out


class StyleOptimDataset(Dataset):
    """Utterances that have both text and speaker_id from the latent manifest."""

    def __init__(
        self,
        manifest_path: str | Path,
        base_dir: str | Path | None = None,
        subset_item_ids: list[int] | None = None,
    ) -> None:
        self.entries: list[dict] = []
        base = Path(base_dir) if base_dir else None
        _synthetic_id = -1  # unique negative IDs for items without speaker_id
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                e = json.loads(line)
                if not e.get("text") or not e.get("latent_path") or not e.get("audio_path"):
                    continue
                if e.get("speaker_id") is None:
                    e = dict(e)
                    e["speaker_id"] = _synthetic_id
                    _synthetic_id -= 1
                self.entries.append(_resolve_entry(e, base))
        if not self.entries:
            raise ValueError(
                f"StyleOptimDataset: no usable entries found in {manifest_path}. "
                "Every entry must have 'text', 'audio_path', and 'latent_path' fields. "
                "Run latent precomputation on your dataset first."
            )
        if subset_item_ids is not None:
            n_before = len(self.entries)
            self.entries = [self.entries[i] for i in subset_item_ids if i < n_before]
            _LOGGER.info(
                "StyleOptimDataset: subset to %d/%d items (--debug-item-ids)",
                len(self.entries), n_before,
            )
        _LOGGER.info(
            "StyleOptimDataset: %d items (text + latent_path + audio_path)", len(self.entries)
        )

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict:
        e = self.entries[idx]
        lat = torch.load(e["latent_path"], weights_only=True)   # (144, T_lat)
        audio = torch.load(e["audio_path"], weights_only=True)  # (1, T) or (T,)
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        lang = e.get("lang", "unk")
        tokens = _get_vectorizer().tokenize_str(e["text"], lang=lang, return_tensor=False)
        return {
            "item_id":        idx,
            "speaker_id":     int(e["speaker_id"]),
            "token_sequence": torch.tensor(tokens, dtype=torch.int64),
            "lat_gt":         lat,               # (144, T_lat) — GT compressed latent
            "audio":          audio,             # (1, T_audio)
            "audio_len":      audio.size(-1),    # actual samples before batch padding
            "lang":           lang,
        }

    def speaker_to_items(self) -> dict[int, list[int]]:
        idx: dict[int, list[int]] = {}
        for i, e in enumerate(self.entries):
            idx.setdefault(int(e["speaker_id"]), []).append(i)
        return idx


@dataclass
class StyleOptimBatch:
    item_ids:    Tensor   # (B,) int64
    speaker_ids: Tensor   # (B,) int64
    txt_ids:     Tensor   # (B, T_txt)
    txt_msk:     Tensor   # (B, 1, T_txt)
    lat_gt:      Tensor   # (B, 144, T_lat) ground-truth latent, padded
    lat_msk:     Tensor   # (B, 1, T_lat)   valid-frame mask from GT lengths
    audio:       Tensor   # (B, 1, T_audio_padded)
    audio_lens:  Tensor   # (B,) int64 — actual audio length in samples (pre-padding)


class StyleOptimCollate:
    def __call__(self, items: list[dict]) -> StyleOptimBatch:
        B = len(items)

        # Text tokens
        max_txt = max(it["token_sequence"].size(0) for it in items)
        txt_ids = torch.zeros(B, max_txt, dtype=torch.int64)
        txt_len = torch.zeros(B, dtype=torch.int32)
        for i, it in enumerate(items):
            tl = it["token_sequence"].size(0)
            txt_ids[i, :tl] = it["token_sequence"]
            txt_len[i] = tl
        txt_msk = length_to_mask(txt_len, max_len=max_txt)

        # Ground-truth latents — shape and duration come from here
        C = items[0]["lat_gt"].size(0)
        lat_len = torch.tensor([it["lat_gt"].size(-1) for it in items], dtype=torch.int32)
        max_lat = int(lat_len.max().item())
        lat_gt = torch.zeros(B, C, max_lat)
        for i, it in enumerate(items):
            T = it["lat_gt"].size(-1)
            lat_gt[i, :, :T] = it["lat_gt"]
        lat_msk = length_to_mask(lat_len, max_len=max_lat)   # (B, 1, T_lat)

        # Target audio
        max_audio = max(it["audio"].size(-1) for it in items)
        audio = torch.zeros(B, 1, max_audio)
        for i, it in enumerate(items):
            ta = it["audio"].size(-1)
            audio[i, :, :ta] = it["audio"]

        return StyleOptimBatch(
            item_ids=torch.tensor([it["item_id"] for it in items], dtype=torch.int64),
            speaker_ids=torch.tensor([it["speaker_id"] for it in items], dtype=torch.int64),
            txt_ids=txt_ids,
            txt_msk=txt_msk,
            lat_gt=lat_gt,
            lat_msk=lat_msk,
            audio=audio,
            audio_lens=torch.tensor([it["audio_len"] for it in items], dtype=torch.int64),
        )


# ---------------------------------------------------------------------------
# Data module
# ---------------------------------------------------------------------------

class StyleOptimDataModule(lightning.LightningDataModule):
    def __init__(
        self,
        manifest_path: str | Path,
        val_split: float = 0.0,
        monitor_n_items: int = 50,
        batch_size: int = 4,
        num_workers: int = 4,
        base_dir: str | Path | None = None,
        subset_item_ids: list[int] | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.manifest_path = Path(manifest_path)
        self.val_split = val_split
        self.monitor_n_items = monitor_n_items
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.base_dir = base_dir
        self.subset_item_ids = subset_item_ids
        self.seed = seed
        self._full_ds: StyleOptimDataset | None = None
        self._train_ds = None
        self._val_ds = None

    def setup(self, stage: str | None = None) -> None:
        if self._full_ds is None:
            self._full_ds = StyleOptimDataset(
                self.manifest_path,
                base_dir=self.base_dir,
                subset_item_ids=self.subset_item_ids,
            )

        if self.val_split > 0:
            # Classic held-out split (not recommended: held-out embeddings never get
            # gradient updates so val loss will be constant and misleading).
            n_val = max(1, int(len(self._full_ds) * self.val_split))
            n_train = len(self._full_ds) - n_val
            self._train_ds, self._val_ds = random_split(
                self._full_ds, [n_train, n_val],
                generator=torch.Generator().manual_seed(42),
            )
            _LOGGER.info("Split: %d train / %d held-out val (embeddings won't converge for val items)", n_train, n_val)
        else:
            # All items go into training.  "Validation" monitors a fixed random subset
            # of training items whose embeddings ARE being updated — this tracks
            # genuine convergence rather than a static initialisation baseline.
            self._train_ds = self._full_ds
            rng = torch.Generator().manual_seed(42)
            n_monitor = min(self.monitor_n_items, len(self._full_ds))
            monitor_indices = torch.randperm(len(self._full_ds), generator=rng)[:n_monitor].tolist()
            self._val_ds = Subset(self._full_ds, monitor_indices)
            _LOGGER.info(
                "All %d items used for training; monitoring %d training items as convergence proxy",
                len(self._full_ds), n_monitor,
            )

    def train_dataloader(self) -> DataLoader:
        n = len(self._train_ds)
        return DataLoader(
            self._train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=StyleOptimCollate(),
            num_workers=self.num_workers,
            drop_last=n > self.batch_size,
            generator=torch.Generator().manual_seed(self.seed),
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self._val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=StyleOptimCollate(),
            num_workers=self.num_workers,
            drop_last=False,
        )

    @property
    def full_dataset(self) -> StyleOptimDataset:
        if self._full_ds is None:
            self._full_ds = StyleOptimDataset(self.manifest_path, base_dir=self.base_dir)
        return self._full_ds


# ---------------------------------------------------------------------------
# WavLM speaker-identity helpers
# ---------------------------------------------------------------------------

def _wavlm_speaker_features(
    wavlm: nn.Module,
    resample: torchaudio.transforms.Resample,
    audio: Tensor,
    layer: int = 3,
) -> Tensor:
    """Time-averaged (mean ‖ std) WavLM hidden states for a batch of audio.

    audio:   (B, 1, T) at model_sr
    returns: (B, hidden_size * 2)
    """
    x = resample(audio).squeeze(1)
    out = wavlm(input_values=x, output_hidden_states=True)
    h = out.hidden_states[layer]                              # (B, T_feat, H)
    return torch.cat([h.mean(1), h.std(1)], dim=-1)          # (B, H*2)


def _autocorrelation_pitch_loss(
    gen_audio: Tensor,
    tgt_audio: Tensor,
    sample_rate: int = 16000,
    min_pitch_hz: int = 60,
    max_pitch_hz: int = 500,
) -> Tensor:
    """Differentiable periodicity loss via Wiener-Khinchin autocorrelation.

    Isolates the physical rhythm of the vocal cords (F0) from volume and formants.
    The autocorrelation function of a perfectly-pitched voice shows an unmistakable
    spike at the lag corresponding to the glottal cycle period, regardless of vocal
    quality (metallic, breathy, fry, etc.).

    Steps:
      1. Zero-pad to the next power of 2 to prevent circular convolution.
      2. rfft → power spectrum (|FFT|²) → irfft = time-domain autocorrelation.
      3. Energy-normalise by lag-0 (total power) so the function lives in [−1, 1]
         and is completely independent of loudness.
      4. Slice the lag range corresponding to human F0 (default 60–500 Hz ≈ lags
         32–266 samples at 16 kHz) and apply L1 loss on that slice.

    Because PyTorch FFT is fully differentiable, gradients flow back through the
    power spectrum into the generated waveform.

    audio inputs: (B, T) at `sample_rate` Hz (16 kHz after WavLM resampling)
    """
    if gen_audio.dim() == 3:
        gen_audio = gen_audio.squeeze(1)
        tgt_audio = tgt_audio.squeeze(1)

    n = gen_audio.size(-1)
    n_fft = 2 ** math.ceil(math.log2(2 * n - 1))

    gen_fft = torch.fft.rfft(gen_audio.float(), n=n_fft)
    tgt_fft = torch.fft.rfft(tgt_audio.float(), n=n_fft)

    gen_power = torch.abs(gen_fft) ** 2
    tgt_power = torch.abs(tgt_fft) ** 2

    gen_autocorr = torch.fft.irfft(gen_power, n=n_fft)[..., :n]
    tgt_autocorr = torch.fft.irfft(tgt_power, n=n_fft)[..., :n]

    # Normalise by lag-0 (total energy) → bounded in [−1, 1], volume-invariant
    gen_autocorr = gen_autocorr / (gen_autocorr[..., 0:1] + 1e-7)
    tgt_autocorr = tgt_autocorr / (tgt_autocorr[..., 0:1] + 1e-7)

    lag_min = int(sample_rate / max_pitch_hz)   # ~32 samples at 16 kHz / 500 Hz
    lag_max = int(sample_rate / min_pitch_hz)   # ~266 samples at 16 kHz / 60 Hz

    return F.l1_loss(gen_autocorr[..., lag_min:lag_max], tgt_autocorr[..., lag_min:lag_max])


def _dual_band_pitch_loss(
    gen_audio: Tensor,
    tgt_audio: Tensor,
    mel_transform: nn.Module,
    n_anchor_bins: int = 10,
    n_transition_bins: int = 40,
) -> tuple[Tensor, Tensor]:
    """Dual-axis DSP pitch anchor: anchor (raw L1) + transition (CDF Wasserstein).

    Returns (loss_anchor, loss_transition) so each can be scaled independently.
    Only called when at least one scale is > 0.
    """
    gen_mel = mel_transform(gen_audio.float())
    tgt_mel = mel_transform(tgt_audio.float())
    loss_anchor = F.l1_loss(gen_mel[:, :n_anchor_bins, :], tgt_mel[:, :n_anchor_bins, :])
    gen_low = gen_mel[:, :n_transition_bins, :]
    tgt_low = tgt_mel[:, :n_transition_bins, :]
    gen_pmf = gen_low / (gen_low.sum(dim=1, keepdim=True) + 1e-7)
    tgt_pmf = tgt_low / (tgt_low.sum(dim=1, keepdim=True) + 1e-7)
    gen_cdf = torch.cumsum(gen_pmf, dim=1)
    tgt_cdf = torch.cumsum(tgt_pmf, dim=1)
    loss_transition = F.l1_loss(gen_cdf, tgt_cdf)
    return loss_anchor, loss_transition


def _wavlm_speaker_loss(
    feat_gen_l3: Tensor,
    feat_tgt_l3: Tensor,
    feat_gen_l6: Tensor,
    feat_tgt_l6: Tensor,
    energy_threshold: float = 0.025,
    window_size: int = 16,
    step_size: int = 4,
    texture_magnitude_weight: float = 0.5,
    texture_weight: float = 1.2,
) -> Tensor:
    """Dual-layer sliding-window angular distance (identity + texture).

    Layer 3 → static identity / throat shape (mean per window).
    Layer 6 → dynamic texture / vocal fry (std per window).

    Pitch anchoring is handled externally by `_autocorrelation_pitch_loss` on raw
    audio (Wiener-Khinchin autocorrelation, physically exact) rather than by a neural proxy layer.

    VAD mask is derived from Layer-3 target energy and applied identically to
    all four tensors so both layers share the exact same temporal support.

    Sliding windows (unfold) give (T_active − window_size) // step_size + 1
    overlapping windows of `window_size` frames (~320 ms at WavLM's ~50 Hz).
    Utterances shorter than `window_size` active frames are skipped.

    Texture has two axes:
      • Shape — angular distance on L6 std vectors (direction of fry).
      • Depth — L1 penalty on the L2 norms of those vectors (amount of fry).

    Total per item = identity + texture_weight × (texture_angle + texture_magnitude_weight × texture_magnitude).
    """
    B, T_gen, H = feat_gen_l3.shape
    T = min(T_gen, feat_tgt_l3.size(1))

    feat_gen_l3 = feat_gen_l3[:, :T, :]
    feat_tgt_l3 = feat_tgt_l3[:, :T, :]
    feat_gen_l6 = feat_gen_l6[:, :T, :]
    feat_tgt_l6 = feat_tgt_l6[:, :T, :]

    energy_tgt = torch.norm(feat_tgt_l3, dim=-1)   # (B, T) — VAD from L3

    loss_identity_total     = feat_gen_l3.new_zeros(1).squeeze()
    loss_texture_cos_total  = feat_gen_l6.new_zeros(1).squeeze()
    loss_texture_mag_total  = feat_gen_l6.new_zeros(1).squeeze()
    valid_batches = 0

    for b in range(B):
        max_e = energy_tgt[b].max()
        vad   = energy_tgt[b] > (max_e * energy_threshold)   # (T,)

        act_gen_l3 = feat_gen_l3[b][vad]
        act_tgt_l3 = feat_tgt_l3[b][vad]
        act_gen_l6 = feat_gen_l6[b][vad]
        act_tgt_l6 = feat_tgt_l6[b][vad]

        T_active = act_gen_l3.size(0)
        if T_active < window_size:
            continue

        # Sliding windows: (T_active, H).unfold(0, W, S) → (n_win, H, W).transpose → (n_win, W, H)
        gen_blocks_l3 = act_gen_l3.unfold(0, window_size, step_size).transpose(1, 2)
        tgt_blocks_l3 = act_tgt_l3.unfold(0, window_size, step_size).transpose(1, 2)
        gen_blocks_l6 = act_gen_l6.unfold(0, window_size, step_size).transpose(1, 2)
        tgt_blocks_l6 = act_tgt_l6.unfold(0, window_size, step_size).transpose(1, 2)
        # shapes: (n_win, window_size, H)

        # Layer 3 — identity / throat shape (mean per window)
        gen_mean_l3 = gen_blocks_l3.mean(dim=1)   # (n_win, H)
        tgt_mean_l3 = tgt_blocks_l3.mean(dim=1)
        sim_l3 = torch.clamp(F.cosine_similarity(gen_mean_l3, tgt_mean_l3, dim=-1), -0.99999, 0.99999)
        loss_identity_total = loss_identity_total + torch.arccos(sim_l3).mean() / math.pi

        # Layer 6 — texture / vocal fry (std per window)
        gen_std_l6 = gen_blocks_l6.std(dim=1)     # (n_win, H)
        tgt_std_l6 = tgt_blocks_l6.std(dim=1)
        sim_l6 = torch.clamp(F.cosine_similarity(gen_std_l6, tgt_std_l6, dim=-1), -0.99999, 0.99999)
        loss_texture_cos_total = loss_texture_cos_total + torch.arccos(sim_l6).mean() / math.pi

        gen_std_norm = torch.norm(gen_std_l6, p=2, dim=-1)   # (n_win,)
        tgt_std_norm = torch.norm(tgt_std_l6, p=2, dim=-1)
        loss_texture_mag_total = loss_texture_mag_total + F.l1_loss(gen_std_norm, tgt_std_norm)

        valid_batches += 1

    if valid_batches == 0:
        z = feat_gen_l3.sum() * 0.0 + feat_gen_l6.sum() * 0.0
        return z, z, z, z

    timbre      = loss_identity_total / valid_batches
    tex_cos     = loss_texture_cos_total / valid_batches
    tex_mag     = loss_texture_mag_total / valid_batches
    combined    = timbre + texture_weight * (tex_cos + texture_magnitude_weight * tex_mag)
    return combined, timbre, tex_cos, tex_mag


def _wavlm_rhythm_loss(feat_gen: Tensor, feat_tgt: Tensor) -> Tensor:
    """Frame-by-frame cosine distance on Layer-12 (lexical/phonetic) sequences.

    Layer 12 encodes phoneme identity at each WavLM frame (~50 Hz), so a
    frame-level cosine loss forces the ODE solver to place each phoneme at the
    correct time position.  Truncates to the shorter sequence to handle the
    ≤2-frame boundary mismatch between generated and target audio.
    """
    T = min(feat_gen.size(1), feat_tgt.size(1))
    sim = F.cosine_similarity(feat_gen[:, :T], feat_tgt[:, :T], dim=-1)  # (B, T)
    return 1.0 - sim.mean()


# ---------------------------------------------------------------------------
# Latent channel-wise normalization
# ---------------------------------------------------------------------------

def _compute_latent_stats(
    entries: list[dict],
    cache_dir: str | Path | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute per-channel mean and std over all latents in the dataset.

    Streams through latent files in one pass using Welford-style accumulation
    to avoid loading everything into memory.

    Returns: (ch_mean, ch_std) each of shape (C,) = (144,)
    """
    if cache_dir is not None:
        cache_path = Path(cache_dir) / "latent_channel_stats.pt"
        if cache_path.exists():
            _LOGGER.info("Loading cached latent channel stats from %s", cache_path)
            d = torch.load(cache_path, weights_only=True)
            return d["mean"], d["std"]

    n_frames = None
    ch_sum    = None
    ch_sum_sq = None

    for e in tqdm(entries, desc="Computing latent channel stats", leave=False):
        lat = torch.load(e["latent_path"], weights_only=True).float()  # (C, T)
        C, T = lat.shape
        if ch_sum is None:
            n_frames = torch.zeros(1, dtype=torch.float64)
            ch_sum    = torch.zeros(C, dtype=torch.float64)
            ch_sum_sq = torch.zeros(C, dtype=torch.float64)
        lat64 = lat.double()
        ch_sum    += lat64.sum(dim=1)
        ch_sum_sq += lat64.pow(2).sum(dim=1)
        n_frames  += T

    ch_mean = (ch_sum / n_frames).float()                                # (C,)
    ch_var  = (ch_sum_sq / n_frames - ch_mean.double().pow(2)).float()
    ch_std  = ch_var.clamp(min=1e-8).sqrt()                              # (C,)

    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        torch.save({"mean": ch_mean, "std": ch_std}, cache_path)
        _LOGGER.info("Saved latent channel stats → %s", cache_path)

    return ch_mean, ch_std


# ---------------------------------------------------------------------------
# Golden preset selection
# ---------------------------------------------------------------------------

def _vad_pool(h: Tensor, energy_threshold: float = 0.05) -> Tensor:
    """VAD-masked mean+std pooling on a single (T, H) hidden-state slice.

    Drops frames whose L2 norm is below `energy_threshold × max` (silence),
    then returns L2-normalised mean and std concatenated → (H*2,).
    Falls back to global pool if fewer than 2 active frames survive.
    """
    energy = torch.norm(h, dim=-1)          # (T,)
    vad    = energy > (energy.max() * energy_threshold)
    act    = h[vad]                          # (T_active, H)
    if act.size(0) < 2:
        act = h                              # fallback: use all frames
    mean = F.normalize(act.mean(0), p=2, dim=0)
    std  = F.normalize(act.std(0),  p=2, dim=0)
    return torch.cat([mean, std])            # (H*2,)


def _precompute_golden_features(
    wavlm: nn.Module,
    resample: torchaudio.transforms.Resample,
    golden_entries: list[dict],
    wavlm_layer: int,
    device: torch.device | str = "cpu",
    cache_dir: str | Path | None = None,
    batch_size: int = 32,
) -> Tensor:
    """Compute WavLM speaker features for every golden entry (once).

    If cache_dir is given, saves/loads a cache file named
    golden_wavlm_feats_layer{wavlm_layer}.pt so restarts are free.

    Returns: (N_golden, hidden_size * 2)
    """
    if cache_dir is not None:
        cache_path = Path(cache_dir) / f"golden_wavlm_feats_layer{wavlm_layer}.pt"
        if cache_path.exists():
            _LOGGER.info("Loading cached golden WavLM features from %s", cache_path)
            return torch.load(cache_path, weights_only=True)

    wavlm = wavlm.to(device)
    feats: list[Tensor] = []
    n_batches = (len(golden_entries) + batch_size - 1) // batch_size
    for batch_start in tqdm(range(0, len(golden_entries), batch_size),
                            total=n_batches,
                            desc="Pre-computing golden WavLM features", leave=False):
        batch = golden_entries[batch_start : batch_start + batch_size]

        # Load + resample each clip to 16 kHz mono
        clips: list[Tensor] = []
        for ge in batch:
            a = torch.load(ge["audio_path"], weights_only=True).float()
            if a.dim() == 1:
                a = a.unsqueeze(0)
            clips.append(resample(a.to(device)).squeeze(0))   # (T_16k,)

        # Pad to longest clip in the batch
        max_len = max(c.size(0) for c in clips)
        padded = torch.zeros(len(clips), max_len, device=device)
        attn_mask = torch.zeros(len(clips), max_len, dtype=torch.long, device=device)
        for j, c in enumerate(clips):
            padded[j, :c.size(0)] = c
            attn_mask[j, :c.size(0)] = 1

        with torch.no_grad():
            out = wavlm(input_values=padded, attention_mask=attn_mask,
                        output_hidden_states=True)

        h = out.hidden_states[wavlm_layer]   # (B, T_feat, H)
        audio_lens = attn_mask.sum(-1)       # (B,)
        feat_lens  = wavlm._get_feat_extract_output_lengths(audio_lens)  # (B,)

        for j in range(len(clips)):
            fl  = int(feat_lens[j].item())
            h_j = h[j, :fl]                 # (T_valid, H) — excludes padding
            feats.append(_vad_pool(h_j).cpu())

    result = torch.stack(feats, dim=0)   # (N_golden, feat_dim)

    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        torch.save(result, cache_path)
        _LOGGER.info("Saved golden WavLM features cache → %s", cache_path)

    return result


def _precompute_dataset_features(
    wavlm: nn.Module,
    resample: torchaudio.transforms.Resample,
    entries: list[dict],
    wavlm_layer: int,
    device: torch.device | str = "cpu",
    cache_dir: str | Path | None = None,
    batch_size: int = 32,
    max_duration_s: float = 5.0,
    audio_sr: int = 44100,
) -> Tensor:
    """Compute WavLM speaker features for every dataset entry (once).

    Returns: (N_items, hidden_size * 2) on CPU.
    """
    if cache_dir is not None:
        cache_path = Path(cache_dir) / f"dataset_wavlm_feats_layer{wavlm_layer}.pt"
        if cache_path.exists():
            _LOGGER.info("Loading cached dataset WavLM features from %s", cache_path)
            return torch.load(cache_path, weights_only=True)

    max_samples = int(max_duration_s * audio_sr)
    wavlm = wavlm.to(device)
    feats: list[Tensor] = []
    n_batches = (len(entries) + batch_size - 1) // batch_size
    for batch_start in tqdm(range(0, len(entries), batch_size),
                            total=n_batches,
                            desc="Pre-computing dataset WavLM features", leave=False):
        batch = entries[batch_start : batch_start + batch_size]
        clips: list[Tensor] = []
        for e in batch:
            a = torch.load(e["audio_path"], weights_only=True).float()
            if a.dim() == 1:
                a = a.unsqueeze(0)
            clips.append(resample(a[:, :max_samples].to(device)).squeeze(0))

        max_len = max(c.size(0) for c in clips)
        padded   = torch.zeros(len(clips), max_len, device=device)
        attn_mask = torch.zeros(len(clips), max_len, dtype=torch.long, device=device)
        for j, c in enumerate(clips):
            padded[j, :c.size(0)] = c
            attn_mask[j, :c.size(0)] = 1

        with torch.no_grad():
            out = wavlm(input_values=padded, attention_mask=attn_mask,
                        output_hidden_states=True)

        h = out.hidden_states[wavlm_layer]
        feat_lens = wavlm._get_feat_extract_output_lengths(attn_mask.sum(-1))
        for j in range(len(clips)):
            fl  = int(feat_lens[j].item())
            h_j = h[j, :fl]
            feats.append(_vad_pool(h_j).cpu())

    if not feats:
        raise RuntimeError(
            "_precompute_dataset_features: no features were computed. "
            f"entries={len(entries)} — check that audio_path files exist and are readable."
        )
    result = torch.stack(feats, dim=0)
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        torch.save(result, cache_path)
        _LOGGER.info("Saved dataset WavLM features cache → %s", cache_path)
    return result


def _select_closest_golden(
    wavlm: nn.Module,
    resample: torchaudio.transforms.Resample,
    golden_entries: list[dict],
    golden_feats: Tensor,            # (N_golden, feat_dim) — pre-computed
    speaker_audio_paths: list[str],
    wavlm_layer: int,
    n_probe: int = 5,
    device: torch.device | str = "cpu",
) -> dict:
    """Return the golden entry closest to the speaker using pre-computed feats."""
    wavlm = wavlm.to(device)
    probe_paths = random.sample(speaker_audio_paths, min(n_probe, len(speaker_audio_paths)))
    spk_feats: list[Tensor] = []
    for p in probe_paths:
        a = torch.load(p, weights_only=True).float()
        if a.dim() == 1:
            a = a.unsqueeze(0)
        a = a.unsqueeze(0).to(device)
        with torch.no_grad():
            spk_feats.append(_wavlm_speaker_features(wavlm, resample, a, wavlm_layer))
    spk_feat = torch.stack(spk_feats).mean(0)   # (1, feat_dim)

    sims = F.cosine_similarity(
        spk_feat.to(golden_feats),          # broadcast over N_golden
        golden_feats,
        dim=-1,
    )
    best_idx = int(sims.argmax().item())
    return golden_entries[best_idx]


def _speaker_lang(entries: list[dict], item_idxs: list[int]) -> str:
    """Return the most common 'lang' value among a speaker's items."""
    langs = [entries[i].get("lang", "unk") for i in item_idxs]
    return Counter(langs).most_common(1)[0][0]


# ---------------------------------------------------------------------------
# Lightning module
# ---------------------------------------------------------------------------

class GoldenStyleEmbeddingModel(lightning.LightningModule):
    """Optimises per-utterance style_ttl via latent + WavLM speaker losses."""

    def __init__(
        self,
        pt_dir: str,
        dataset: StyleOptimDataset,
        golden_entries: list[dict],
        # architecture
        n_style_ttl: int = 50,
        stl_dim_ttl: int = 256,
        # ODE solve
        n_ode_steps: int = 3,
        # loss weights
        lambda_lat:   float = 1.0,
        lambda_wavlm: float = 1.0,
        loss_lat_mode: str  = "velocity",  # "velocity" | "ode" | "regression"
        # WavLM
        wavlm_model: str = "microsoft/wavlm-base-plus",
        wavlm_layer: int = 3,
        audio_sr:    int = 44100,
        # training
        learning_rate: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        lr_schedule: str = "cosine",   # "cosine" | "step" | "exponential" | "constant"
        lr_step_size: int = 300_000,   # steps between LR drops (step / exponential)
        lr_step_gamma: float = 0.5,    # multiplicative factor (step / exponential)
        # initialisation
        n_probe: int = 5,
        golden_feats_cache_dir: str | Path | None = None,
        # sequence length
        max_lat_len: int = 900,
        # lr warmup
        warmup_steps: int = 500,
        # style mode
        style_mode: str = "ttl",   # "ttl" | "dp" | "both"
        n_style_dp: int = 8,
        stl_dim_dp: int = 16,
        lambda_dp:  float = 1.0,
        lambda_elastic: float = 0.0,
        lambda_rhythm: float = 0.0,
        wavlm_rhythm_layer: int = 12,
        rhythm_pool_size: int = 5,
        wavlm_texture_layer: int = 6,
        timbre_window_size: int = 16,
        timbre_step_size: int = 4,
        timbre_energy_threshold: float = 0.025,
        texture_magnitude_weight: float = 0.5,
        texture_weight: float = 1.2,
        autocorr_pitch_scale: float = 2.0,
        spectral_anchor_bins: int = 10,
        spectral_anchor_scale: float = 0.0,
        spectral_transition_bins: int = 40,
        spectral_transition_scale: float = 0.0,
        clamp_hypersphere: bool = True,
        val_audio_log_every: int = 10,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["dataset", "golden_entries"])

        n_items  = len(dataset)
        flat_ttl = n_style_ttl * stl_dim_ttl

        # ── Learnable per-utterance style_ttl ─────────────────────────────
        self.style_ttl_emb = nn.Embedding(n_items, flat_ttl, sparse=True)

        # ── Learnable per-utterance style_dp (Duration Predictor style) ───
        _train_dp = style_mode in ("dp", "both")
        if _train_dp:
            flat_dp = n_style_dp * stl_dim_dp
            self.style_dp_emb = nn.Embedding(n_items, flat_dp, sparse=True)
        else:
            self.style_dp_emb = None

        # ── Frozen TTS modules ─────────────────────────────────────────────
        lat_wrapper = TextToLatentWrapper()
        lat_wrapper.load_from_pt(pt_dir)
        lat_wrapper.requires_grad_(False)
        lat_wrapper.eval()
        self.lat_wrapper = lat_wrapper

        speech_decoder = SpeechDecoder.load(os.path.join(pt_dir, "vocoder.pt"))
        speech_decoder.requires_grad_(False)
        speech_decoder.eval()
        self.speech_decoder = speech_decoder

        if _train_dp:
            dur_predictor = DurationPredictor.load(os.path.join(pt_dir, "duration_predictor.pt"))
            dur_predictor.requires_grad_(False)
            dur_predictor.eval()
            self.dur_predictor = dur_predictor
        else:
            self.dur_predictor = None

        # ── WavLM (frozen weights, gradients flow through activations) ─────
        # Always loaded so checkpoints are structurally identical regardless of
        # lambda_wavlm.  When lambda_wavlm=0, on_fit_start offloads it to CPU so
        # it consumes no GPU memory during training.
        wavlm = AutoModel.from_pretrained(wavlm_model)
        for p in wavlm.parameters():
            p.requires_grad_(False)
        wavlm.eval()
        self.wavlm = wavlm
        self.resample = torchaudio.transforms.Resample(audio_sr, 16000)
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=1024, hop_length=256, n_mels=80,
        )

        # ── Initialise embeddings from closest golden preset ───────────────
        _LOGGER.info("Selecting closest golden preset per speaker (WavLM)…")
        spk_to_items = dataset.speaker_to_items()
        speaker_audio: dict[int, list[str]] = {
            sid: [dataset.entries[i]["audio_path"] for i in idxs]
            for sid, idxs in spk_to_items.items()
        }

        init_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.resample = self.resample.to(init_device)

        golden_feats = _precompute_golden_features(
            self.wavlm, self.resample, golden_entries, wavlm_layer,
            device=init_device,
            cache_dir=golden_feats_cache_dir,
        )

        # ── Per-utterance WavLM features (cached) — reused for both matching and loss ──
        _LOGGER.info("Pre-computing per-utterance WavLM target features…")
        dataset_feats = _precompute_dataset_features(
            self.wavlm, self.resample, dataset.entries, wavlm_layer,
            device=init_device,
            cache_dir=golden_feats_cache_dir,
            audio_sr=audio_sr,
        ).cpu()   # (n_items, feat_dim), kept on CPU
        self._wavlm_feats_tgt = dataset_feats

        # ── Speaker → golden mapping (batched cosine similarity, computed once) ─
        # For each speaker, average the pre-computed WavLM features of all their
        # items, then find the closest golden entry in one matrix multiply.
        # This replaces the old per-speaker WavLM re-inference loop (was ~1h30).
        # spk_ids / best_idx are reused for both TTL and DP initialisation.
        _LOGGER.info("Computing speaker → golden mapping via batched cosine similarity…")
        spk_ids = sorted(spk_to_items.keys())
        spk_feats = torch.stack([
            dataset_feats[spk_to_items[sid]].mean(0) for sid in spk_ids
        ])
        spk_norm    = F.normalize(spk_feats.float(), dim=-1)
        golden_norm = F.normalize(golden_feats.float().cpu(), dim=-1)
        sims     = spk_norm @ golden_norm.T       # (n_speakers, n_golden)

        # English-only warm start: all speakers are initialised from the closest English
        # golden entry.  Using a single language anchor avoids baking cross-language
        # phonotactic grids into the initial cross-attention rhythm, and English has the
        # most golden coverage.  Fall back to the full golden pool if no English entry exists.
        golden_langs = [e.get("lang", "unk") for e in golden_entries]
        en_mask = torch.tensor([gl == "en" for gl in golden_langs], dtype=torch.bool)
        if en_mask.any():
            sims = sims.masked_fill(~en_mask.unsqueeze(0), -1e9)
            _LOGGER.info(
                "Warm-start: restricting golden pool to %d English entries (out of %d)",
                int(en_mask.sum().item()), len(golden_entries),
            )
        else:
            _LOGGER.warning("No English golden entries found — using full golden pool for warm start")

        best_idx = sims.argmax(dim=-1).tolist()   # (n_speakers,)

        # ── TTL initialisation ────────────────────────────────────────────
        ttl_init_cache = (
            Path(golden_feats_cache_dir) / "ttl_init_lang.pt"
            if golden_feats_cache_dir is not None else None
        )

        if ttl_init_cache is not None and ttl_init_cache.exists():
            _LOGGER.info("Loading cached ttl_init from %s", ttl_init_cache)
            ttl_init = torch.load(ttl_init_cache, weights_only=True)
            if ttl_init.shape != (n_items, flat_ttl):
                _LOGGER.warning(
                    "Cached ttl_init shape %s doesn't match expected (%d, %d) — recomputing",
                    tuple(ttl_init.shape), n_items, flat_ttl,
                )
                ttl_init = None
        else:
            ttl_init = None

        if ttl_init is None:
            ttl_init = torch.zeros(n_items, flat_ttl)
            for j, sid in enumerate(tqdm(spk_ids, desc="Loading golden style_ttl")):
                closest = golden_entries[best_idx[j]]
                stl_ttl = torch.load(closest["style_ttl_path"], weights_only=True).float()
                for i in spk_to_items[sid]:
                    ttl_init[i] = stl_ttl.view(flat_ttl)
            if ttl_init_cache is not None:
                ttl_init_cache.parent.mkdir(parents=True, exist_ok=True)
                torch.save(ttl_init, ttl_init_cache)
                _LOGGER.info("Saved ttl_init cache → %s", ttl_init_cache)

        self.style_ttl_emb.weight.data.copy_(ttl_init)
        self._n_style_ttl = n_style_ttl
        self._stl_dim_ttl = stl_dim_ttl

        # Hypersphere constraint: mean per-token L2 norm of the golden initialisation.
        # _loss projects each embedding token onto this radius so norm inflation can't
        # corrupt the cross-attention temperature in the vector field.
        with torch.no_grad():
            _ttl_view  = ttl_init.view(n_items, n_style_ttl, stl_dim_ttl)
            _init_norm = _ttl_view.norm(p=2, dim=-1).mean()
        self.register_buffer("initial_ttl_norm", _init_norm)
        _LOGGER.info("TTL hypersphere radius (initial_ttl_norm): %.4f", _init_norm.item())
        # Elastic band anchor: frozen snapshot of the golden-initialised weights.
        self.register_buffer(
            "initial_ttl_emb",
            self.style_ttl_emb.weight.data.clone().detach(),
        )

        # ── DP embedding initialisation (same speaker→golden mapping) ─────
        if _train_dp:
            flat_dp = n_style_dp * stl_dim_dp
            dp_init_cache = (
                Path(golden_feats_cache_dir) / "dp_init_lang.pt"
                if golden_feats_cache_dir is not None else None
            )
            dp_init = None
            if dp_init_cache is not None and dp_init_cache.exists():
                _LOGGER.info("Loading cached dp_init from %s", dp_init_cache)
                dp_init = torch.load(dp_init_cache, weights_only=True)
                if dp_init.shape != (n_items, flat_dp):
                    _LOGGER.warning(
                        "Cached dp_init shape %s doesn't match expected (%d, %d) — recomputing",
                        tuple(dp_init.shape), n_items, flat_dp,
                    )
                    dp_init = None

            if dp_init is None:
                _LOGGER.info("Initialising style_dp_emb from golden presets…")
                dp_init = torch.zeros(n_items, flat_dp)
                for j, sid in enumerate(tqdm(spk_ids, desc="Loading golden style_dp")):
                    closest = golden_entries[best_idx[j]]
                    stl_dp = torch.load(closest["style_dp_path"], weights_only=True).float()
                    for i in spk_to_items[sid]:
                        dp_init[i] = stl_dp.view(flat_dp)
                if dp_init_cache is not None:
                    dp_init_cache.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(dp_init, dp_init_cache)
                    _LOGGER.info("Saved dp_init cache → %s", dp_init_cache)

            self.style_dp_emb.weight.data.copy_(dp_init)
            self._n_style_dp = n_style_dp
            self._stl_dim_dp = stl_dim_dp

            with torch.no_grad():
                _dp_view      = dp_init.view(n_items, n_style_dp, stl_dim_dp)
                _init_dp_norm = _dp_view.norm(p=2, dim=-1).mean()
            self.register_buffer("initial_dp_norm", _init_dp_norm)
            _LOGGER.info("DP  hypersphere radius (initial_dp_norm):  %.4f", _init_dp_norm.item())
            self.register_buffer(
                "initial_dp_emb",
                self.style_dp_emb.weight.data.clone().detach(),
            )

        # ── Channel-wise latent normalization stats ────────────────────────────
        _LOGGER.info("Computing latent channel-wise normalization stats…")
        ch_mean, ch_std = _compute_latent_stats(
            dataset.entries, cache_dir=golden_feats_cache_dir
        )
        self.register_buffer("lat_ch_mean", ch_mean)   # (C,)
        self.register_buffer("lat_ch_std",  ch_std)    # (C,)

        # Offload WavLM and resample to CPU now that init is done.
        # on_fit_start will keep them there when lambda_wavlm=0.
        self.wavlm.cpu()
        self.resample.cpu()

        # Buffer for validation audio pairs, flushed to W&B at epoch end.
        self._val_audio_buffer: list[dict] = []
        self._val_audio_last_logged_step: int = -1  # global_step when GT+gen were last uploaded
        self._val_audio_gt_logged: bool = False      # GT clips are uploaded only once per run

    # ------------------------------------------------------------------
    # Hooks — keep frozen modules in eval mode
    # ------------------------------------------------------------------

    def on_fit_start(self) -> None:
        # Lightning's model.to(device) moves everything to GPU.  Offload modules that
        # are unused during training to CPU to free GPU memory for larger batches.
        if self.hparams["lambda_wavlm"] == 0 and self.hparams.get("lambda_rhythm", 0) == 0:
            self.speech_decoder.cpu()
            self.wavlm.cpu()
            self.resample.cpu()
        if self.dur_predictor is not None and self.hparams.get("lambda_dp", 0) == 0:
            self.dur_predictor.cpu()

    def on_train_batch_start(self, batch, batch_idx) -> None:
        self.lat_wrapper.eval()
        self.speech_decoder.eval()
        self.wavlm.eval()
        if self.dur_predictor is not None:
            self.dur_predictor.eval()

    def on_after_backward(self) -> None:
        style_mode = self.hparams.get("style_mode", "ttl")
        for name, emb in [("ttl", self.style_ttl_emb),
                          ("dp",  self.style_dp_emb)]:
            if emb is None:
                continue
            # Skip grad check for embeddings not active in current mode
            if name == "ttl" and style_mode == "dp":
                continue
            if name == "dp" and style_mode == "ttl":
                continue
            g = emb.weight.grad
            if g is None:
                _LOGGER.warning(
                    "on_after_backward: style_%s_emb.weight.grad is None — "
                    "gradient is not reaching the embedding table!", name,
                )
                continue
            gnorm = g.norm().item()
            if gnorm != gnorm:
                _LOGGER.warning(
                    "on_after_backward: style_%s_emb gradient norm is NaN", name,
                )
            self.log(f"grad_norm_style_{name}_emb", gnorm, on_step=True, prog_bar=True)

    # ------------------------------------------------------------------
    # Latent normalization helpers
    # ------------------------------------------------------------------

    def _normalize_lat(self, lat: Tensor) -> Tensor:
        """(B, C, T) raw latent → channel-wise z-score for TTL input."""
        m = self.lat_ch_mean.to(lat.device, dtype=lat.dtype).view(1, -1, 1)
        s = self.lat_ch_std .to(lat.device, dtype=lat.dtype).view(1, -1, 1)
        return (lat - m) / s

    def _denormalize_lat(self, lat: Tensor) -> Tensor:
        """(B, C, T) normalized latent → raw latent for vocoder input."""
        m = self.lat_ch_mean.to(lat.device, dtype=lat.dtype).view(1, -1, 1)
        s = self.lat_ch_std .to(lat.device, dtype=lat.dtype).view(1, -1, 1)
        return lat * s + m

    # Differentiable ODE solve
    # ------------------------------------------------------------------

    def _differentiable_predict(
        self,
        txt_ids: Tensor,
        stl_emb: Tensor,   # (B, n_style_ttl, stl_dim_ttl)
        txt_msk: Tensor,
        lat_msk: Tensor,   # (B, 1, T_lat) — from GT latent shape
        n_steps: int,
        z: Tensor | None = None,
    ) -> Tensor:
        """Euler ODE; run in float32 to avoid bf16 NaN in attention.

        Each ODE step is gradient-checkpointed: activations are recomputed
        during backward rather than stored, cutting activation memory by ~n_steps.
        """
        B = txt_ids.size(0)
        T = lat_msk.size(-1)
        dev = txt_ids.device
        with torch.autocast(device_type=dev.type, enabled=False):
            stl_f32  = stl_emb.float()
            msk_f32  = lat_msk.float()
            tmsk_f32 = txt_msk.float()
            txt_emb  = self.lat_wrapper.text_encoder(
                txt_ids, stl_emb=stl_f32, txt_msk=tmsk_f32
            )
            if z is None:
                z = torch.randn(B, self.lat_wrapper.latent_dim, T, device=dev)
            else:
                z = z.to(device=dev, dtype=torch.float32)
            dt = torch.full((B,), 1.0 / n_steps, device=dev)
            vf = self.lat_wrapper.vector_field
            for i in range(n_steps):
                t = torch.full((B,), i / n_steps, device=dev)
                z = grad_checkpoint(
                    vf.solve,
                    z, txt_emb, stl_f32, msk_f32, tmsk_f32, t, dt,
                    use_reentrant=False,
                )
        return (z * msk_f32).to(stl_emb.dtype)

    def _velocity_matching_loss(
        self,
        txt_ids: Tensor,
        stl_emb: Tensor,
        txt_msk: Tensor,
        lat_gt:  Tensor,   # (B, 144, T)
        lat_msk: Tensor,   # (B, 1, T)
    ) -> Tensor:
        """Flow-matching velocity loss: one VFE forward pass, no ODE integration.

        Samples z_0 ~ N(0,1) and t ~ U(0,1), builds the interpolant z_t, and
        minimises masked L1 between the predicted velocity and the ideal velocity
        toward lat_gt.  Gradient path: stl_emb → text_encoder + VFE (one pass) → loss.
        """
        B   = txt_ids.size(0)
        dev = txt_ids.device
        with torch.autocast(device_type=dev.type, enabled=False):
            stl_f32  = stl_emb.float()
            msk_f32  = lat_msk.float()
            tmsk_f32 = txt_msk.float()
            lat_f32  = lat_gt.float()
            txt_emb  = self.lat_wrapper.text_encoder(
                txt_ids, stl_emb=stl_f32, txt_msk=tmsk_f32
            )
            z_0 = torch.randn_like(lat_f32)
            t   = torch.rand(B, device=dev)
            t_b = t[:, None, None]
            z_t = (1.0 - self.lat_wrapper.alpha * t_b) * z_0 + t_b * lat_f32
            v_hat = self.lat_wrapper.vector_field.compute_velocity(
                z_t, txt_emb, stl_f32, msk_f32, tmsk_f32, t
            )
            v_tgt   = lat_f32 - self.lat_wrapper.alpha * z_0
            n_valid = msk_f32.sum() * v_hat.size(1)
            loss    = ((v_hat - v_tgt).abs() * msk_f32).sum() / n_valid.clamp(min=1)
        return loss.to(stl_emb.dtype)

    # ------------------------------------------------------------------
    # Validation audio generation (W&B logging)
    # ------------------------------------------------------------------

    def _generate_val_audio(self, batch: StyleOptimBatch) -> list[dict]:
        """ODE-decode one validation batch (inference-only, no grad checkpointing).

        Returns a list of dicts — one per item in the batch — each containing:
          item_id  : int
          gen_wav  : 1-D float32 CPU tensor  (generated)
          tgt_wav  : 1-D float32 CPU tensor  (reference, trimmed to actual length)
        """
        B        = batch.txt_ids.size(0)
        item_ids = batch.item_ids.to(self.device)
        dev      = self.device

        lat_msk = batch.lat_msk.to(dev)
        txt_ids = batch.txt_ids.to(dev)
        txt_msk = batch.txt_msk.to(dev)

        max_lat_len = self.hparams.get("max_lat_len", 900)
        if lat_msk.size(-1) > max_lat_len:
            lat_msk = lat_msk[:, :, :max_lat_len]
        if txt_ids.size(1) > 950:
            txt_ids = txt_ids[:, :950]
            txt_msk = txt_msk[:, :, :950]

        stl_flat = self.style_ttl_emb(item_ids)
        stl_emb  = stl_flat.view(B, self._n_style_ttl, self._stl_dim_ttl)
        if self.hparams.get("clamp_hypersphere", True):
            stl_emb = F.normalize(stl_emb, p=2, dim=-1) * self.initial_ttl_norm

        T_lat   = lat_msk.size(-1)
        z = torch.stack([
            torch.randn(
                self.lat_wrapper.latent_dim,
                self.hparams.get("max_lat_len", 900),
                generator=torch.Generator().manual_seed(int(iid.item())),
            )[:, :T_lat]
            for iid in item_ids.cpu()
        ]).to(device=dev, dtype=torch.float32)

        # Plain Euler ODE — no grad_checkpoint so this is safe under no_grad.
        n_steps  = self.hparams["n_ode_steps"]
        with torch.autocast(device_type=dev.type, enabled=False):
            stl_f32  = stl_emb.float()
            msk_f32  = lat_msk.float()
            tmsk_f32 = txt_msk.float()
            txt_emb  = self.lat_wrapper.text_encoder(
                txt_ids, stl_emb=stl_f32, txt_msk=tmsk_f32
            )
            dt = torch.full((B,), 1.0 / n_steps, device=dev)
            vf = self.lat_wrapper.vector_field
            for step in range(n_steps):
                t = torch.full((B,), step / n_steps, device=dev)
                z = vf.solve(z, txt_emb, stl_f32, msk_f32, tmsk_f32, t, dt)
        lat_gen = (z * msk_f32).to(stl_emb.dtype)

        # speech_decoder may be on CPU (when wavlm/rhythm losses are disabled)
        dec        = self.speech_decoder
        dec_device = next(dec.parameters()).device
        audio_gen  = dec(lat_gen.to(dec_device)).cpu()   # (B, T_gen)

        results = []
        for i in range(B):
            tgt_len = int(batch.audio_lens[i].item())
            # Trim trailing vocoder noise: the decoder processes all T_lat frames,
            # including zero-padded ones past the actual utterance end, producing
            # artefact noise.  Clamping to the reference duration removes it.
            gen_wav = audio_gen[i].float()[:tgt_len]
            results.append({
                "item_id": int(item_ids[i].item()),
                "gen_wav": gen_wav,
                "tgt_wav": batch.audio[i, 0, :tgt_len].float().cpu(),
            })
        return results

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def _loss(
        self, batch: StyleOptimBatch
    ) -> dict[str, Tensor]:
        """Returns a dict of all scalar losses (raw and total)."""
        B        = batch.txt_ids.size(0)
        item_ids = batch.item_ids.to(self.device)
        # Full-length ids/mask used by DP (DPTextEncoder has no RoPE limit)
        txt_ids_full = batch.txt_ids.to(self.device)
        txt_msk_full = batch.txt_msk.to(self.device)
        lat_gt   = batch.lat_gt.to(self.device)   # (B, 144, T_lat)
        lat_msk  = batch.lat_msk.to(self.device)  # (B, 1,   T_lat)

        # Crop to RoPE limit (VFE RoPE table is 1000 positions for both lat and txt).
        # Always start at 0: a single shared random offset across the batch would push
        # short samples out of their valid region → lat_len=0 → RoPE divides by zero → NaN.
        max_lat_len = self.hparams.get("max_lat_len", 900)
        if lat_gt.size(-1) > max_lat_len:
            lat_gt  = lat_gt [:, :, :max_lat_len]
            lat_msk = lat_msk[:, :, :max_lat_len]

        max_txt_len = 950   # VFE text-key RoPE table is also 1000
        if txt_ids_full.size(1) > max_txt_len:
            txt_ids = txt_ids_full[:, :max_txt_len]
            txt_msk = txt_msk_full[:, :, :max_txt_len]
        else:
            txt_ids = txt_ids_full
            txt_msk = txt_msk_full

        stl_flat = self.style_ttl_emb(item_ids)
        stl_emb  = stl_flat.view(B, self._n_style_ttl, self._stl_dim_ttl)
        if self.hparams.get("clamp_hypersphere", True):
            stl_emb = F.normalize(stl_emb, p=2, dim=-1) * self.initial_ttl_norm

        ll   = self.hparams["lambda_lat"]
        lw   = self.hparams["lambda_wavlm"]
        le   = self.hparams.get("lambda_elastic", 0.0)
        mode = self.hparams.get("loss_lat_mode", "velocity")

        lr = self.hparams.get("lambda_rhythm", 0.0)

        # Fixed z per utterance (seeded by item_id) for consistent ODE trajectories.
        # Generated upfront so both the latent-loss and WavLM paths share the same z.
        needs_ode = (ll > 0 and mode == "ode") or lw > 0 or lr > 0
        if needs_ode:
            max_T = self.hparams.get("max_lat_len", 900)
            T_lat = lat_msk.size(-1)
            base_seed = self.hparams.get("seed", 42)
            z_fixed = torch.stack([
                torch.randn(
                    self.lat_wrapper.latent_dim, max_T,
                    generator=torch.Generator().manual_seed(
                        base_seed + self.global_step * len(item_ids) + i
                    ),
                )[:, :T_lat]
                for i, _ in enumerate(item_ids.cpu())
            ])
        else:
            z_fixed = None

        # ── Latent loss ────────────────────────────────────────────────────
        zero = torch.zeros(1, device=self.device)
        if ll > 0:
            if mode == "velocity":
                loss_lat = self._velocity_matching_loss(
                    txt_ids, stl_emb, txt_msk, lat_gt, lat_msk
                )
                lat_gen = None
            elif mode == "regression":
                # Sanity-check mode: regress stl_emb to the oracle output of the frozen
                # TTL style encoder applied to the GT latent.  No VFE or vocoder involved —
                # this verifies that the embedding table is actually trainable before
                # debugging the longer gradient chains.
                with torch.no_grad():
                    oracle_stl = self.lat_wrapper.style_encoder(lat_gt.float(), lat_msk)  # (B, n_style, stl_dim)
                loss_lat = F.mse_loss(stl_emb.float(), oracle_stl)
                lat_gen = None
            else:  # "ode"
                lat_gen = self._differentiable_predict(
                    txt_ids, stl_emb, txt_msk, lat_msk,
                    n_steps=self.hparams["n_ode_steps"], z=z_fixed,
                )
                n_valid  = lat_msk.sum() * lat_gen.size(1)
                loss_lat = ((lat_gen - lat_gt).abs() * lat_msk).sum() / n_valid.clamp(min=1)
        else:
            loss_lat = zero
            lat_gen  = None

        # ── WavLM speaker-identity and rhythm losses ──────────────────────
        # Single WavLM forward pass on generated audio extracts both Layer-3
        # (timbre) and Layer-12 (rhythm) in one shot to avoid redundant inference.
        if lw > 0 or lr > 0:
            if lat_gen is None:
                lat_gen = self._differentiable_predict(
                    txt_ids, stl_emb, txt_msk, lat_msk,
                    n_steps=self.hparams["n_ode_steps"], z=z_fixed,
                )
            audio_gen = self.speech_decoder(lat_gen).unsqueeze(1)   # (B, 1, T_gen)
            # Zero out samples beyond each item's actual audio length so the generated
            # audio has the same silence-padding as batch.audio (the reference).
            # Without this, zero-padded latent frames decode into artefact noise that
            # corrupts WavLM features asymmetrically vs the silent-padded reference.
            T_gen  = audio_gen.size(-1)
            alen   = batch.audio_lens.to(self.device)
            amask  = (torch.arange(T_gen, device=self.device).unsqueeze(0) < alen.unsqueeze(1)).unsqueeze(1)
            audio_gen = audio_gen * amask.to(audio_gen.dtype)
            wavlm_layer = self.hparams["wavlm_layer"]
            _max_wav = self.hparams["audio_sr"] * 5
            x_gen = self.resample(audio_gen[:, :, :_max_wav]).squeeze(1)
            wavlm_out_gen = self.wavlm(input_values=x_gen, output_hidden_states=True)

            # Single target WavLM pass — hidden states shared by both timbre and
            # rhythm losses, avoiding a redundant forward when both are active.
            with torch.no_grad():
                x_tgt = self.resample(
                    batch.audio.to(self.device)[:, :, :_max_wav]
                ).squeeze(1)
                wavlm_out_tgt = self.wavlm(input_values=x_tgt, output_hidden_states=True)

            if lw > 0:
                texture_layer = self.hparams.get("wavlm_texture_layer", 6)
                h3_gen = wavlm_out_gen.hidden_states[wavlm_layer].float()
                h3_tgt = wavlm_out_tgt.hidden_states[wavlm_layer].float()
                h6_gen = wavlm_out_gen.hidden_states[texture_layer].float()
                h6_tgt = wavlm_out_tgt.hidden_states[texture_layer].float()
                loss_speaker, loss_timbre, loss_texture_cos, loss_texture_mag = _wavlm_speaker_loss(
                    h3_gen, h3_tgt,
                    h6_gen, h6_tgt,
                    energy_threshold=self.hparams.get("timbre_energy_threshold", 0.025),
                    window_size=self.hparams.get("timbre_window_size", 16),
                    step_size=self.hparams.get("timbre_step_size", 4),
                    texture_magnitude_weight=self.hparams.get("texture_magnitude_weight", 0.5),
                    texture_weight=self.hparams.get("texture_weight", 1.2),
                )
                loss_autocorr = _autocorrelation_pitch_loss(x_gen, x_tgt)
                loss_wavlm = (
                    self.hparams.get("autocorr_pitch_scale", 2.0) * loss_autocorr
                    + loss_speaker
                )
                anchor_scale     = self.hparams.get("spectral_anchor_scale", 0.0)
                transition_scale = self.hparams.get("spectral_transition_scale", 0.0)
                if anchor_scale > 0 or transition_scale > 0:
                    loss_anchor, loss_transition = _dual_band_pitch_loss(
                        x_gen, x_tgt,
                        self.mel_transform,
                        n_anchor_bins=self.hparams.get("spectral_anchor_bins", 10),
                        n_transition_bins=self.hparams.get("spectral_transition_bins", 40),
                    )
                    loss_wavlm = (
                        loss_wavlm
                        + anchor_scale * loss_anchor
                        + transition_scale * loss_transition
                    )
                else:
                    loss_anchor     = zero
                    loss_transition = zero
            else:
                loss_wavlm      = zero
                loss_timbre     = zero
                loss_texture_cos = zero
                loss_texture_mag = zero
                loss_autocorr   = zero
                loss_anchor     = zero
                loss_transition = zero

            if lr > 0:
                rhythm_layer = self.hparams.get("wavlm_rhythm_layer", 12)
                rhythm_pool  = self.hparams.get("rhythm_pool_size", 5)
                h12_gen = wavlm_out_gen.hidden_states[rhythm_layer]          # (B, T, H)
                h12_tgt = wavlm_out_tgt.hidden_states[rhythm_layer].to(h12_gen.dtype)
                if rhythm_pool > 1:
                    pad = rhythm_pool // 2
                    h12_gen = F.avg_pool1d(
                        h12_gen.transpose(1, 2), kernel_size=rhythm_pool, stride=1, padding=pad
                    ).transpose(1, 2)
                    h12_tgt = F.avg_pool1d(
                        h12_tgt.transpose(1, 2), kernel_size=rhythm_pool, stride=1, padding=pad
                    ).transpose(1, 2)
                loss_rhythm = _wavlm_rhythm_loss(h12_gen, h12_tgt)
            else:
                loss_rhythm = zero
        else:
            loss_wavlm = zero
            loss_rhythm = zero

        # ── DP duration loss ───────────────────────────────────────────────
        ld = self.hparams.get("lambda_dp", 0.0)
        if ld > 0 and self.dur_predictor is not None:
            stl_dp_flat = self.style_dp_emb(item_ids)   # (B, n_style_dp * stl_dim_dp)
            stl_dp = stl_dp_flat.view(B, self._n_style_dp, self._stl_dim_dp).float()
            if self.hparams.get("clamp_hypersphere", True):
                stl_dp = F.normalize(stl_dp, p=2, dim=-1) * self.initial_dp_norm.float()
            with torch.autocast(device_type=self.device.type, enabled=False):
                dur_pred = self.dur_predictor(
                    txt_ids_full, stl_dp, txt_msk_full.float()
                )  # (B,) seconds
            # Exclude truncated items from the DP loss entirely.
            # A truncated latent means the full text corresponds to a longer
            # duration than the portion we trained on, so (full_text, scaled_dur)
            # is an inconsistent pair that causes a residual ~5 s loss the
            # optimizer cannot resolve.
            actual_dur = batch.audio_lens.float().to(self.device) / self.hparams["audio_sr"]
            lat_full_lens = batch.lat_msk.to(self.device).sum(-1).squeeze(1).float()  # (B,)
            lat_crop_lens = lat_msk.sum(-1).squeeze(1).float()                         # (B,)
            not_truncated = lat_crop_lens >= lat_full_lens   # (B,) bool
            if not_truncated.any():
                loss_dp = F.l1_loss(dur_pred[not_truncated], actual_dur[not_truncated])
            else:
                loss_dp = zero
        else:
            loss_dp = zero

        # ── Elastic band L2 regularization ────────────────────────────────────
        if le > 0:
            init_ttl     = self.initial_ttl_emb[item_ids]
            loss_elastic = F.mse_loss(stl_flat.float(), init_ttl.float())
            # if self.style_dp_emb is not None:
            #     stl_dp_e = self.style_dp_emb(item_ids)
            #     init_dp  = self.initial_dp_emb[item_ids]
            #     loss_elastic = loss_elastic + F.mse_loss(stl_dp_e.float(), init_dp.float())
        else:
            loss_elastic = zero

        loss_total = zero.clone()
        if ll > 0:
            loss_total = loss_total + ll * loss_lat
        if lw > 0:
            loss_total = loss_total + lw * loss_wavlm
        if lr > 0:
            loss_total = loss_total + lr * loss_rhythm
        if ld > 0:
            loss_total = loss_total + ld * loss_dp
        if le > 0:
            loss_total = loss_total + le * loss_elastic
        return {
            "loss_lat":          loss_lat,
            "loss_wavlm":        loss_wavlm,
            "loss_timbre":       loss_timbre,
            "loss_texture_cos":  loss_texture_cos,
            "loss_texture_mag":  loss_texture_mag,
            "loss_autocorr":     loss_autocorr,
            "loss_anchor":       loss_anchor,
            "loss_transition":   loss_transition,
            "loss_rhythm":       loss_rhythm,
            "loss_dp":           loss_dp,
            "loss_elastic":      loss_elastic,
            "loss_total":        loss_total,
        }

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def training_step(self, batch: StyleOptimBatch, _batch_idx: int) -> Tensor:
        losses = self._loss(batch)
        B = batch.txt_ids.size(0)
        self.log_dict(losses, batch_size=B, on_step=True, on_epoch=False)
        self.log(
            "emb_weight_norm",
            self.style_ttl_emb.weight.data.norm().item(),
            on_step=True, prog_bar=False,
        )
        return losses["loss_total"]

    def validation_step(self, batch: StyleOptimBatch, _batch_idx: int) -> None:
        with torch.no_grad():
            losses = self._loss(batch)
        B = batch.txt_ids.size(0)
        val_losses = {f"val_{k}": v for k, v in losses.items()}
        self.log_dict(val_losses, batch_size=B, prog_bar=True, sync_dist=True)
        import wandb as _wandb
        if _wandb.run is not None:
            try:
                with torch.no_grad():
                    self._val_audio_buffer.extend(self._generate_val_audio(batch))
            except Exception as exc:
                _LOGGER.warning("val audio generation failed (batch %d): %s", _batch_idx, exc, exc_info=True)

    def on_validation_epoch_end(self) -> None:
        log_every = self.hparams.get("val_audio_log_every", 10)
        # Always clear the buffer; only upload on the throttled steps.
        buf = self._val_audio_buffer[:]
        self._val_audio_buffer.clear()

        import wandb as _wandb
        if _wandb.run is None or not buf:
            return
        step = self.global_step
        if self._val_audio_last_logged_step >= 0 and step - self._val_audio_last_logged_step < log_every:
            return

        _LOGGER.info("Logging %d val audio clips to W&B (global_step %d)", len(buf), step)
        src_sr  = self.hparams["audio_sr"]
        log_sr  = 16000   # resample to 16 kHz for W&B — reduces file size ~2.75×
        resamp  = torchaudio.transforms.Resample(src_sr, log_sr)
        buf.sort(key=lambda e: e["item_id"])
        gen_clips: list = []
        tgt_clips: list = []
        for entry in buf:
            iid = entry["item_id"]
            gen = entry["gen_wav"]
            tgt = entry["tgt_wav"]
            # Peak-normalise for fair volume comparison — does not affect losses.
            gen = gen / gen.abs().max().clamp(min=1e-6)
            tgt = tgt / tgt.abs().max().clamp(min=1e-6)
            gen16 = resamp(gen.unsqueeze(0)).squeeze(0)
            tgt16 = resamp(tgt.unsqueeze(0)).squeeze(0)
            gen_clips.append(_wandb.Audio(gen16.numpy(), sample_rate=log_sr, caption=str(iid)))
            tgt_clips.append(_wandb.Audio(tgt16.numpy(), sample_rate=log_sr, caption=str(iid)))

        payload: dict = {"val_audio/generated": gen_clips}
        if not self._val_audio_gt_logged:
            payload["val_audio/target"] = tgt_clips
            self._val_audio_gt_logged = True
            _LOGGER.info("Logging ground-truth audio (once per run)")
        _wandb.log(payload, step=step)
        self._val_audio_last_logged_step = step

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        # SparseAdam requires sparse grads; clip_grad_norm_ doesn't support SparseCUDA.
        # Hypersphere clamping in _loss provides an implicit norm constraint instead.
        pass

    def configure_optimizers(self):
        lr           = self.hparams["learning_rate"]
        learnable_params = list(self.style_ttl_emb.parameters())
        if self.style_dp_emb is not None:
            learnable_params += list(self.style_dp_emb.parameters())
        optimizer = torch.optim.SparseAdam(
            learnable_params,
            lr=lr,
            betas=self.hparams["betas"],
        )
        schedule      = self.hparams["lr_schedule"]
        total_steps   = self.trainer.estimated_stepping_batches
        step_size     = self.hparams["lr_step_size"]
        step_gamma    = self.hparams["lr_step_gamma"]
        warmup_steps  = self.hparams.get("warmup_steps", 0)

        # Linear warmup: 1e-6 → lr over warmup_steps steps
        _WARMUP_START = 1e-6
        if warmup_steps > 0 and lr > _WARMUP_START:
            warmup_sched = LinearLR(
                optimizer,
                start_factor=_WARMUP_START / lr,
                end_factor=1.0,
                total_iters=warmup_steps,
            )
        else:
            warmup_sched = None

        main_steps = max(1, total_steps - warmup_steps)
        if schedule == "cosine":
            main_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=main_steps, eta_min=0
            )
        elif schedule == "step":
            main_sched = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=step_size, gamma=step_gamma
            )
        elif schedule == "exponential":
            main_sched = torch.optim.lr_scheduler.ExponentialLR(
                optimizer, gamma=step_gamma
            )
        else:  # "constant"
            main_sched = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lr_lambda=lambda _: 1.0
            )

        if warmup_sched is not None:
            scheduler = SequentialLR(
                optimizer, schedulers=[warmup_sched, main_sched],
                milestones=[warmup_steps],
            )
        else:
            scheduler = main_sched

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    # ------------------------------------------------------------------
    # Checkpoint helpers — exclude large frozen modules
    # ------------------------------------------------------------------

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        frozen_prefixes = ("lat_wrapper.", "speech_decoder.", "wavlm.", "dur_predictor.")
        for key in list(checkpoint["state_dict"].keys()):
            if key.startswith(frozen_prefixes):
                del checkpoint["state_dict"][key]

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        frozen_modules = [
            ("lat_wrapper.", self.lat_wrapper),
            ("speech_decoder.", self.speech_decoder),
            ("wavlm.", self.wavlm),
        ]
        if self.dur_predictor is not None:
            frozen_modules.append(("dur_predictor.", self.dur_predictor))
        for prefix, module in frozen_modules:
            for k, v in module.state_dict().items():
                full_key = prefix + k
                if full_key not in checkpoint["state_dict"]:
                    checkpoint["state_dict"][full_key] = v

    # ------------------------------------------------------------------
    # Export — average per speaker, write golden_dataset_real_data.jsonl
    # ------------------------------------------------------------------

    def save_results(
        self,
        output_dir: Path,
        full_manifest_path: Path,
        data_module: StyleOptimDataModule,
    ) -> None:
        """Average style_ttl per speaker and write the output JSONL."""
        output_dir.mkdir(parents=True, exist_ok=True)
        dataset = data_module.full_dataset
        spk_to_items = dataset.speaker_to_items()

        all_embs = self.style_ttl_emb.weight.detach().cpu()   # (n_items, flat_ttl)

        spk_ttl_paths: dict[int, str] = {}
        for sid, item_idxs in spk_to_items.items():
            avg_ttl = (
                all_embs[item_idxs]
                .mean(0)
                .view(1, self._n_style_ttl, self._stl_dim_ttl)
            )
            ttl_path = str(output_dir / f"spk{sid:03d}_style_ttl.pt")
            torch.save(avg_ttl, ttl_path)
            spk_ttl_paths[sid] = ttl_path
            _LOGGER.info(
                "Speaker %d (%d utts) → saved averaged style_ttl", sid, len(item_idxs)
            )

        out_jsonl = output_dir / "golden_dataset_real_data.jsonl"
        written = 0
        with open(full_manifest_path, "r", encoding="utf-8") as fin, \
             open(out_jsonl, "w", encoding="utf-8") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                e = json.loads(line)
                sid = e.get("speaker_id")
                if sid is None or sid not in spk_ttl_paths:
                    continue
                entry = {
                    "audio_path":     e["audio_path"],
                    "spect_path":     e.get("spect_path", ""),
                    "latent_path":    e["latent_path"],
                    "style_ttl_path": spk_ttl_paths[sid],
                    "lang":           e.get("lang", "unk"),
                    "text":           e.get("text", ""),
                    "speaker_id":     sid,
                    "speaker":        e.get("speaker", ""),
                }
                fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                written += 1

        _LOGGER.info("Wrote %d entries to %s", written, out_jsonl)

    def save_results_per_item(
        self,
        output_dir: Path,
        full_manifest_path: Path,
        data_module: StyleOptimDataModule,
    ) -> None:
        """Save one style_ttl tensor per utterance (no speaker averaging)."""
        output_dir.mkdir(parents=True, exist_ok=True)
        dataset = data_module.full_dataset

        # latent_path → item_id (index into embedding table)
        lat_to_item: dict[str, int] = {
            e["latent_path"]: i for i, e in enumerate(dataset.entries)
        }

        all_ttl_embs = self.style_ttl_emb.weight.detach().cpu()   # (n_items, flat_ttl)
        all_dp_embs  = (self.style_dp_emb.weight.detach().cpu()
                        if self.style_dp_emb is not None else None)

        out_jsonl = output_dir / "golden_dataset_real_data.jsonl"
        written = skipped = 0
        base_dir = getattr(data_module, "base_dir", None)
        with open(full_manifest_path, "r", encoding="utf-8") as fin, \
             open(out_jsonl, "w", encoding="utf-8") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                e = json.loads(line)
                # lat_to_item keys are resolved absolute paths (from _resolve_entry).
                # The raw manifest may use relative paths, so resolve before lookup.
                e_res    = _resolve_entry(e, base_dir)
                lat_key  = e_res.get("latent_path", "")   # resolved — for dict lookup
                lat_path = e.get("latent_path", "")       # raw     — for JSONL output
                item_id  = lat_to_item.get(lat_key)
                if item_id is None:
                    skipped += 1
                    continue
                stem = Path(lat_key).stem   # e.g. "<hash>.spec.lat" — unique per utt

                ttl_path = str(output_dir / f"{stem}_style_ttl.pt")
                emb_ttl = all_ttl_embs[item_id].view(1, self._n_style_ttl, self._stl_dim_ttl)
                torch.save(emb_ttl, ttl_path)

                entry = {
                    "audio_path":     e["audio_path"],
                    "spect_path":     e.get("spect_path", ""),
                    "latent_path":    lat_path,
                    "style_ttl_path": ttl_path,
                    "lang":           e.get("lang", "unk"),
                    "text":           e.get("text", ""),
                    "speaker_id":     e.get("speaker_id"),
                    "speaker":        e.get("speaker", ""),
                }

                if all_dp_embs is not None:
                    dp_path = str(output_dir / f"{stem}_style_dp.pt")
                    emb_dp = all_dp_embs[item_id].view(1, self._n_style_dp, self._stl_dim_dp)
                    torch.save(emb_dp, dp_path)
                    entry["style_dp_path"] = dp_path

                fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                written += 1

        if skipped:
            _LOGGER.warning("%d manifest entries had no matching item in dataset", skipped)
        _LOGGER.info("Wrote %d per-item entries to %s", written, out_jsonl)


# ---------------------------------------------------------------------------
# Terminal logging callback
# ---------------------------------------------------------------------------

class GoldenTerminalMetricsCallback(lightning.Callback):
    _KEYS = (
        "loss_lat", "loss_wavlm", "loss_rhythm", "loss_dp", "loss_elastic", "loss_total",
        "val_loss_lat", "val_loss_wavlm", "val_loss_rhythm", "val_loss_dp", "val_loss_elastic", "val_loss_total",
    )

    def __init__(self, log_every_n_steps: int = 50) -> None:
        self.log_every_n_steps = log_every_n_steps
        self._t_last: float = 0.0
        self._batches_since_log: int = 0
        self._total_batches: int = 0

    def on_train_batch_start(self, trainer, _pl_module, _batch, _batch_idx) -> None:
        if self._t_last == 0.0:
            self._t_last = time.perf_counter()

    def on_train_batch_end(self, trainer, _pl_module, _outputs, _batch, _batch_idx) -> None:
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

    def on_validation_epoch_end(self, trainer, _pl_module) -> None:
        m = trainer.callback_metrics
        parts = [f"[val] epoch={trainer.current_epoch}"]
        for key in self._KEYS:
            if key in m:
                parts.append(f"{key}={m[key]:.4f}")
        if len(parts) > 1:
            _LOGGER.info("  |  ".join(parts))


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gradient-based inverse optimisation of per-speaker style_ttl embeddings",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ─── data ────────────────────────────────────────────────────────────
    d = parser.add_argument_group("data")
    d.add_argument("--latent-dataset", dest="latent_dataset", type=Path, required=True,
                   metavar="PATH")
    d.add_argument("--golden-dataset", dest="golden_dataset", type=Path, required=True,
                   metavar="PATH", help="golden_dataset.jsonl for preset initialisation")
    d.add_argument("--pt-dir", dest="pt_dir", type=Path, required=True, metavar="PATH",
                   help="Directory with frozen pt modules")
    d.add_argument("--base-dir", dest="base_dir", type=Path, default=None, metavar="PATH",
                   help="Root directory used to resolve relative paths in the latent manifest "
                        "(e.g. /home/flavio/working when paths are relative to that root)")
    d.add_argument("--val-split",   type=float, default=0.0,
                   help="Fraction of items held out for validation. "
                        "Default 0: all items train; val monitors a fixed training subset.")
    d.add_argument("--monitor-n-items", type=int, default=50, metavar="N",
                   help="When --val-split=0, number of training items used as a convergence monitor")
    d.add_argument("--batch-size",  type=int,   default=4,
                   help="Keep small — full ODE+vocoder+WavLM graph per step")
    d.add_argument("--num-workers", type=int,   default=4)
    d.add_argument("--debug-item-ids", nargs="+", type=int, default=None, metavar="IDX",
                   help="Restrict training to these item indexes (positions in the filtered dataset). "
                        "Creates a tiny embedding table — useful for validating script changes fast. "
                        "Example: --debug-item-ids 0 1 2 3")

    # ─── style mode ──────────────────────────────────────────────────────
    parser.add_argument(
        "--style-mode", choices=("ttl", "dp", "both"), default="ttl",
        help="Which style embeddings to train: TTL only, DP only, or both simultaneously",
    )

    # ─── style architecture ───────────────────────────────────────────────
    arch = parser.add_argument_group("style_ttl architecture")
    arch.add_argument("--n-style-ttl", type=int, default=50)
    arch.add_argument("--stl-dim-ttl", type=int, default=256)

    arch_dp = parser.add_argument_group("style_dp architecture")
    arch_dp.add_argument("--n-style-dp", type=int, default=8)
    arch_dp.add_argument("--stl-dim-dp", type=int, default=16)

    # ─── synthesis ───────────────────────────────────────────────────────
    syn = parser.add_argument_group("synthesis")
    syn.add_argument("--n-ode-steps", type=int, default=10,
                     help="Euler steps in differentiable ODE solve (fewer = faster)")
    syn.add_argument("--max-lat-len", type=int, default=900,
                     help="Max latent frames fed to VFE (RoPE limit is 1000)")

    # ─── loss ────────────────────────────────────────────────────────────
    loss = parser.add_argument_group("loss")
    loss.add_argument("--lambda-lat",   type=float, default=1.0,
                      help="Weight for masked L1 latent-space guiding loss")
    loss.add_argument("--lambda-wavlm", type=float, default=1.0,
                      help="Weight for WavLM speaker-identity cosine loss")
    loss.add_argument("--lambda-dp",    type=float, default=1.0,
                      help="Weight for duration predictor L1 loss (style_dp mode)")
    loss.add_argument("--lambda-elastic", type=float, default=0.0,
                      help="Weight for L2 elastic-band penalty anchoring embeddings to their "
                           "golden warm-start initialisation (prevents catastrophic drift)")
    loss.add_argument("--lambda-rhythm", type=float, default=0.0,
                      help="Weight for WavLM Layer-12 frame-by-frame cosine loss (temporal rhythm lock). "
                           "Enforces phoneme timing alignment between generated and target audio. "
                           "Suggested starting value: 0.5")
    loss.add_argument("--no-hypersphere", dest="clamp_hypersphere", action="store_false", default=True,
                      help="Disable the L2 hypersphere radius clamp so embedding norms can vary freely. "
                           "Default: on (norms are projected onto the golden initialisation radius).")
    loss.add_argument("--loss-lat-mode", choices=("velocity", "ode", "regression"), default="velocity",
                      help="'velocity': flow-matching L1 (one VFE pass); "
                           "'ode': L1 on ODE output; "
                           "'regression': MSE to oracle TTL style encoder output (sanity check)")

    # ─── WavLM ───────────────────────────────────────────────────────────
    wv = parser.add_argument_group("WavLM")
    wv.add_argument("--wavlm-model", default="microsoft/wavlm-base-plus")
    wv.add_argument("--wavlm-layer", type=int, default=3,
                    help="hidden_states index for speaker identity (timbre)")
    wv.add_argument("--wavlm-rhythm-layer", type=int, default=12,
                    help="hidden_states index for frame-level rhythm lock (default: 12, top lexical layer)")
    wv.add_argument("--wavlm-texture-layer", type=int, default=6,
                    help="WavLM hidden-state index for vocal texture/fry (std term). "
                         "Layer 6 captures prosody and texture. Default 6.")
    wv.add_argument("--timbre-window-size", type=int, default=16,
                    help="Sliding-window size in WavLM frames for the timbre loss. "
                         "At ~50 Hz: 16 frames ≈ 320 ms — long enough to capture a full fry cycle. "
                         "Default 16.")
    wv.add_argument("--timbre-step-size", type=int, default=4,
                    help="Sliding-window stride in WavLM frames. "
                         "At ~50 Hz: 4 frames ≈ 80 ms overlap. Default 4.")
    wv.add_argument("--timbre-energy-threshold", type=float, default=0.025,
                    help="VAD threshold: WavLM L3 frames below this fraction of per-utterance "
                         "max L2 energy are treated as silence and excluded. Default 0.025.")
    wv.add_argument("--texture-magnitude-weight", type=float, default=0.5,
                    help="Weight of the L1 magnitude penalty on L6 std norms (texture depth). "
                         "loss_texture = loss_texture_angle + w * loss_texture_magnitude. Default 0.5.")
    wv.add_argument("--texture-weight", type=float, default=1.2,
                    help="Weight of the texture loss term relative to identity. Default 1.2.")
    wv.add_argument("--autocorr-pitch-scale", type=float, default=2.0,
                    help="Multiplier on the autocorrelation periodicity loss. The loss is "
                         "bounded in [0, 2] (normalised autocorrelation), so 2.0 keeps it "
                         "on the same numerical scale as the WavLM angular-distance terms "
                         "(~0.3). Default 2.0.")
    wv.add_argument("--spectral-anchor-bins", type=int, default=10,
                    help="Bottom mel bins for the raw L1 F0 anchor (~0–200 Hz). Default 10.")
    wv.add_argument("--spectral-anchor-scale", type=float, default=0.0,
                    help="Multiplier on the raw mel L1 anchor loss. Set > 0 to enable "
                         "(e.g. 10.0). Default 0.0 (disabled; autocorr loss is used instead).")
    wv.add_argument("--spectral-transition-bins", type=int, default=40,
                    help="Bottom mel bins for the CDF transition loss (~0–1000 Hz). Default 40.")
    wv.add_argument("--spectral-transition-scale", type=float, default=0.0,
                    help="Multiplier on the CDF Wasserstein transition loss. Set > 0 to enable "
                         "(e.g. 2.0). Default 0.0 (disabled; autocorr loss is used instead).")
    wv.add_argument("--rhythm-pool-size", type=int, default=5,
                    help="Temporal smoothing window (avg_pool1d kernel) applied to Layer-12 features "
                         "before the rhythm cosine loss. Each WavLM frame is ~20ms, so the default "
                         "window of 5 frames = ~100ms tolerance for phoneme timing. Set to 1 to disable.")
    wv.add_argument("--audio-sr",    type=int, default=44100)
    wv.add_argument("--n-probe",     type=int, default=5,
                    help="Utterances per speaker sampled for golden preset selection")
    wv.add_argument("--golden-feats-cache-dir", dest="golden_feats_cache_dir",
                    type=Path, default=Path("/home/flavio/working/tts_datasets/golden_real_data"),
                    metavar="DIR",
                    help="Directory where pre-computed golden WavLM features are cached/reused")

    # ─── optimiser ───────────────────────────────────────────────────────
    opt = parser.add_argument_group("optimiser")
    opt.add_argument("--learning-rate", type=float, default=1e-3)
    opt.add_argument("--lr-schedule", choices=("cosine", "step", "exponential", "constant"),
                     default="cosine",
                     help="LR schedule: cosine annealing to 0; step=halve every "
                          "--lr-step-size steps; exponential=multiply by --lr-step-gamma "
                          "every step; constant=no decay")
    opt.add_argument("--lr-step-size", type=int, default=300_000, metavar="STEPS",
                     help="Steps between LR multiplications (step and exponential schedules)")
    opt.add_argument("--lr-step-gamma", type=float, default=0.5,
                     help="Multiplicative factor applied at each step (step and exponential schedules)")
    opt.add_argument("--warmup-steps", type=int, default=500, metavar="N",
                     help="Linear LR warmup from 1e-6 to --learning-rate over this many steps")
    opt.add_argument("--reset-optimizer", action="store_true", default=False,
                     help="When resuming, discard saved optimizer and LR scheduler state "
                          "and restart the LR schedule from --learning-rate")

    # ─── trainer ─────────────────────────────────────────────────────────
    tr = parser.add_argument_group("trainer")
    tr.add_argument("--max-epochs",               type=int,   default=10)
    tr.add_argument("--gpus",                     type=int,   default=1)
    tr.add_argument("--precision",
                    choices=("32", "16-mixed", "bf16-mixed"), default="bf16-mixed")
    tr.add_argument("--accumulate-grad-batches",  type=int,   default=1)
    tr.add_argument("--grad-clip",                type=float, default=1.0)
    tr.add_argument("--val-check-interval",       type=int,   default=200, metavar="STEPS")
    tr.add_argument("--checkpoint-every-n-steps", type=int,   default=500, metavar="N")

    # ─── output / logging ────────────────────────────────────────────────
    out = parser.add_argument_group("output")
    out.add_argument("--output-dir",         type=Path, required=True)
    out.add_argument("--resume-from",        type=Path, default=None)
    out.add_argument("--wandb-project",      default=None)
    out.add_argument("--wandb-run-name",     default=None)
    out.add_argument("--terminal-log-every", type=int, default=50, metavar="N")
    out.add_argument("--val-audio-log-every", type=int, default=500, metavar="N",
                     help="Log generated val audio to W&B every N global training steps. "
                          "Ground-truth audio is uploaded once at the first log. Default 500.")
    out.add_argument("--debug", action="store_true")
    out.add_argument("--seed", type=int, default=42,
                     help="Global random seed for Python, PyTorch, CUDA, and DataLoader shuffle. "
                          "Combined with CUDA deterministic mode this makes runs fully reproducible "
                          "at the cost of ~10–30%% throughput. Default 42.")

    return parser


# ---------------------------------------------------------------------------
# Trainer / checkpoint helpers
# ---------------------------------------------------------------------------

def _build_trainer(args: argparse.Namespace, callbacks: list) -> lightning.Trainer:
    logger = (
        WandbLogger(
            project=args.wandb_project,
            name=args.wandb_run_name,
            save_dir=str(args.output_dir),
        )
        if args.wandb_project
        else True
    )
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


def _build_checkpoints(args: argparse.Namespace):
    monitor = "val_loss_total"
    best_ckpt = ModelCheckpoint(
        dirpath=args.output_dir / "checkpoints",
        filename=f"best-{{epoch:04d}}-{{{monitor}:.4f}}",
        monitor=monitor,
        mode="min",
        save_top_k=3,
        save_last=True,   # last.ckpt is always kept for resuming
    )
    # Periodic safety checkpoint — keeps only the single latest copy so
    # disk usage stays bounded regardless of how long training runs.
    periodic_ckpt = ModelCheckpoint(
        dirpath=args.output_dir / "checkpoints",
        filename="periodic-{step:07d}",
        every_n_train_steps=args.checkpoint_every_n_steps,
        save_top_k=1,
    )
    return best_ckpt, periodic_ckpt


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # PyTorch 2.6 changed torch.load default to weights_only=True, which rejects
    # pathlib.PosixPath objects serialised into checkpoints via save_hyperparameters().
    torch.serialization.add_safe_globals([pathlib.PosixPath])

    parser = build_arg_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(name)s: %(message)s",
        handlers=[RichHandler(rich_tracebacks=True, show_time=False)],
    )

    # Deterministic mode: seed Python, NumPy, PyTorch CPU+CUDA, and Lightning workers.
    # cudnn.deterministic disables non-deterministic cuDNN algorithms (attention, conv).
    # cudnn.benchmark must be off or it selects algorithms based on input shapes at runtime.
    lightning.seed_everything(args.seed, workers=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    _LOGGER.info("Global seed: %d  |  CUDA deterministic: on", args.seed)

    torch.set_float32_matmul_precision("high")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    golden_entries: list[dict] = []
    with open(args.golden_dataset, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                golden_entries.append(json.loads(line))
    _LOGGER.info("Loaded %d golden preset entries", len(golden_entries))

    if args.debug_item_ids:
        _LOGGER.info(
            "DEBUG MODE: restricting to %d items: %s",
            len(args.debug_item_ids), args.debug_item_ids,
        )

    data_module = StyleOptimDataModule(
        manifest_path=args.latent_dataset,
        val_split=args.val_split,
        monitor_n_items=args.monitor_n_items,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        base_dir=args.base_dir,
        subset_item_ids=args.debug_item_ids,
        seed=args.seed,
    )
    data_module.setup("fit")

    model = GoldenStyleEmbeddingModel(
        pt_dir=str(args.pt_dir),
        dataset=data_module.full_dataset,
        golden_entries=golden_entries,
        n_style_ttl=args.n_style_ttl,
        stl_dim_ttl=args.stl_dim_ttl,
        n_ode_steps=args.n_ode_steps,
        lambda_lat=args.lambda_lat,
        lambda_wavlm=args.lambda_wavlm,
        loss_lat_mode=args.loss_lat_mode,
        wavlm_model=args.wavlm_model,
        wavlm_layer=args.wavlm_layer,
        audio_sr=args.audio_sr,
        learning_rate=args.learning_rate,
        lr_schedule=args.lr_schedule,
        lr_step_size=args.lr_step_size,
        lr_step_gamma=args.lr_step_gamma,
        n_probe=args.n_probe,
        golden_feats_cache_dir=args.golden_feats_cache_dir,
        max_lat_len=args.max_lat_len,
        warmup_steps=args.warmup_steps,
        style_mode=args.style_mode,
        n_style_dp=args.n_style_dp,
        stl_dim_dp=args.stl_dim_dp,
        lambda_dp=args.lambda_dp,
        lambda_elastic=args.lambda_elastic,
        lambda_rhythm=args.lambda_rhythm,
        wavlm_rhythm_layer=args.wavlm_rhythm_layer,
        rhythm_pool_size=args.rhythm_pool_size,
        wavlm_texture_layer=args.wavlm_texture_layer,
        timbre_window_size=args.timbre_window_size,
        timbre_step_size=args.timbre_step_size,
        timbre_energy_threshold=args.timbre_energy_threshold,
        texture_magnitude_weight=args.texture_magnitude_weight,
        texture_weight=args.texture_weight,
        autocorr_pitch_scale=args.autocorr_pitch_scale,
        spectral_anchor_bins=args.spectral_anchor_bins,
        spectral_anchor_scale=args.spectral_anchor_scale,
        spectral_transition_bins=args.spectral_transition_bins,
        spectral_transition_scale=args.spectral_transition_scale,
        clamp_hypersphere=args.clamp_hypersphere,
        val_audio_log_every=args.val_audio_log_every,
    )

    # Clamp val_check_interval to actual training set size
    n_train_batches = len(data_module.train_dataloader())
    if args.val_check_interval > n_train_batches:
        _LOGGER.warning(
            "val_check_interval=%d exceeds training batches (%d) — clamping",
            args.val_check_interval, n_train_batches,
        )
        args.val_check_interval = n_train_batches

    best_ckpt, periodic_ckpt = _build_checkpoints(args)
    callbacks = [
        best_ckpt,
        periodic_ckpt,
        LearningRateMonitor(logging_interval="step"),
        GoldenTerminalMetricsCallback(log_every_n_steps=args.terminal_log_every),
    ]

    trainer = _build_trainer(args, callbacks)

    _LOGGER.info(
        "Starting embedding optimisation — %d items, %d speakers — output: %s",
        len(data_module.full_dataset),
        len(data_module.full_dataset.speaker_to_items()),
        args.output_dir,
    )
    if args.resume_from and args.reset_optimizer:
        # Load only the embedding weights; discard optimizer and LR scheduler state so
        # training restarts with a fresh schedule.  We do this by copying the weight
        # directly into the already-constructed model and then passing no ckpt_path to
        # trainer.fit — Lightning's checkpoint connector never sees the file and won't
        # try to restore optimizer_states.
        ckpt = torch.load(str(args.resume_from), map_location="cpu", weights_only=False)
        emb_weight = ckpt["state_dict"].get("style_ttl_emb.weight")
        if emb_weight is None:
            raise KeyError(f"style_ttl_emb.weight not found in checkpoint {args.resume_from}")
        model.style_ttl_emb.weight.data.copy_(emb_weight)
        _LOGGER.info(
            "Loaded embedding weights from %s; optimizer and LR schedule reset to lr=%.2e",
            args.resume_from, args.learning_rate,
        )
        ckpt_path = None
    else:
        ckpt_path = str(args.resume_from) if args.resume_from else None

    trainer.fit(model, datamodule=data_module, ckpt_path=ckpt_path)

    if best_ckpt.best_model_path:
        _LOGGER.info("Loading best checkpoint: %s", best_ckpt.best_model_path)
        model = GoldenStyleEmbeddingModel.load_from_checkpoint(
            best_ckpt.best_model_path,
            dataset=data_module.full_dataset,
            golden_entries=golden_entries,
        )

    model.save_results_per_item(
        output_dir=args.output_dir / "golden_real_data",
        full_manifest_path=args.latent_dataset,
        data_module=data_module,
    )


if __name__ == "__main__":
    main()
