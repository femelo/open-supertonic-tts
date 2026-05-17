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
import time
from dataclasses import dataclass
from pathlib import Path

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
from rich.logging import RichHandler
from transformers import AutoModel

from supertonic_tts.models.modules.helpers import length_to_mask
from supertonic_tts.models.modules.text_vectorizer import TextVectorizer
from supertonic_tts.models.modules.text_to_latent_encoding.latent_encoder import (
    TextToLatentWrapper,
)
from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechDecoder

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
    ) -> None:
        self.entries: list[dict] = []
        base = Path(base_dir) if base_dir else None
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                e = json.loads(line)
                if not e.get("text") or e.get("speaker_id") is None:
                    continue
                self.entries.append(_resolve_entry(e, base))
        _LOGGER.info(
            "StyleOptimDataset: %d items (text + speaker_id)", len(self.entries)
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
            "lat_gt":         lat,    # (144, T_lat) — GT compressed latent
            "audio":          audio,  # (1, T_audio)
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
    ) -> None:
        super().__init__()
        self.manifest_path = Path(manifest_path)
        self.val_split = val_split
        self.monitor_n_items = monitor_n_items
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.base_dir = base_dir
        self._full_ds: StyleOptimDataset | None = None
        self._train_ds = None
        self._val_ds = None

    def setup(self, stage: str | None = None) -> None:
        if self._full_ds is None:
            self._full_ds = StyleOptimDataset(self.manifest_path, base_dir=self.base_dir)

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
        return DataLoader(
            self._train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=StyleOptimCollate(),
            num_workers=self.num_workers,
            drop_last=True,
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


def _wavlm_speaker_loss(feat_gen: Tensor, feat_tgt: Tensor) -> Tensor:
    H = feat_gen.size(-1) // 2
    return F.mse_loss(feat_gen[:, :H], feat_tgt[:, :H]) + F.mse_loss(feat_gen[:, H:], feat_tgt[:, H:])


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
            feats.append(
                torch.cat([h_j.mean(0), h_j.std(0)], dim=-1).cpu()
            )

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
            feats.append(torch.cat([h_j.mean(0), h_j.std(0)], dim=-1).cpu())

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
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["dataset", "golden_entries"])

        n_items  = len(dataset)
        flat_ttl = n_style_ttl * stl_dim_ttl

        # ── Learnable per-utterance style_ttl ─────────────────────────────
        self.style_ttl_emb = nn.Embedding(n_items, flat_ttl)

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

        ttl_init = torch.zeros(n_items, flat_ttl)
        for sid, item_idxs in tqdm(
            spk_to_items.items(),
            desc="Selecting golden preset per speaker",
            total=len(spk_to_items),
        ):
            closest = _select_closest_golden(
                self.wavlm,
                self.resample,
                golden_entries,
                golden_feats,
                speaker_audio[sid],
                wavlm_layer,
                n_probe=n_probe,
                device=init_device,
            )
            stl_ttl = torch.load(closest["style_ttl_path"], weights_only=True).float()
            for i in item_idxs:
                ttl_init[i] = stl_ttl.view(flat_ttl)
            _LOGGER.info(
                "  speaker %d (%d utts) → closest golden: %s",
                sid, len(item_idxs), closest.get("text", "?")[:60],
            )

        self.style_ttl_emb.weight.data.copy_(ttl_init)
        self._n_style_ttl = n_style_ttl
        self._stl_dim_ttl = stl_dim_ttl

        # ── Channel-wise latent normalization stats ────────────────────────────
        _LOGGER.info("Computing latent channel-wise normalization stats…")
        ch_mean, ch_std = _compute_latent_stats(
            dataset.entries, cache_dir=golden_feats_cache_dir
        )
        self.register_buffer("lat_ch_mean", ch_mean)   # (C,)
        self.register_buffer("lat_ch_std",  ch_std)    # (C,)

        # ── Pre-compute per-utterance WavLM targets (CPU, looked up in _loss) ──
        _LOGGER.info("Pre-computing per-utterance WavLM target features…")
        self._wavlm_feats_tgt = _precompute_dataset_features(
            self.wavlm, self.resample, dataset.entries, wavlm_layer,
            device=init_device,
            cache_dir=golden_feats_cache_dir,
            audio_sr=audio_sr,
        ).cpu()  # keep on CPU; indexed + moved to device in _loss

        # Offload WavLM and resample to CPU now that init is done.
        # on_fit_start will keep them there when lambda_wavlm=0.
        self.wavlm.cpu()
        self.resample.cpu()

    # ------------------------------------------------------------------
    # Hooks — keep frozen modules in eval mode
    # ------------------------------------------------------------------

    def on_fit_start(self) -> None:
        # Lightning's model.to(device) moves everything to GPU.  Offload modules that
        # are unused during training to CPU to free GPU memory for larger batches.
        if self.hparams["lambda_wavlm"] == 0:
            # speech_decoder and WavLM are only used in the WavLM loss branch.
            self.speech_decoder.cpu()
            self.wavlm.cpu()
            self.resample.cpu()

    def on_train_batch_start(self, batch, batch_idx) -> None:
        self.lat_wrapper.eval()
        self.speech_decoder.eval()
        self.wavlm.eval()

    def on_after_backward(self) -> None:
        g = self.style_ttl_emb.weight.grad
        if g is None:
            _LOGGER.warning(
                "on_after_backward: style_ttl_emb.weight.grad is None — "
                "gradient is not reaching the embedding table!"
            )
            return
        gnorm = g.norm().item()
        if gnorm != gnorm:  # isnan without import
            _LOGGER.warning(
                "on_after_backward: gradient norm is NaN — "
                "likely a NaN in the forward/backward pass"
            )
        self.log("grad_norm_style_emb", gnorm, on_step=True, prog_bar=True)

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
    # Loss
    # ------------------------------------------------------------------

    def _loss(
        self, batch: StyleOptimBatch
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Returns (loss_lat, loss_wavlm, loss_total)."""
        B        = batch.txt_ids.size(0)
        item_ids = batch.item_ids.to(self.device)
        txt_ids  = batch.txt_ids.to(self.device)
        txt_msk  = batch.txt_msk.to(self.device)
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
        if txt_ids.size(1) > max_txt_len:
            txt_ids = txt_ids[:, :max_txt_len]
            txt_msk = txt_msk[:, :, :max_txt_len]

        # Learnable style embedding
        stl_flat = self.style_ttl_emb(item_ids)
        stl_emb  = stl_flat.view(B, self._n_style_ttl, self._stl_dim_ttl)

        ll   = self.hparams["lambda_lat"]
        lw   = self.hparams["lambda_wavlm"]
        mode = self.hparams.get("loss_lat_mode", "velocity")

        # Fixed z per utterance (seeded by item_id) for consistent ODE trajectories.
        # Generated upfront so both the latent-loss and WavLM paths share the same z.
        needs_ode = (ll > 0 and mode == "ode") or lw > 0
        if needs_ode:
            max_T = self.hparams.get("max_lat_len", 900)
            T_lat = lat_msk.size(-1)
            z_fixed = torch.stack([
                torch.randn(
                    self.lat_wrapper.latent_dim, max_T,
                    generator=torch.Generator().manual_seed(int(iid.item())),
                )[:, :T_lat]
                for iid in item_ids.cpu()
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
                    oracle_stl = self.lat_wrapper.style_encoder(lat_gt.float())  # (B, n_style, stl_dim)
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

        # ── WavLM speaker-identity loss ────────────────────────────────────
        if lw > 0:
            if lat_gen is None:
                lat_gen = self._differentiable_predict(
                    txt_ids, stl_emb, txt_msk, lat_msk,
                    n_steps=self.hparams["n_ode_steps"], z=z_fixed,
                )
            audio_gen = self.speech_decoder(lat_gen).unsqueeze(1)   # (B, 1, T_gen)
            wavlm_layer = self.hparams["wavlm_layer"]
            _max_wav = self.hparams["audio_sr"] * 5
            feat_gen = _wavlm_speaker_features(
                self.wavlm, self.resample, audio_gen[:, :, :_max_wav], wavlm_layer
            )
            feat_tgt = self._wavlm_feats_tgt[item_ids.cpu()].to(
                device=feat_gen.device, dtype=feat_gen.dtype
            )
            loss_wavlm = _wavlm_speaker_loss(feat_gen, feat_tgt)
        else:
            loss_wavlm = zero

        loss_total = zero.clone()
        if ll > 0:
            loss_total = loss_total + ll * loss_lat
        if lw > 0:
            loss_total = loss_total + lw * loss_wavlm
        return loss_lat, loss_wavlm, loss_total

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def training_step(self, batch: StyleOptimBatch, _batch_idx: int) -> Tensor:
        loss_lat, loss_wavlm, loss_total = self._loss(batch)
        B = batch.txt_ids.size(0)
        self.log_dict(
            {"loss_lat": loss_lat, "loss_wavlm": loss_wavlm, "loss_total": loss_total},
            batch_size=B, on_step=True, on_epoch=False,
        )
        self.log(
            "emb_weight_norm",
            self.style_ttl_emb.weight.data.norm().item(),
            on_step=True, prog_bar=False,
        )
        return loss_total

    def validation_step(self, batch: StyleOptimBatch, _batch_idx: int) -> None:
        with torch.no_grad():
            loss_lat, loss_wavlm, loss_total = self._loss(batch)
        B = batch.txt_ids.size(0)
        self.log_dict(
            {
                "val_loss_lat":   loss_lat,
                "val_loss_wavlm": loss_wavlm,
                "val_loss_total": loss_total,
            },
            batch_size=B, prog_bar=True, sync_dist=True,
        )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.style_ttl_emb.parameters(),
            lr=self.hparams["learning_rate"],
            betas=self.hparams["betas"],
        )
        schedule      = self.hparams["lr_schedule"]
        total_steps   = self.trainer.estimated_stepping_batches
        step_size     = self.hparams["lr_step_size"]
        step_gamma    = self.hparams["lr_step_gamma"]

        if schedule == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=total_steps, eta_min=0
            )
        elif schedule == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=step_size, gamma=step_gamma
            )
        elif schedule == "exponential":
            scheduler = torch.optim.lr_scheduler.ExponentialLR(
                optimizer, gamma=step_gamma
            )
        else:  # "constant"
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lr_lambda=lambda _: 1.0
            )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    # ------------------------------------------------------------------
    # Checkpoint helpers — exclude large frozen modules
    # ------------------------------------------------------------------

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        for key in list(checkpoint["state_dict"].keys()):
            if key.startswith(("lat_wrapper.", "speech_decoder.", "wavlm.")):
                del checkpoint["state_dict"][key]

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        for prefix, module in [
            ("lat_wrapper.", self.lat_wrapper),
            ("speech_decoder.", self.speech_decoder),
            ("wavlm.", self.wavlm),
        ]:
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


# ---------------------------------------------------------------------------
# Terminal logging callback
# ---------------------------------------------------------------------------

class GoldenTerminalMetricsCallback(lightning.Callback):
    _KEYS = (
        "loss_lat", "loss_wavlm", "loss_total",
        "val_loss_lat", "val_loss_wavlm", "val_loss_total",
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

    # ─── style architecture ───────────────────────────────────────────────
    arch = parser.add_argument_group("style_ttl architecture")
    arch.add_argument("--n-style-ttl", type=int, default=50)
    arch.add_argument("--stl-dim-ttl", type=int, default=256)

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
    loss.add_argument("--loss-lat-mode", choices=("velocity", "ode", "regression"), default="velocity",
                      help="'velocity': flow-matching L1 (one VFE pass); "
                           "'ode': L1 on ODE output; "
                           "'regression': MSE to oracle TTL style encoder output (sanity check)")

    # ─── WavLM ───────────────────────────────────────────────────────────
    wv = parser.add_argument_group("WavLM")
    wv.add_argument("--wavlm-model", default="microsoft/wavlm-base-plus")
    wv.add_argument("--wavlm-layer", type=int, default=3,
                    help="hidden_states index for speaker identity")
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
    out.add_argument("--debug", action="store_true")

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
    torch.set_float32_matmul_precision("high")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    golden_entries: list[dict] = []
    with open(args.golden_dataset, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                golden_entries.append(json.loads(line))
    _LOGGER.info("Loaded %d golden preset entries", len(golden_entries))

    data_module = StyleOptimDataModule(
        manifest_path=args.latent_dataset,
        val_split=args.val_split,
        monitor_n_items=args.monitor_n_items,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        base_dir=args.base_dir,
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

    model.save_results(
        output_dir=args.output_dir / "golden_real_data",
        full_manifest_path=args.latent_dataset,
        data_module=data_module,
    )


if __name__ == "__main__":
    main()
