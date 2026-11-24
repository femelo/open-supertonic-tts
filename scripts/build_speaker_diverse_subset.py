#!/usr/bin/env python3
"""
Core-set selection: language-stratified K-Means on speaker x-vectors.

Pipeline:
  1. Extract 512-dim x-vectors from every utterance using a WavLM-based speaker
     verification model (microsoft/wavlm-base-plus-sv via transformers).
  2. Per language, run FAISS K-Means with K slots allocated by count^exponent
     (exponent=0.5 = sqrt, recommended for cross-lingual diversity).
  3. Select the utterance whose embedding is closest to each cluster centroid.
  4. Write the selected subset to an output JSONL file.

Usage:
  micromamba run -n py-3.12 python scripts/build_speaker_diverse_subset.py \\
      --manifest  /home/flavio/working/tts_datasets/dataset.jsonl \\
      --output    /home/flavio/working/tts_datasets/speaker_diverse_dataset.jsonl \\
      --target    50000 \\
      --emb-cache /home/flavio/working/tts_datasets/xvector_cache.npy

Resume after interruption by passing --emb-cache; extraction is skipped when the
.npy file already exists.

Hardware notes (Intel Ultra 285K + RTX 5090):
  - Embedding extraction uses a producer/consumer pipeline so I/O + CPU
    preprocessing of batch N overlaps with GPU inference on batch N-1.
  - --io-workers controls the thread pool size for parallel .pt loading and
    resampling inside the producer (default: 2/3 of CPU count).
  - --half runs the model in fp16 (default on CUDA) for faster Blackwell inference.
  - FAISS K-Means uses all CPU cores via OMP_NUM_THREADS.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import faiss
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
import torch
import torch.nn.functional as F
import torchaudio
from tqdm import tqdm
from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

_LOGGER = logging.getLogger(__name__)

_SRC_SR   = 44_100
_MODEL_SR = 16_000
_MAX_SECS = 5.0       # truncate to 5 s — plenty for speaker identity


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------

def load_manifest(path: Path) -> list[dict]:
    entries = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


# ---------------------------------------------------------------------------
# X-vector extraction
# ---------------------------------------------------------------------------

def _vad_speaker_features(
    h3: torch.Tensor,
    energy_threshold: float = 0.05,
) -> torch.Tensor:
    """VAD-masked mean+std from WavLM Layer-3 hidden states (B, T, H) → (B, H*2).

    Frames whose L2 norm is below `energy_threshold × per-utterance max` are
    treated as silence and excluded before pooling.  Mean and std are L2-normalised
    independently so neither dominates K-Means distances.
    """
    B, T, H = h3.shape
    energy = torch.norm(h3, dim=-1)   # (B, T)
    out: list[torch.Tensor] = []
    for b in range(B):
        max_e = energy[b].max()
        vad   = energy[b] > (max_e * energy_threshold)
        act   = h3[b][vad]                                  # (T_active, H)
        if act.size(0) < 2:
            out.append(torch.zeros(H * 2, device=h3.device))
            continue
        mean = F.normalize(act.mean(0), p=2, dim=0)         # (H,)
        std  = F.normalize(act.std(0),  p=2, dim=0)         # (H,)
        out.append(torch.cat([mean, std]))                   # (H*2,)
    return torch.stack(out)   # (B, H*2)


def _load_audio(audio_path: Path, max_samples: int) -> np.ndarray | None:
    """Load .pt tensor → resample to 16 kHz → truncate. Returns 1-D float32."""
    try:
        audio = torch.load(audio_path, weights_only=True)  # (1, T) or (T,)
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        audio_16k = torchaudio.functional.resample(audio, _SRC_SR, _MODEL_SR).squeeze(0)
        if audio_16k.shape[0] < 160:   # < 10 ms — skip
            return None
        if audio_16k.shape[0] > max_samples:
            audio_16k = audio_16k[:max_samples]
        return audio_16k.numpy()
    except Exception:
        return None


def _producer(
    entries: list[dict],
    base_dir: Path,
    feature_extractor,
    max_samples: int,
    batch_size: int,
    io_workers: int,
    out_q: queue.Queue,
) -> None:
    """Run in a background thread: load + resample + feature-extract, then enqueue."""
    n = len(entries)
    with ThreadPoolExecutor(max_workers=io_workers) as pool:
        for bs in range(0, n, batch_size):
            be = min(bs + batch_size, n)
            batch = entries[bs:be]
            paths = [base_dir / e["audio_path"] for e in batch]

            # Parallel load + resample
            futs = {pool.submit(_load_audio, p, max_samples): j
                    for j, p in enumerate(paths)}
            wavs: list[np.ndarray | None] = [None] * len(batch)
            for fut in as_completed(futs):
                wavs[futs[fut]] = fut.result()

            valid_idx = [j for j, w in enumerate(wavs) if w is not None]
            if valid_idx:
                good_wavs = [wavs[j] for j in valid_idx]
                feats = feature_extractor(
                    good_wavs,
                    sampling_rate=_MODEL_SR,
                    return_tensors="pt",
                    padding=True,
                )
            else:
                feats = None

            out_q.put((bs, be, feats, valid_idx))

    out_q.put(None)   # sentinel


def extract_embeddings(
    entries: list[dict],
    base_dir: Path,
    model_id: str,
    device: torch.device,
    batch_size: int,
    io_workers: int,
    use_half: bool,
    cache_path: Path | None,
    energy_threshold: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (embeddings float32 (N, H*2), valid_mask bool (N,)).

    Features are VAD-masked WavLM Layer-3 mean+std vectors (H=hidden_size of the
    backbone, typically 768 → 1536-D output).  Silence frames are dropped before
    pooling so std() reflects vocal texture, not speech/pause contrast.

    GPU inference and I/O+preprocessing are pipelined: the producer thread
    pre-loads batch N+1 while the GPU processes batch N.
    """
    if cache_path and cache_path.exists():
        _LOGGER.info("Loading cached embeddings from %s", cache_path)
        emb  = np.load(str(cache_path))
        mask = np.load(str(cache_path).replace("_emb.npy", "_mask.npy"))
        if len(emb) == len(entries):
            return emb, mask
        if len(emb) > len(entries):
            _LOGGER.warning("Cache has more rows (%d) than manifest (%d) — truncating",
                            len(emb), len(entries))
            return emb[:len(entries)], mask[:len(entries)]
        # Cache is shorter: extract only the new tail, then extend
        n_cached = len(emb)
        _LOGGER.info(
            "Cache has %d rows, manifest has %d — extracting %d new entries",
            n_cached, len(entries), len(entries) - n_cached,
        )
        new_emb, new_mask = extract_embeddings(
            entries[n_cached:], base_dir, model_id, device,
            batch_size, io_workers, use_half, cache_path=None,
        )
        emb  = np.concatenate([emb,  new_emb],  axis=0)
        mask = np.concatenate([mask, new_mask], axis=0)
        if cache_path:
            np.save(str(cache_path), emb)
            np.save(str(cache_path).replace("_emb.npy", "_mask.npy"), mask)
            _LOGGER.info("Extended cache saved → %s", cache_path)
        return emb, mask

    _LOGGER.info("Loading model %s on %s  (half=%s)", model_id, device, use_half)
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
    model = AutoModelForAudioXVector.from_pretrained(model_id)
    if use_half and device.type == "cuda":
        model = model.half()
    model = model.to(device)
    model.eval()

    n          = len(entries)
    emb_dim    = model.config.hidden_size * 2   # Layer-3 mean+std → H*2 (1536 for base)
    max_samples = int(_MODEL_SR * _MAX_SECS)

    embeddings = np.zeros((n, emb_dim), dtype=np.float32)
    valid_mask = np.zeros(n, dtype=bool)

    # Start the prefetch producer in a background thread
    # maxsize=4 means up to 4 batches are pre-loaded while GPU works
    q: queue.Queue = queue.Queue(maxsize=4)
    prod = threading.Thread(
        target=_producer,
        args=(entries, base_dir, feature_extractor, max_samples, batch_size, io_workers, q),
        daemon=True,
    )
    prod.start()

    use_cuda = device.type == "cuda"
    pbar = tqdm(total=n, desc="Extracting x-vectors", unit="utt",
                dynamic_ncols=True, smoothing=0.05)

    with torch.inference_mode():
        while True:
            item = q.get()
            if item is None:
                break
            bs, be, feats, valid_idx = item
            b = be - bs

            if feats is not None and valid_idx:
                # Non-blocking H2D transfer overlaps with Python overhead
                inputs = {k: v.to(device, non_blocking=True) for k, v in feats.items()}
                if use_half and device.type == "cuda":
                    inputs = {k: v.half() if v.dtype == torch.float32 else v
                              for k, v in inputs.items()}
                out   = model(**inputs, output_hidden_states=True)
                h3    = out.hidden_states[3].float()            # (B_valid, T, H) — fp32
                emb_t = _vad_speaker_features(h3, energy_threshold=energy_threshold)
                emb_np = emb_t.cpu().numpy()

                for k, j in enumerate(valid_idx):
                    row = emb_np[k]
                    if np.isfinite(row).all():
                        embeddings[bs + j] = row
                        valid_mask[bs + j] = True
                    # else: fp16 overflow → leave as zeros / invalid

            if use_cuda:
                mem = torch.cuda.memory_allocated() / 1e9
                pbar.set_postfix({"GPU": f"{mem:.1f}GB"}, refresh=False)
            pbar.update(b)

    pbar.close()
    prod.join()

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        emb_path  = str(cache_path)
        mask_path = str(cache_path).replace("_emb.npy", "_mask.npy")
        np.save(emb_path,  embeddings)   # uncompressed: 2GB near-random floats compress poorly
        np.save(mask_path, valid_mask)
        _LOGGER.info("Saved embedding cache → %s  +  %s", emb_path, mask_path)

    return embeddings, valid_mask


# ---------------------------------------------------------------------------
# PCA dimensionality reduction
# ---------------------------------------------------------------------------

def reduce_embeddings(
    embeddings: np.ndarray,
    valid_mask: np.ndarray,
    n_components: int,
    fit_max: int = 200_000,
) -> np.ndarray:
    """Fit PCA on up to fit_max valid rows, transform all valid rows.

    Reducing 512→64 makes MiniBatchKMeans distance computations 8× cheaper,
    which is the dominant cost for large k (English: k≈19k).
    """
    valid_idx = np.where(valid_mask)[0]
    # Re-check for NaN/Inf — cache saved before extraction added the isfinite guard
    finite_mask = np.isfinite(embeddings[valid_idx]).all(axis=1)
    valid_idx = valid_idx[finite_mask]

    rng = np.random.default_rng(0)
    fit_idx = (valid_idx if len(valid_idx) <= fit_max
               else rng.choice(valid_idx, fit_max, replace=False))

    _LOGGER.info("Fitting PCA %d→%d on %d samples…", embeddings.shape[1], n_components, len(fit_idx))
    pca = PCA(n_components=n_components, random_state=0)
    pca.fit(embeddings[fit_idx])
    var = pca.explained_variance_ratio_.sum()
    _LOGGER.info("PCA explains %.1f%% of variance", var * 100)

    reduced = np.zeros((len(embeddings), n_components), dtype=np.float32)
    chunk = 100_000
    for i in range(0, len(valid_idx), chunk):
        idx = valid_idx[i : i + chunk]
        reduced[idx] = pca.transform(embeddings[idx]).astype(np.float32)

    n_bad = int((~finite_mask).sum())
    if n_bad:
        _LOGGER.warning("PCA: skipped %d non-finite rows (will be excluded from clustering)", n_bad)

    return reduced


# ---------------------------------------------------------------------------
# Slot allocation
# ---------------------------------------------------------------------------

def allocate_slots(
    lang_counts: dict[str, int],
    target: int,
    exponent: float,
    min_per_lang: int,
) -> dict[str, int]:
    """Allocate target slots across languages using count^exponent weighting.

    exponent=1.0  →  proportional (en gets ~81 % of slots)
    exponent=0.5  →  sqrt  (recommended: en ~39 %, boosts low-resource)
    exponent=0.0  →  uniform
    """
    weights  = {lang: count ** exponent for lang, count in lang_counts.items()}
    total_w  = sum(weights.values())
    slots: dict[str, int] = {}

    for lang, count in lang_counts.items():
        k = max(min_per_lang, round(weights[lang] / total_w * target))
        slots[lang] = min(k, count)

    # Rebalance rounding error onto the largest language
    diff = target - sum(slots.values())
    if diff != 0:
        largest = max(lang_counts, key=lambda l: lang_counts[l])
        slots[largest] = max(min_per_lang,
                             min(slots[largest] + diff, lang_counts[largest]))

    return slots


# ---------------------------------------------------------------------------
# K-Means clustering + centroid selection
# ---------------------------------------------------------------------------

def cluster_and_select(
    embeddings: np.ndarray,
    indices: list[int],
    k: int,
    seed: int,
) -> list[int]:
    """Run MiniBatchKMeans on embeddings[indices]; return k global indices (centroid-nearest)."""
    idx_arr = np.array(indices)
    sub     = embeddings[idx_arr].copy()   # (n_lang, D)

    # Drop any rows with NaN/Inf that slipped through (e.g. fp16 overflow)
    finite_mask = np.isfinite(sub).all(axis=1)
    if not finite_mask.all():
        n_bad = int((~finite_mask).sum())
        _LOGGER.warning("Dropping %d non-finite embedding rows before KMeans", n_bad)
        idx_arr = idx_arr[finite_mask]
        sub     = sub[finite_mask]

    k = min(k, len(sub))
    if k == 0:
        return []

    # L2-normalise — on a unit sphere, Euclidean distance ∝ cosine distance
    norms = np.linalg.norm(sub, axis=1, keepdims=True)
    sub  /= np.where(norms < 1e-8, 1.0, norms)

    _LOGGER.info("  MiniBatchKMeans: n=%d  k=%d", len(sub), k)

    _BATCH     = max(4096, k)  # partial_fit requires batch_size >= n_clusters
    _MAX_EPOCH = 20
    _PATIENCE  = 5     # stop if inertia doesn't improve for this many consecutive epochs

    km  = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=1, batch_size=_BATCH)
    rng = np.random.default_rng(seed)
    prev_inertia = float("inf")
    no_improve   = 0

    with tqdm(
        total=_MAX_EPOCH, unit="ep", leave=False, dynamic_ncols=True,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]",
    ) as pbar:
        for epoch in range(_MAX_EPOCH):
            idx = rng.permutation(len(sub))
            epoch_loss = 0.0
            for i in range(0, len(sub), _BATCH):
                km.partial_fit(sub[idx[i : i + _BATCH]])
                epoch_loss += km.inertia_ * min(_BATCH, len(sub) - i)
            inertia = epoch_loss / len(sub)   # mean loss per sample this epoch

            delta = prev_inertia - inertia
            pbar.set_postfix({"inertia": f"{inertia:.4f}", "Δ": f"{delta:+.4f}"})
            pbar.update(1)

            if delta < 1e-4:
                no_improve += 1
                if no_improve >= _PATIENCE:
                    break
            else:
                no_improve = 0
            prev_inertia = inertia

    centroids = km.cluster_centers_.copy()
    c_norms   = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids /= np.where(c_norms < 1e-8, 1.0, c_norms)

    # FAISS for fast nearest-neighbour lookup: which sample is closest to each centroid
    index = faiss.IndexFlatIP(sub.shape[1])
    index.add(sub)
    _, I = index.search(centroids.astype(np.float32), 1)   # (k, 1)

    seen: set[int] = set()
    selected: list[int] = []
    for li in I[:, 0].tolist():
        if li not in seen:
            seen.add(li)
            selected.append(int(idx_arr[li]))

    return selected


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    _ncpu = os.cpu_count() or 4

    parser = argparse.ArgumentParser(
        description="Build a speaker-diverse subset via language-stratified K-Means.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--manifest",  type=Path,
                        default=Path("/home/flavio/working/tts_datasets/dataset.jsonl"))
    parser.add_argument("--output",    type=Path,
                        default=Path("/home/flavio/working/tts_datasets/speaker_diverse_dataset.jsonl"))
    parser.add_argument("--base-dir",  type=Path, default=Path("/home/flavio/working"),
                        help="Prepended to relative audio_path fields in the manifest")
    parser.add_argument("--target",    type=int,   default=50_000)
    parser.add_argument("--exponent",  type=float, default=0.5,
                        help="Slot-allocation exponent: 1=proportional, 0.5=sqrt, 0=uniform")
    parser.add_argument("--min-per-lang", type=int, default=50)
    parser.add_argument("--model",     default="microsoft/wavlm-base-plus-sv")
    parser.add_argument("--device",    default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--half",      action=argparse.BooleanOptionalAction,
                        default=torch.cuda.is_available(),
                        help="fp16 model inference (default: on when CUDA available)")
    parser.add_argument("--batch-size", type=int, default=256,
                        help="Audio clips per GPU forward pass")
    parser.add_argument("--io-workers", type=int, default=max(1, _ncpu * 2 // 3),
                        help="Threads for parallel .pt loading + resampling in the prefetch producer")
    parser.add_argument("--pca-dim",   type=int, default=64,
                        help="Reduce embeddings to this many dims before clustering "
                             "(faster distance computations; 0 to disable)")
    parser.add_argument("--energy-threshold", type=float, default=0.05,
                        help="VAD threshold for silence removal: WavLM Layer-3 frames "
                             "below this fraction of per-utterance max L2 energy are "
                             "excluded before pooling. Default 0.05 (5%% of peak).")
    parser.add_argument("--seed",      type=int, default=42)
    parser.add_argument(
        "--emb-cache", type=Path, default=None,
        help="Stem path for embedding cache, e.g. tts_datasets/xvector_cache.  "
             "Creates <stem>_emb.npy and <stem>_mask.npy.  "
             "Extraction is skipped when <stem>_emb.npy already exists.",
    )
    parser.add_argument("--languages", nargs="+", default=None, metavar="LANG",
                        help="Restrict clustering to these language codes only "
                             "(e.g. --languages en ko es pt fr). "
                             "Utterances from other languages are still embedded "
                             "but never selected. Default: all languages.")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    # Let FAISS use all cores during K-Means
    faiss.omp_set_num_threads(_ncpu)
    _LOGGER.info("FAISS OMP threads: %d", _ncpu)

    # Resolve cache path (must end in _emb.npy for the mask companion file)
    emb_cache: Path | None = None
    if args.emb_cache is not None:
        stem = str(args.emb_cache).removesuffix("_emb.npy").removesuffix(".npy")
        emb_cache = Path(stem + "_emb.npy")

    t0 = time.perf_counter()

    _LOGGER.info("Loading manifest: %s", args.manifest)
    entries = load_manifest(args.manifest)
    _LOGGER.info("Total entries: %d", len(entries))

    lang_indices: dict[str, list[int]] = defaultdict(list)
    for i, e in enumerate(entries):
        lang_indices[e.get("lang", "unknown")].append(i)

    if args.languages:
        keep = set(args.languages)
        excluded = sorted(l for l in lang_indices if l not in keep)
        lang_indices = {l: v for l, v in lang_indices.items() if l in keep}
        if excluded:
            _LOGGER.info("Excluding %d language(s): %s", len(excluded), ", ".join(excluded))
        _LOGGER.info("Keeping languages: %s", ", ".join(sorted(lang_indices)))

    lang_counts = {lang: len(idxs) for lang, idxs in lang_indices.items()}
    _LOGGER.info(
        "Language distribution:\n%s",
        "\n".join(
            f"  {lang:>8}: {cnt:>7}  ({cnt/len(entries)*100:.1f}%)"
            for lang, cnt in sorted(lang_counts.items(), key=lambda x: -x[1])
        ),
    )

    device = torch.device(args.device)
    embeddings, valid_mask = extract_embeddings(
        entries,
        base_dir=args.base_dir,
        model_id=args.model,
        device=device,
        batch_size=args.batch_size,
        io_workers=args.io_workers,
        use_half=args.half,
        cache_path=emb_cache,
        energy_threshold=args.energy_threshold,
    )
    n_valid = int(valid_mask.sum())
    t_emb = time.perf_counter() - t0
    _LOGGER.info(
        "Embeddings ready: %s  valid=%d/%d  (%.1f s)",
        embeddings.shape, n_valid, len(entries), t_emb,
    )

    # Reduce dimensionality before clustering (major speedup for large k)
    if args.pca_dim > 0 and args.pca_dim < embeddings.shape[1]:
        cluster_embs = reduce_embeddings(embeddings, valid_mask, args.pca_dim)
    else:
        cluster_embs = embeddings

    valid_lang_indices = {
        lang: [i for i in idxs if valid_mask[i]]
        for lang, idxs in lang_indices.items()
    }
    valid_lang_counts = {lang: len(v) for lang, v in valid_lang_indices.items() if v}

    slots = allocate_slots(valid_lang_counts, args.target, args.exponent, args.min_per_lang)
    total_slots = sum(slots.values())
    _LOGGER.info(
        "Slot allocation (exponent=%.2f, target=%d, actual=%d):\n%s",
        args.exponent, args.target, total_slots,
        "\n".join(
            f"  {lang:>8}: {k:>6}  of {valid_lang_counts[lang]:>7}"
            f"  ({k/total_slots*100:.1f}%)"
            for lang, k in sorted(slots.items(), key=lambda x: -x[1])
        ),
    )

    t_cl = time.perf_counter()
    selected: list[int] = []

    # Show a per-language progress bar; log timing for the expensive ones
    for lang in tqdm(sorted(slots), desc="Clustering", unit="lang", dynamic_ncols=True):
        idxs = valid_lang_indices.get(lang, [])
        k    = slots[lang]
        if not idxs or k == 0:
            continue
        _LOGGER.info("Clustering %s  n=%d → k=%d", lang, len(idxs), k)
        t_l = time.perf_counter()
        sel = cluster_and_select(cluster_embs, idxs, k, args.seed)
        elapsed = time.perf_counter() - t_l
        _LOGGER.info("  %s done: %d selected  (%.1f s)", lang, len(sel), elapsed)
        selected.extend(sel)

    selected = sorted(set(selected))
    t_total  = time.perf_counter() - t0
    _LOGGER.info(
        "Done — selected %d utterances  total %.1f s  (emb=%.1f s  cluster=%.1f s)",
        len(selected), t_total, t_emb, time.perf_counter() - t_cl,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for i in selected:
            f.write(json.dumps(entries[i]) + "\n")

    _LOGGER.info("Written → %s", args.output)


if __name__ == "__main__":
    main()
