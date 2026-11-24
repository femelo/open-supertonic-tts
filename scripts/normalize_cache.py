#!/usr/bin/env python3
"""Normalize existing preprocessed audio cache in-place.

For each *.pt audio tensor in the cache directory:
  1. (Optional) Apply Silero VAD to trim leading/trailing silence  --vad
  2. (Optional) Denoise and enhance with resemble-enhance           --enhance
  3. Apply RMS normalization to -20 dBFS (linear RMS = 0.1)
  4. Save back in place
  5. Recompute and overwrite the corresponding *.spec.pt spectrogram

Enhancement order: VAD → enhance/denoise → RMS normalize.
Normalizing *after* enhancement avoids amplifying the noise floor before the
model sees the audio.

Without --enhance: files are processed in parallel with a multiprocessing pool
  (CPU-bound: VAD + RMS + spectrogram).
With    --enhance: a thread pool handles file I/O and spectrogram computation
  while the GPU processes audio in batches.  The enhance model is loaded once
  in the main process and never duplicated across workers.
"""
from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import queue
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T
from tqdm import tqdm

from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import (
    SpeechPreprocessor,
)

_LOGGER = logging.getLogger("supertonic_tts.normalize_cache")
_TARGET_RMS = 0.1   # -20 dBFS
_VAD_SR = 16000     # Silero VAD operates at 16 kHz

# Per-worker globals — initialised once in _worker_init, reused across files
_preprocessor: SpeechPreprocessor | None = None
_detector = None


def _worker_init(n_fft: int, win_length: int, hop_length: int, sample_rate: int, n_mels: int, use_vad: bool) -> None:
    global _preprocessor, _detector
    # Each worker uses 1 PyTorch thread to avoid N workers × 24 threads thrashing.
    torch.set_num_threads(1)
    _preprocessor = SpeechPreprocessor(
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        sample_rate=sample_rate,
        n_mels=n_mels,
    )
    if use_vad:
        from supertonic_tts.audio.vad import SileroVoiceActivityDetector
        _detector = SileroVoiceActivityDetector.load()


def _trim_with_vad(audio: torch.Tensor, sample_rate: int, detector) -> torch.Tensor:
    from supertonic_tts.audio.trim import trim_silence

    resample = T.Resample(orig_freq=sample_rate, new_freq=_VAD_SR)
    audio_16k = resample(audio).squeeze(0).numpy()

    offset_sec, duration_sec = trim_silence(
        audio_16k,
        detector,
        threshold=0.2,
        samples_per_chunk=480,
        sample_rate=_VAD_SR,
        keep_chunks_before=2,
        keep_chunks_after=2,
    )

    if duration_sec is None:
        return audio

    start = int(offset_sec * sample_rate)
    end = min(start + int(duration_sec * sample_rate), audio.size(1))
    trimmed = audio[:, start:end]
    return trimmed if trimmed.size(1) > 0 else audio


def _rms_normalize(audio: torch.Tensor) -> torch.Tensor:
    rms = audio.pow(2).mean().sqrt()
    if rms > 1e-8:
        audio = (audio * (_TARGET_RMS / rms)).clamp(-1.0, 1.0)
    return audio


# ---------------------------------------------------------------------------
# CPU-only parallel path  (no --enhance)
# ---------------------------------------------------------------------------

def _normalize_one(args_tuple: tuple) -> str | None:
    audio_path, sample_rate, use_vad = args_tuple
    spec_path = audio_path.parent / f"{audio_path.stem}.spec.pt"
    try:
        audio = torch.load(audio_path, weights_only=True)  # (1, T)
        audio = _rms_normalize(audio)
        if use_vad:
            audio = _trim_with_vad(audio, sample_rate, _detector)
        audio = _rms_normalize(audio)
        torch.save(audio, audio_path)
        spec = _preprocessor(audio).squeeze(0)  # type: ignore[misc]
        torch.save(spec, spec_path)
        return None
    except Exception as exc:
        return f"{audio_path}: {exc}"


def _run_parallel(audio_files: list[Path], args: argparse.Namespace) -> list[str]:
    work = [(p, args.sample_rate, args.vad) for p in audio_files]
    errors: list[str] = []

    with mp.Pool(
        args.workers,
        initializer=_worker_init,
        initargs=(args.n_fft, args.win_length, args.hop_length,
                  args.sample_rate, args.n_mels, args.vad),
    ) as pool:
        for result in tqdm(
            pool.imap_unordered(_normalize_one, work, chunksize=32),
            total=len(audio_files),
            desc="Normalizing",
            unit="file",
        ):
            if result is not None:
                errors.append(result)
                _LOGGER.warning("Failed: %s", result)

    return errors


# ---------------------------------------------------------------------------
# GPU batched enhancement path  (--enhance)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def _enhance_batch(
    model,
    dwavs: list[torch.Tensor],
    sr: int,
    device: torch.device,
    chunk_seconds: float = 30.0,
    npad: int = 441,
) -> list[torch.Tensor]:
    """Enhance a batch of 1-D waveforms in a single GPU forward pass.

    Falls back to single-file chunked inference for files longer than
    chunk_seconds (rare in TTS datasets).
    Returns a list of 1-D tensors at *sr*, same order as input.
    """
    from resemble_enhance.inference import inference as re_inference

    hp_rate: int = model.hp.wav_rate
    chunk_len = int(hp_rate * chunk_seconds)

    # Resample to model rate if necessary
    if sr != hp_rate:
        dwavs_hp = [torchaudio.functional.resample(w, sr, hp_rate) for w in dwavs]
    else:
        dwavs_hp = list(dwavs)

    short_idx = [i for i, w in enumerate(dwavs_hp) if w.shape[0] <= chunk_len]
    long_idx   = [i for i, w in enumerate(dwavs_hp) if w.shape[0] > chunk_len]

    results: list[torch.Tensor | None] = [None] * len(dwavs)

    # ----- batched forward for short files ---------------------------------
    if short_idx:
        wavs = [dwavs_hp[i] for i in short_idx]
        lengths = [w.shape[0] for w in wavs]
        max_len = max(lengths)

        abs_maxes = [w.abs().max().clamp(min=1e-7) for w in wavs]
        # Normalise + pad to uniform length (+ npad tail for model stability)
        padded = [
            F.pad(w / m, (0, npad + max_len - w.shape[0]))
            for w, m in zip(wavs, abs_maxes)
        ]
        batch = torch.stack(padded).to(device)       # (B, T_max+npad)
        out   = model(batch).cpu()                   # (B, T_max+npad)

        for j, (i, m, length) in enumerate(zip(short_idx, abs_maxes, lengths)):
            results[i] = out[j, :length] * m

    # ----- single-file chunked inference for long files --------------------
    for i in long_idx:
        hwav, _ = re_inference(model, dwavs_hp[i], hp_rate, device)
        results[i] = hwav

    # Resample back if necessary
    if sr != hp_rate:
        results = [torchaudio.functional.resample(r, hp_rate, sr) for r in results]  # type: ignore[arg-type]

    return results  # type: ignore[return-value]


def _run_enhance(audio_files: list[Path], args: argparse.Namespace) -> list[str]:
    # Suppress the per-chunk trange inside resemble-enhance so it doesn't
    # interleave with our file-level progress bar.
    import resemble_enhance.inference as _re_inf
    _re_inf.trange = lambda *a, **kw: range(*[int(x) for x in a])

    from resemble_enhance.inference import remove_weight_norm_recursively
    from resemble_enhance.enhancer.inference import load_enhancer

    device = torch.device(args.enhance_device)

    _LOGGER.info("Loading resemble-enhance model on %s…", device)
    model = load_enhancer(args.enhance_run_dir, device)
    model.configurate_(
        nfe=args.enhance_nfe,
        solver="midpoint",
        lambd=args.enhance_lambd,
        tau=0.5,
    )
    remove_weight_norm_recursively(model)
    model.eval()
    _LOGGER.info(
        "Model ready  (nfe=%d  lambd=%.2f)", args.enhance_nfe, args.enhance_lambd
    )

    preprocessor = SpeechPreprocessor(
        n_fft=args.n_fft,
        win_length=args.win_length,
        hop_length=args.hop_length,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
    )

    detector = None
    if args.vad:
        from supertonic_tts.audio.vad import SileroVoiceActivityDetector
        detector = SileroVoiceActivityDetector.load()

    # --- helpers running in thread pool ------------------------------------

    def _pre(path: Path) -> tuple[Path, torch.Tensor]:
        """Load + pre-normalize + VAD trim.  Returns (path, audio (1,T))."""
        audio = torch.load(path, weights_only=True)
        audio = _rms_normalize(audio)
        if args.vad:
            audio = _trim_with_vad(audio, args.sample_rate, detector)
        return path, audio

    def _post(path: Path, audio: torch.Tensor) -> str | None:
        """RMS normalize + save audio + recompute spectrogram."""
        try:
            audio = _rms_normalize(audio)
            torch.save(audio, path)
            spec = preprocessor(audio).squeeze(0)
            torch.save(spec, path.parent / f"{path.stem}.spec.pt")
            return None
        except Exception as exc:
            return f"{path}: {exc}"

    # --- main batched loop -------------------------------------------------

    errors: list[str] = []
    batch_size = args.enhance_batch_size
    n_batches = (len(audio_files) + batch_size - 1) // batch_size

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        with tqdm(total=len(audio_files), desc="Enhancing", unit="file") as pbar:
            for b in range(n_batches):
                batch_paths = audio_files[b * batch_size : (b + 1) * batch_size]

                # 1. Parallel pre-process (load + VAD)
                pre_results = list(executor.map(_pre, batch_paths))

                # 2. GPU enhance batch
                try:
                    enhanced = _enhance_batch(
                        model,
                        [audio.squeeze(0) for _, audio in pre_results],
                        args.sample_rate,
                        device,
                    )
                except Exception as exc:
                    for path in batch_paths:
                        errors.append(f"{path}: {exc}")
                        _LOGGER.warning("Enhance failed for batch at %s: %s", path, exc)
                    pbar.update(len(batch_paths))
                    continue

                # 3. Parallel post-process (normalize + save + spectrogram)
                futures = {
                    executor.submit(_post, path, hwav.unsqueeze(0)): path
                    for (path, _), hwav in zip(pre_results, enhanced)
                }
                for fut, path in futures.items():
                    err = fut.result()
                    if err:
                        errors.append(err)
                        _LOGGER.warning("Post-process failed: %s", err)

                pbar.update(len(batch_paths))

    return errors


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _audio_files_from_manifest(manifest: Path, base_dir: Path) -> list[Path]:
    import json
    files: list[Path] = []
    seen: set[Path] = set()
    with open(manifest) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            rel = e.get("audio_path")
            if not rel:
                continue
            p = (base_dir / rel).resolve()
            if p not in seen and p.exists():
                seen.add(p)
                files.append(p)
    return files


def main() -> None:
    import os
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    parser = argparse.ArgumentParser(
        description="Normalize audio cache in-place and recompute spectrograms.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path,
                        help="JSONL dataset file; processes the audio_path of every entry")
    source.add_argument("--cache-dir", type=Path,
                        help="Directory containing *.pt audio files (legacy: processes all files)")
    parser.add_argument("--base-dir", type=Path, default=Path("/home/flavio/working"),
                        help="Prepended to relative audio_path fields in the manifest")
    parser.add_argument("--sample-rate", type=int, default=44100)
    parser.add_argument("--n-fft",       type=int, default=2048)
    parser.add_argument("--win-length",  type=int, default=2048)
    parser.add_argument("--hop-length",  type=int, default=512)
    parser.add_argument("--n-mels",      type=int, default=228)
    parser.add_argument("--vad",         action="store_true",
                        help="Trim silence with Silero VAD before processing")
    parser.add_argument("--workers",     type=int,
                        default=max(1, (mp.cpu_count() or 1) // 2),
                        help="CPU workers for parallel I/O and spectrogram computation")

    grp = parser.add_argument_group("resemble-enhance  (skipped unless --enhance is set)")
    grp.add_argument("--enhance",            action="store_true",
                     help="Denoise and enhance audio before normalizing")
    grp.add_argument("--enhance-device",     default="cuda" if torch.cuda.is_available() else "cpu",
                     help="Device for the enhance model")
    grp.add_argument("--enhance-batch-size", type=int, default=8,
                     help="Audio files per GPU forward pass")
    grp.add_argument("--enhance-nfe",        type=int, default=32,
                     help="ODE solver function evaluations (lower = faster)")
    grp.add_argument("--enhance-lambd",      type=float, default=0.5,
                     help="Denoiser blend strength [0=off, 1=full denoise]")
    grp.add_argument("--enhance-run-dir",    type=Path, default=None,
                     help="Custom resemble-enhance model directory (auto-downloads if unset)")

    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)

    if args.manifest:
        audio_files = _audio_files_from_manifest(args.manifest, args.base_dir)
    else:
        audio_files = sorted(
            p for p in args.cache_dir.rglob("*.pt") if ".spec." not in p.name
        )

    if not audio_files:
        _LOGGER.error("No *.pt audio files found in %s", cache_dir)
        return

    mode = "VAD + enhance + normalize" if args.enhance else "normalize" + (" + VAD" if args.vad else "")
    _LOGGER.info("%d file(s)  mode: %s  workers: %d", len(audio_files), mode, args.workers)

    errors = _run_enhance(audio_files, args) if args.enhance else _run_parallel(audio_files, args)

    if errors:
        _LOGGER.warning("%d file(s) failed:", len(errors))
        for e in errors[:20]:
            _LOGGER.warning("  %s", e)
    else:
        _LOGGER.info("All files processed successfully.")


if __name__ == "__main__":
    main()
