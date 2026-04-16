#!/usr/bin/env python3
"""Normalize existing preprocessed audio cache in-place.

For each *.pt audio tensor in the cache directory:
  1. Load the tensor
  2. Apply RMS normalization to -20 dBFS (linear RMS = 0.1)
  3. Save it back in place
  4. Recompute and overwrite the corresponding *.spec.pt spectrogram

This avoids re-running the full preprocessing pipeline (VAD, silence
trimming, resampling) when only volume normalization is needed.
"""
from __future__ import annotations
import argparse
import logging
import multiprocessing as mp
from pathlib import Path

import torch
from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import (
    SpeechPreprocessor,
)

_LOGGER = logging.getLogger("supertonic_tts.normalize_cache")
_TARGET_RMS = 0.1  # -20 dBFS


def _normalize_one(
    audio_path: Path,
    n_fft: int,
    win_length: int,
    hop_length: int,
    sample_rate: int,
    n_mels: int = 228,
) -> str | None:
    """Normalize one audio file and recompute its spectrogram.

    Returns an error string on failure, None on success.
    """
    spec_path = audio_path.parent / f"{audio_path.stem}.spec.pt"
    try:
        audio = torch.load(audio_path, weights_only=True)

        rms = audio.pow(2).mean().sqrt()
        if rms > 1e-8:
            audio = (audio * (_TARGET_RMS / rms)).clamp(-1.0, 1.0)

        torch.save(audio, audio_path)

        preprocessor = SpeechPreprocessor(
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            sample_rate=sample_rate,
            n_mels=n_mels,
        )
        spec = preprocessor(audio).squeeze(0)
        torch.save(spec, spec_path)
        return None
    except Exception as exc:
        return f"{audio_path}: {exc}"


def _worker(args_tuple: tuple) -> str | None:
    return _normalize_one(*args_tuple)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize audio cache in-place and recompute spectrograms."
    )
    parser.add_argument("cache_dir", type=Path, help="Cache directory containing *.pt files")
    parser.add_argument("--sample-rate", type=int, default=44100)
    parser.add_argument("--n-fft", type=int, default=2048)
    parser.add_argument("--win-length", type=int, default=2048)
    parser.add_argument("--hop-length", type=int, default=512)
    parser.add_argument("--n-mels", type=int, default=228)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (mp.cpu_count() or 1) // 2),
        help="Number of parallel workers (default: half of CPU count)",
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)

    cache_dir = Path(args.cache_dir)
    audio_files = sorted(p for p in cache_dir.rglob("*.pt") if ".spec." not in p.name)

    if not audio_files:
        _LOGGER.error("No *.pt audio files found in %s", cache_dir)
        return

    _LOGGER.info(
        "Normalizing %d file(s) with %d worker(s) — target RMS %.2f (-20 dBFS)",
        len(audio_files),
        args.workers,
        _TARGET_RMS,
    )

    work = [
        (p, args.n_fft, args.win_length, args.hop_length, args.sample_rate, args.n_mels)
        for p in audio_files
    ]

    errors: list[str] = []
    done = 0

    with mp.Pool(args.workers) as pool:
        for result in pool.imap_unordered(_worker, work, chunksize=16):
            done += 1
            if result is not None:
                errors.append(result)
                _LOGGER.warning("Failed: %s", result)
            if done % 1000 == 0 or done == len(audio_files):
                _LOGGER.info("  %d / %d", done, len(audio_files))

    if errors:
        _LOGGER.warning("%d file(s) failed to process", len(errors))
    else:
        _LOGGER.info("All files normalized successfully.")


if __name__ == "__main__":
    main()
