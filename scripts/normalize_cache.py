#!/usr/bin/env python3
"""Normalize existing preprocessed audio cache in-place.

For each *.pt audio tensor in the cache directory:
  1. (Optional) Apply Silero VAD to trim leading/trailing silence  --vad
  2. Apply RMS normalization to -20 dBFS (linear RMS = 0.1)
  3. Save back in place
  4. Recompute and overwrite the corresponding *.spec.pt spectrogram

This avoids re-running the full preprocessing pipeline when only volume
normalization (and optionally silence trimming) is needed.
"""
from __future__ import annotations
import argparse
import logging
import multiprocessing as mp
from pathlib import Path

import torch
import torchaudio.transforms as T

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
    # Each worker uses 1 PyTorch thread — prevents 22 workers × 24 threads = 528
    # threads thrashing over 24 cores.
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


def _trim_with_vad(audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
    from supertonic_tts.audio.trim import trim_silence

    resample = T.Resample(orig_freq=sample_rate, new_freq=_VAD_SR)
    audio_16k = resample(audio).squeeze(0).numpy()

    assert _detector is not None
    offset_sec, duration_sec = trim_silence(
        audio_16k,
        _detector,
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


def _normalize_one(args_tuple: tuple) -> str | None:
    audio_path, sample_rate, use_vad = args_tuple
    spec_path = audio_path.parent / f"{audio_path.stem}.spec.pt"
    try:
        audio = torch.load(audio_path, weights_only=True)  # (1, T)

        if use_vad:
            audio = _trim_with_vad(audio, sample_rate)

        rms = audio.pow(2).mean().sqrt()
        if rms > 1e-8:
            audio = (audio * (_TARGET_RMS / rms)).clamp(-1.0, 1.0)

        torch.save(audio, audio_path)

        spec = _preprocessor(audio).squeeze(0)  # type: ignore[misc]
        torch.save(spec, spec_path)
        return None
    except Exception as exc:
        return f"{audio_path}: {exc}"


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
    parser.add_argument("--vad", action="store_true", help="Apply Silero VAD to trim silence")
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
        "Processing %d file(s) with %d worker(s) — RMS target %.2f (-20 dBFS)%s",
        len(audio_files),
        args.workers,
        _TARGET_RMS,
        ", VAD trimming enabled" if args.vad else "",
    )

    work = [(p, args.sample_rate, args.vad) for p in audio_files]

    errors: list[str] = []
    done = 0

    with mp.Pool(
        args.workers,
        initializer=_worker_init,
        initargs=(args.n_fft, args.win_length, args.hop_length, args.sample_rate, args.n_mels, args.vad),
    ) as pool:
        for result in pool.imap_unordered(_normalize_one, work, chunksize=32):
            done += 1
            if result is not None:
                errors.append(result)
                _LOGGER.warning("Failed: %s", result)
            if done % 1000 == 0 or done == len(audio_files):
                _LOGGER.info("  %d / %d", done, len(audio_files))

    if errors:
        _LOGGER.warning("%d file(s) failed to process", len(errors))
    else:
        _LOGGER.info("All files processed successfully.")


if __name__ == "__main__":
    main()
