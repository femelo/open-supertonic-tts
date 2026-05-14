"""Extract voice style embeddings from a reference audio and save to JSON.

The output JSON is compatible with the style files in assets/voice_styles/ and
can be passed directly to test_inference.py via --style.

Usage
-----
python scripts/extract_voice_style.py \\
    --reference /path/to/reference.wav \\
    --output    assets/voice_styles/my_voice.json \\
    --pt-dir    assets/pt

Supported input formats: wav, mp3, ogg, flac (any sample rate).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torchaudio

from supertonic_tts.models.speech_generator import SpeechGenerator

TARGET_SAMPLE_RATE = 44100


def load_audio(path: str | Path, target_sr: int = TARGET_SAMPLE_RATE) -> torch.Tensor:
    """Load and resample audio to target_sr.  Returns (1, T) float32 in [-1, 1]."""
    wav, sr = torchaudio.load(str(path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    wav = wav / max(wav.abs().max().item(), 1e-6)
    return wav  # (1, T)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract voice style embeddings from a reference audio",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--reference", type=Path, required=True,
                        help="Reference audio file (wav, mp3, ogg, flac)")
    parser.add_argument("--output",    type=Path, default=None,
                        help="Output JSON path (default: <reference stem>.json next to reference)")
    parser.add_argument("--pt-dir",    type=Path, default=Path("assets/pt"),
                        help="Directory containing speech-encoder.pt, ttl-style-encoder.pt, "
                             "dp-style-encoder.pt")
    parser.add_argument("--single-crop", action="store_true",
                        help="Use only the first 50-frame crop for the TTL embedding "
                             "instead of averaging all crops")
    args = parser.parse_args()

    output = args.output or args.reference.with_suffix(".json")

    print(f"Reference : {args.reference}")
    audio = load_audio(args.reference, TARGET_SAMPLE_RATE)
    duration_s = audio.size(-1) / TARGET_SAMPLE_RATE
    print(f"  loaded  : {audio.shape}  ({duration_s:.2f}s @ {TARGET_SAMPLE_RATE} Hz)")

    ttl_mode = "single crop" if args.single_crop else "average"
    print(f"TTL mode  : {ttl_mode}")
    print(f"PT dir    : {args.pt_dir}")

    speech_encoder = torch.load(
        str(args.pt_dir / "speech-encoder.pt"),
        weights_only=False,
        map_location="cpu",
    )
    if hasattr(speech_encoder, "_orig_mod"):
        speech_encoder = speech_encoder._orig_mod
    speech_encoder.eval()

    generator = SpeechGenerator()
    generator.load_style_encoders(
        str(args.pt_dir / "ttl-style-encoder.pt"),
        str(args.pt_dir / "dp-style-encoder.pt"),
    )
    generator.eval()

    t0 = time.perf_counter()
    style = generator.encode_voice_style(
        audio,
        speech_encoder=speech_encoder,
        sample_rate=TARGET_SAMPLE_RATE,
        ttl_single_crop=args.single_crop,
    )
    elapsed = time.perf_counter() - t0

    print(f"\nExtracted ({elapsed:.2f}s):")
    print(f"  ttl_enc : {style.ttl_enc.shape}")
    print(f"  dur_prd : {style.dur_prd.shape}")

    style.save(output, source_file=str(args.reference), sample_rate=TARGET_SAMPLE_RATE)
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
