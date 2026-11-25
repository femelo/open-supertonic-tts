"""Generate and play audio for all style embeddings in a .pt file.

Usage
-----
python scripts/test_style_embeddings.py \\
    --ttl assets/golden_real_data/all/style_ttl_all.pt \\
    --dp  assets/golden_real_data/all/style_dp_all.pt \\
    --text "The quick brown fox jumps over the lazy dog." \\
    --lang en \\
    --pt-dir assets/pt \\
    --play

When --dp is absent, falls back to assets/voice_styles/M1.json.
Use --no-play to skip audio playback (just write wav files).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import soundfile as sf
import torch

from supertonic_tts.models.speech_generator import SpeechGenerator
from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechDecoder
from supertonic_tts.models.modules.text_vectorizer import TextVectorizer


DEFAULT_TEXT = (
    "Four score and seven years ago our fathers brought forth on this continent "
    "a new nation, conceived in liberty and dedicated to the proposition that "
    "all men are created equal."
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate audio for all style embeddings in a .pt file",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ttl", type=Path, default=Path("assets/golden_real_data/all/style_ttl_all.pt"))
    parser.add_argument("--dp",  type=Path, default=None,
                        help="Paired DP embeddings .pt; falls back to M1.json if absent")
    parser.add_argument("--dp-fallback", type=Path, default=Path("assets/voice_styles/M1.json"))
    parser.add_argument("--pt-dir", type=Path, default=Path("assets/pt"))
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--lang", default="en")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/style_test"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--play", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--play-gap", type=float, default=6.0,
                        help="Seconds to wait between playbacks")
    parser.add_argument("--indexes", type=int, nargs="+", default=None,
                        help="Subset of indexes to generate (default: all)")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    gen = SpeechGenerator()
    gen.load_from_pt(str(args.pt_dir))
    gen = gen.to(device).eval()
    dec = SpeechDecoder.load(str(args.pt_dir / "vocoder.pt")).to(device).eval()

    ttl_embs = torch.load(str(args.ttl), map_location=device)
    print(f"TTL: {ttl_embs.shape}  ({args.ttl})")

    dp_path = args.dp if args.dp and args.dp.exists() else None
    if dp_path:
        dp_embs = torch.load(str(dp_path), map_location=device)
        print(f"DP:  {dp_embs.shape}  ({dp_path})")
        paired = True
    else:
        with open(args.dp_fallback) as f:
            m1 = json.load(f)
        dp_fixed = torch.tensor(m1["style_dp"]["data"]).reshape(m1["style_dp"]["dims"]).to(device)
        print(f"DP:  using fallback {args.dp_fallback}")
        paired = False

    vectorizer = TextVectorizer()
    txt_ids, txt_msk = vectorizer.tokenize([args.text], lang_seq=args.lang)
    txt_ids = txt_ids.to(device)
    txt_msk = txt_msk.to(device)
    print(f"Text ({args.lang}): {args.text!r}\n")

    indexes = args.indexes if args.indexes is not None else list(range(len(ttl_embs)))

    for idx in indexes:
        dp_emb = dp_embs[idx : idx + 1] if paired else dp_fixed
        noise_gen = torch.Generator(device=device)
        noise_gen.manual_seed(args.seed)
        with torch.no_grad():
            audio, dur = gen.predict(
                txt_ids=txt_ids,
                txt_msk=txt_msk,
                ttl_enc_stl_emb=ttl_embs[idx : idx + 1],
                dur_prd_stl_emb=dp_emb,
                speech_decoder=dec,
                noise_generator=noise_gen,
            )
        path = args.output_dir / f"style_{idx:04d}.wav"
        wav = audio.squeeze().cpu().float().numpy()
        sf.write(str(path), wav, 44100)
        print(f"  [{idx:04d}] dur={dur.item():.2f}s -> {path}")
        if args.play:
            subprocess.Popen(["aplay", str(path)])
            time.sleep(args.play_gap)

    print("\nDone.")


if __name__ == "__main__":
    main()
