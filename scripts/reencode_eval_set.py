#!/usr/bin/env python3
"""Re-encode the reference latents of a style evaluation set with another speech encoder.

Copies eval_manifest.jsonl and ceiling_manifest.jsonl from --eval-dir to
--output-dir with every reference latent recomputed from the reference's
cached audio (mel → encoder → temporal compression).  Items, references and
held-out speakers stay the same, so results compare directly.

    python scripts/reencode_eval_set.py --eval-dir tts_datasets/style_eval \\
        --encoder runs/encoder_distill/speech-encoder-best.pt --output-dir tts_datasets/style_eval_distill
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from supertonic_tts.audio.degrade import rms_normalize
from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechPreprocessor
from supertonic_tts.models.modules.text_to_latent_encoding.temporal_compressor import TemporalLatentCompressor
from supertonic_tts.train_style_encoders import _load_speech_encoder


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    lat_dir = args.output_dir / "latents"
    lat_dir.mkdir(parents=True, exist_ok=True)
    enc = _load_speech_encoder(args.encoder).to(args.device).eval()
    pre = SpeechPreprocessor(n_fft=2048, win_length=2048, hop_length=512, sample_rate=44100)
    comp = TemporalLatentCompressor(input_dim=24, output_dim=144)
    new_path: dict[str, str] = {}
    items = [json.loads(l) for l in open(args.eval_dir / "eval_manifest.jsonl", encoding="utf-8")]
    with torch.no_grad():
        for it in items:
            audio = torch.load(it["ref"]["audio_path"], weights_only=True).float().reshape(1, -1)
            lat, _ = comp.compress(enc(pre(rms_normalize(audio)).to(args.device)))
            p = lat_dir / f"{it['id']}.lat.pt"
            torch.save(lat[0].cpu(), p)
            new_path[it["ref"]["latent_path"]] = str(p)
            it["ref"]["latent_path"] = str(p)
    with open(args.output_dir / "eval_manifest.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(args.output_dir / "ceiling_manifest.jsonl", "w", encoding="utf-8") as f:
        for l in open(args.eval_dir / "ceiling_manifest.jsonl", encoding="utf-8"):
            r = json.loads(l)
            r["latent_path"] = new_path[r["latent_path"]]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for name in ("heldout_speakers.json",):
        (args.output_dir / name).write_text((args.eval_dir / name).read_text())
    print(f"{len(items)} references re-encoded → {args.output_dir}")


if __name__ == "__main__":
    main()
