#!/usr/bin/env python3
"""Export the TTL style encoder of a train_style_encoders --mode ttl checkpoint.

Writes the pickled TTLStyleEncoder that eval_style (``encoder:TTL_PT``) and
inference load.  Run from the directory the training ``--pt-dir`` was
relative to.

    python scripts/export_ttl_style_encoder.py \\
        runs/style_ttl_e2e/checkpoints/periodic-step=0010000.ckpt \\
        runs/style_ttl_e2e/export/ttl-style-encoder-10k.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from supertonic_tts.train_style_encoders import StyleEncoderTTLModel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    hp = torch.load(args.checkpoint, map_location="cpu", weights_only=False).get("hyper_parameters", {})
    cls = StyleEncoderTTLModel
    if "lambda_wavlm" in hp:  # train_style_encoder_sampling checkpoint
        from supertonic_tts.train_style_encoder_sampling import StyleEncoderSamplingModel
        cls = StyleEncoderSamplingModel
    model = cls.load_from_checkpoint(str(args.checkpoint), map_location="cpu")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.ttl_style_encoder.eval(), args.output)
    print(f"{args.checkpoint} → {args.output}")


if __name__ == "__main__":
    main()
