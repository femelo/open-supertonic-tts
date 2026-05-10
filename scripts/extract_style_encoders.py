"""Extract and save TTLStyleEncoder and DPStyleEncoder from a style-encoder checkpoint."""
from __future__ import annotations

import argparse

from supertonic_tts.train_style_encoders import StyleEncoderModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract style encoders from checkpoint")
    parser.add_argument("checkpoint", help="Path to .ckpt file from train_style_encoders")
    parser.add_argument("ttl_output", help="Path to save TTLStyleEncoder (.pt)")
    parser.add_argument("dp_output",  help="Path to save DPStyleEncoder (.pt)")
    args = parser.parse_args()

    print(f"Loading checkpoint: {args.checkpoint}")
    model = StyleEncoderModel.load_from_checkpoint(args.checkpoint, map_location="cpu")
    model.eval()
    model.save(args.ttl_output, args.dp_output)


if __name__ == "__main__":
    main()
