"""Extract and save the SpeechEncoder from a Lightning training checkpoint."""
from __future__ import annotations

import argparse
import torch

from supertonic_tts.lightning import SpeechAutoencoderModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract SpeechEncoder from checkpoint")
    parser.add_argument("checkpoint", help="Path to .ckpt file")
    parser.add_argument("output", help="Path to save encoder (.pt)")
    args = parser.parse_args()

    print(f"Loading checkpoint: {args.checkpoint}")
    model = SpeechAutoencoderModel.load_from_checkpoint(args.checkpoint, map_location="cpu")
    model.eval()

    encoder = model.encoder
    encoder.save(args.output)
    print(f"Encoder saved to: {args.output}")


if __name__ == "__main__":
    main()
