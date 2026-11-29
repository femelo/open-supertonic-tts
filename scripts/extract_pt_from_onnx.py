"""Extract PyTorch .pt files from ONNX models shipped with SupertonicTTS.

Loads each ONNX model via its ``load_from_onnx`` class method and saves
the resulting PyTorch module as a standalone .pt file.  Run this once after
obtaining the ONNX assets to get pt/ counterparts for all pre-trained modules.

Usage
-----
python scripts/extract_pt_from_onnx.py \\
    --onnx-dir  onnx \\
    --output-dir pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract PyTorch .pt files from SupertonicTTS ONNX models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--onnx-dir",
        type=Path,
        default=Path("onnx"),
        help="Directory containing the ONNX model files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("pt"),
        help="Directory where .pt files will be saved",
    )
    parser.add_argument(
        "--map-location",
        default="cpu",
        help="Device to map tensors to during extraction",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ vocoder
    from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import (
        SpeechDecoder,
    )
    onnx_path = args.onnx_dir / "vocoder.onnx"
    out_path = args.output_dir / "vocoder.pt"
    print(f"Extracting SpeechDecoder: {onnx_path} → {out_path}")
    decoder = SpeechDecoder.load_from_onnx(str(onnx_path))
    decoder.save(str(out_path))

    # -------------------------------------------------------- duration predictor
    from open_supertonic_tts.models.modules.duration.duration_prediction import (
        DurationPredictor,
    )
    onnx_path = args.onnx_dir / "duration_predictor.onnx"
    out_path = args.output_dir / "duration_predictor.pt"
    print(f"Extracting DurationPredictor: {onnx_path} → {out_path}")
    dp = DurationPredictor.load_from_onnx(str(onnx_path))
    dp.save(str(out_path))

    # ----------------------------------------------------------- text encoder
    from open_supertonic_tts.models.modules.text_to_latent_encoding.encoders import (
        TTLTextEncoder,
    )
    onnx_path = args.onnx_dir / "text_encoder.onnx"
    out_path = args.output_dir / "text_encoder.pt"
    print(f"Extracting TTLTextEncoder: {onnx_path} → {out_path}")
    te = TTLTextEncoder.load_from_onnx(str(onnx_path))
    te.save(str(out_path))

    # -------------------------------------------------------- vector estimator
    from open_supertonic_tts.models.modules.text_to_latent_encoding.vector_field_estimator import (
        VectorFieldEstimator,
    )
    onnx_path = args.onnx_dir / "vector_estimator.onnx"
    out_path = args.output_dir / "vector_estimator.pt"
    print(f"Extracting VectorFieldEstimator: {onnx_path} → {out_path}")
    ve = VectorFieldEstimator.load_from_onnx(str(onnx_path))
    ve.save(str(out_path))

    print("\nDone.  PT files saved to:", args.output_dir)
    print("Note: speech-encoder.pt, ttl-style-encoder.pt and dp-style-encoder.pt are not")
    print("      part of the ONNX release: download them from fdemelo/open-supertonic2-pytorch")
    print("      or export your own checkpoints with `python -m open_supertonic_tts.export`.")


if __name__ == "__main__":
    main()
