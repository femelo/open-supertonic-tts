"""Export trained PyTorch modules to ONNX format.

Exports the three modules that were trained locally:
  - SpeechEncoder  (speech-encoder.pt  → speech_encoder.onnx)
  - TTLStyleEncoder (ttl-style-encoder.pt → ttl_style_encoder.onnx)
  - DPStyleEncoder  (dp-style-encoder.pt  → dp_style_encoder.onnx)

Usage
-----
python scripts/export_onnx.py \\
    --pt-dir   assets/pt \\
    --onnx-dir assets/onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def _export(
    module: torch.nn.Module,
    dummy_inputs: tuple,
    output_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict,
) -> None:
    module.eval()
    with torch.no_grad():
        torch.onnx.export(
            module,
            dummy_inputs,
            str(output_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=17,
            do_constant_folding=True,
        )
    print(f"  saved → {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export trained SupertonicTTS modules to ONNX",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--pt-dir",
        type=Path,
        default=Path("assets/pt"),
        help="Directory containing .pt files",
    )
    parser.add_argument(
        "--onnx-dir",
        type=Path,
        default=Path("assets/onnx"),
        help="Output directory for .onnx files",
    )
    parser.add_argument(
        "--speech-encoder",
        type=Path,
        default=None,
        metavar="PATH",
        help="Path to speech-encoder.pt (default: <pt-dir>/speech-encoder.pt)",
    )
    parser.add_argument(
        "--ttl-style-encoder",
        type=Path,
        default=None,
        metavar="PATH",
        help="Path to ttl-style-encoder.pt (default: <pt-dir>/ttl-style-encoder.pt)",
    )
    parser.add_argument(
        "--dp-style-encoder",
        type=Path,
        default=None,
        metavar="PATH",
        help="Path to dp-style-encoder.pt (default: <pt-dir>/dp-style-encoder.pt)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for dummy inputs (1 is fine for export)",
    )
    parser.add_argument(
        "--n-mels",
        type=int,
        default=228,
        help="Number of mel bins expected by SpeechEncoder",
    )
    parser.add_argument(
        "--lat-dim",
        type=int,
        default=144,
        help="Compressed latent dimension expected by style encoders",
    )
    parser.add_argument(
        "--ref-len",
        type=int,
        default=64,
        help="Dummy reference length (latent frames) used to trace the style encoders; "
             "the exported time axis is dynamic",
    )
    args = parser.parse_args()

    args.onnx_dir.mkdir(parents=True, exist_ok=True)

    B = args.batch_size

    # ----------------------------------------------------------- SpeechEncoder
    enc_path = args.speech_encoder or (args.pt_dir / "speech-encoder.pt")
    if enc_path.exists():
        from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import (
            SpeechEncoder,
        )
        print(f"Exporting SpeechEncoder from {enc_path}")
        encoder = torch.load(str(enc_path), weights_only=False, map_location="cpu")
        if hasattr(encoder, "_orig_mod"):
            encoder = encoder._orig_mod
        dummy = (torch.randn(B, args.n_mels, 100),)
        _export(
            encoder,
            dummy,
            args.onnx_dir / "speech_encoder.onnx",
            input_names=["mel_spectrogram"],
            output_names=["latent"],
            dynamic_axes={
                "mel_spectrogram": {0: "batch", 2: "time"},
                "latent": {0: "batch", 2: "time"},
            },
        )
    else:
        print(f"[skip] SpeechEncoder: {enc_path} not found")

    # ------------------------------------------------------- TTLStyleEncoder
    ttl_path = args.ttl_style_encoder or (args.pt_dir / "ttl-style-encoder.pt")
    if ttl_path.exists():
        print(f"Exporting TTLStyleEncoder from {ttl_path}")
        ttl_enc = torch.load(str(ttl_path), weights_only=False, map_location="cpu")
        if hasattr(ttl_enc, "_orig_mod"):
            ttl_enc = ttl_enc._orig_mod
        # Variable-length reference (0.2–9 s); exported without a mask, so feed
        # one unpadded reference per call
        dummy = (torch.randn(B, args.lat_dim, args.ref_len),)
        _export(
            ttl_enc,
            dummy,
            args.onnx_dir / "ttl_style_encoder.onnx",
            input_names=["compressed_latent"],
            output_names=["style_embedding"],
            dynamic_axes={
                "compressed_latent": {0: "batch", 2: "time"},
                "style_embedding": {0: "batch"},
            },
        )
    else:
        print(f"[skip] TTLStyleEncoder: {ttl_path} not found")

    # -------------------------------------------------------- DPStyleEncoder
    dp_path = args.dp_style_encoder or (args.pt_dir / "dp-style-encoder.pt")
    if dp_path.exists():
        print(f"Exporting DPStyleEncoder from {dp_path}")
        dp_enc = torch.load(str(dp_path), weights_only=False, map_location="cpu")
        if hasattr(dp_enc, "_orig_mod"):
            dp_enc = dp_enc._orig_mod
        dummy = (torch.randn(B, args.lat_dim, 80),)
        _export(
            dp_enc,
            dummy,
            args.onnx_dir / "dp_style_encoder.onnx",
            input_names=["compressed_latent"],
            output_names=["style_embedding"],
            dynamic_axes={
                "compressed_latent": {0: "batch", 2: "time"},
                "style_embedding": {0: "batch"},
            },
        )
    else:
        print(f"[skip] DPStyleEncoder: {dp_path} not found")

    print("\nDone.")


if __name__ == "__main__":
    main()
