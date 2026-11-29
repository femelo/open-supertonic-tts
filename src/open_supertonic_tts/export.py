"""Export trained modules from a Lightning checkpoint, in the release layout.

Every trainer in this package saves Lightning checkpoints; inference
(``SpeechGenerator.load_from_pt``, ``OpenSupertonicTTS.from_dir``) reads pickled
modules with fixed names.  ``export_checkpoint`` detects which trainer wrote a
checkpoint and writes the modules it trained:

================================  ==================================================
checkpoint from                   files written
================================  ==================================================
train_autoencoder                 speech-encoder.pt, vocoder.pt
train_supertonic --training-mode  ttl: text_encoder.pt, vector_estimator.pt,
                                  ttl-style-encoder.pt;  dp: duration_predictor.pt,
                                  dp-style-encoder.pt
train_style_encoders --mode       distill: ttl-style-encoder.pt, dp-style-encoder.pt;
                                  ttl: ttl-style-encoder.pt;  dp: dp-style-encoder.pt
train_style_encoder_sampling      ttl-style-encoder.pt
================================  ==================================================

(``train_encoder_distill`` writes ``speech-encoder-*.pt`` directly.)

    python -m open_supertonic_tts.export runs/x/checkpoints/last.ckpt my_model/pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def _kind(ckpt: dict) -> str:
    keys = ckpt.get("state_dict", {}).keys()
    hp = ckpt.get("hyper_parameters", {})
    has = lambda prefix: any(k.startswith(prefix) for k in keys)  # noqa: E731
    if has("encoder.") and has("decoder."):
        return "autoencoder"
    if has("generator."):
        return "supertonic"
    if "lambda_wavlm" in hp:
        return "style_sampling"
    if has("ttl_style_encoder.") and has("dp_style_encoder."):
        return "style_distill"
    if has("ttl_style_encoder."):
        return "style_ttl"
    if has("dp_style_encoder."):
        return "style_dp"
    raise ValueError("unrecognised checkpoint (no known module prefixes in its state_dict)")


def export_checkpoint(checkpoint: str | Path, output_dir: str | Path) -> list[Path]:
    """Write the modules trained in ``checkpoint`` to ``output_dir``; returns the files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    kind = _kind(ckpt)
    files: dict[str, torch.nn.Module] = {}

    if kind == "autoencoder":
        from open_supertonic_tts.lightning import SpeechAutoencoderModel
        m = SpeechAutoencoderModel.load_from_checkpoint(str(checkpoint), map_location="cpu")
        files = {"speech-encoder.pt": m.encoder, "vocoder.pt": m.decoder}
    elif kind == "supertonic":
        from open_supertonic_tts.lightning import SupertonicModel
        m = SupertonicModel.load_from_checkpoint(str(checkpoint), map_location="cpu")
        g = m.generator
        if g.lat_encoder is not None:
            files |= {"text_encoder.pt": g.lat_encoder.text_encoder,
                      "vector_estimator.pt": g.lat_encoder.vector_field,
                      "ttl-style-encoder.pt": g.lat_encoder.style_encoder}
        if g.dur_predictor is not None:
            files |= {"duration_predictor.pt": g.dur_predictor.duration_predictor,
                      "dp-style-encoder.pt": g.dur_predictor.style_encoder}
    elif kind == "style_sampling":
        from open_supertonic_tts.training.train_style_encoder_sampling import StyleEncoderSamplingModel
        m = StyleEncoderSamplingModel.load_from_checkpoint(str(checkpoint), map_location="cpu")
        files = {"ttl-style-encoder.pt": m.ttl_style_encoder}
    else:
        from open_supertonic_tts.training import train_style_encoders as t
        cls = {"style_distill": t.StyleEncoderModel, "style_ttl": t.StyleEncoderTTLModel,
               "style_dp": t.StyleEncoderDPModel}[kind]
        m = cls.load_from_checkpoint(str(checkpoint), map_location="cpu")
        if kind in ("style_distill", "style_ttl"):
            files["ttl-style-encoder.pt"] = m.ttl_style_encoder
        if kind in ("style_distill", "style_dp"):
            files["dp-style-encoder.pt"] = m.dp_style_encoder

    written = []
    for name, module in files.items():
        module = getattr(module, "_orig_mod", module).eval()
        torch.save(module, out / name)
        written.append(out / name)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("output_dir", type=Path)
    args = ap.parse_args()
    for p in export_checkpoint(args.checkpoint, args.output_dir):
        print(p)


if __name__ == "__main__":
    main()
