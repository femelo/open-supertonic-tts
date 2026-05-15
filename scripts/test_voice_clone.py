"""Extract voice style from a reference audio and run inference.

Two loading paths are tested:
  - ONNX: speech_encoder.onnx + ttl_style_encoder.onnx + dp_style_encoder.onnx
           run via onnxruntime; SpeechPreprocessor and TemporalLatentCompressor
           stay in PyTorch (they have no ONNX counterparts).
  - PT  : speech-encoder.pt + ttl-style-encoder.pt + dp-style-encoder.pt
           run entirely in PyTorch via SpeechGenerator.encode_voice_style().

After extraction, both style embeddings are used for TTS inference (same paths
as test_inference.py) and the resulting audio is saved.

Usage
-----
python scripts/test_voice_clone.py \\
    --reference /path/to/reference.wav \\
    --onnx-dir  assets/onnx \\
    --pt-dir    assets/pt \\
    --output-dir /tmp/voice_clone_test \\
    --text "Hello, this is a cloned voice."
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
import onnxruntime as ort

from supertonic_tts.models.speech_generator import SpeechGenerator
from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import (
    SpeechDecoder,
    SpeechEncoder,
    SpeechPreprocessor,
)
from supertonic_tts.models.modules.text_to_latent_encoding.temporal_compressor import (
    TemporalLatentCompressor,
)
from supertonic_tts.models.modules.text_vectorizer import TextVectorizer
from supertonic_tts.utils.style import Style

TARGET_SAMPLE_RATE = 44100
CROP_LEN = 50


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

def load_audio(path: str | Path, target_sr: int = TARGET_SAMPLE_RATE) -> torch.Tensor:
    """Load audio and resample to target_sr.  Returns (1, T) float32 in [-1, 1]."""
    wav, sr = torchaudio.load(str(path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    wav = wav / max(wav.abs().max().item(), 1e-6)  # normalise peak to ±1
    return wav  # (1, T)


def _save_wav(audio: torch.Tensor, path: Path, sample_rate: int = TARGET_SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = audio.detach().cpu().float()
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    elif wav.dim() > 2:
        wav = wav.squeeze(0)
    wav = wav.clamp(-1.0, 1.0)
    torchaudio.save(str(path), wav, sample_rate)
    duration = wav.size(-1) / sample_rate
    print(f"  saved: {path}  ({duration:.2f}s)")


# ---------------------------------------------------------------------------
# ONNX style extraction
# ---------------------------------------------------------------------------

class _OnnxSession:
    """Calls an ONNX model with a single float32 input tensor."""

    def __init__(self, path: str) -> None:
        self.session = ort.InferenceSession(
            path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def run(self, x: torch.Tensor) -> torch.Tensor:
        out = self.session.run(
            None, {self.input_name: x.float().numpy()}
        )[0]
        return torch.from_numpy(out)


def extract_style_onnx(
    audio: torch.Tensor,
    onnx_dir: Path,
    crop_len: int = CROP_LEN,
    single_crop: bool = False,
) -> Style:
    """Extract TTL and DP style embeddings using ONNX runtime sessions."""
    enc_sess = _OnnxSession(str(onnx_dir / "speech_encoder.onnx"))
    ttl_sess = _OnnxSession(str(onnx_dir / "ttl_style_encoder.onnx"))
    dp_sess  = _OnnxSession(str(onnx_dir / "dp_style_encoder.onnx"))

    preprocessor = SpeechPreprocessor(sample_rate=TARGET_SAMPLE_RATE)
    compressor   = TemporalLatentCompressor(input_dim=24, output_dim=144)

    with torch.no_grad():
        mel        = preprocessor(audio)                    # (1, 228, T_spect)
        latent     = enc_sess.run(mel)                      # (1, 24,  T_spect)
        compressed, _ = compressor.compress(latent)         # (1, 144, T_lat)

    # DP style — full compressed latent
    stl_dp = dp_sess.run(compressed)                        # (1, 8, 16)

    # TTL style
    T_lat = compressed.size(-1)
    if T_lat < crop_len:
        chunk = F.pad(compressed, (0, crop_len - T_lat))
        stl_ttl = ttl_sess.run(chunk)
    elif single_crop:
        stl_ttl = ttl_sess.run(compressed[:, :, :crop_len])
    else:
        chunks = []
        for start in range(0, T_lat - crop_len + 1, crop_len):
            chunk = compressed[:, :, start : start + crop_len]
            chunks.append(ttl_sess.run(chunk))              # (1, 50, 256)
        stl_ttl = torch.stack(chunks, dim=0).mean(dim=0)

    return Style(ttl_enc=stl_ttl, dur_prd=stl_dp)


# ---------------------------------------------------------------------------
# PT style extraction
# ---------------------------------------------------------------------------

def extract_style_pt(
    audio: torch.Tensor,
    pt_dir: Path,
    crop_len: int = CROP_LEN,
    single_crop: bool = False,
    ttl_encoder_pt: Path | None = None,
    dp_encoder_pt: Path | None = None,
) -> Style:
    """Extract TTL and DP style embeddings using PyTorch PT modules."""
    speech_encoder = torch.load(
        str(pt_dir / "speech-encoder.pt"), weights_only=False, map_location="cpu"
    )
    if hasattr(speech_encoder, "_orig_mod"):
        speech_encoder = speech_encoder._orig_mod
    speech_encoder.eval()

    ttl_path = str(ttl_encoder_pt) if ttl_encoder_pt else str(pt_dir / "ttl-style-encoder.pt")
    dp_path  = str(dp_encoder_pt)  if dp_encoder_pt  else str(pt_dir / "dp-style-encoder.pt")

    generator = SpeechGenerator(lat_crop_len=crop_len)
    generator.load_style_encoders(ttl_path, dp_path)
    generator.eval()

    return generator.encode_voice_style(
        audio, speech_encoder=speech_encoder, sample_rate=TARGET_SAMPLE_RATE,
        ttl_single_crop=single_crop,
    )


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(
    generator: SpeechGenerator,
    decoder: SpeechDecoder,
    txt_ids: torch.Tensor,
    txt_msk: torch.Tensor,
    style: Style,
    n_steps: int,
    speed: float,
    label: str,
    seed: int = 42,
) -> torch.Tensor:
    generator.eval()
    decoder.eval()
    noise_gen = torch.Generator()
    noise_gen.manual_seed(seed)
    t0 = time.perf_counter()
    with torch.no_grad():
        audio, duration = generator.predict(
            txt_ids=txt_ids,
            txt_msk=txt_msk,
            ttl_enc_stl_emb=style.ttl_enc,
            dur_prd_stl_emb=style.dur_prd,
            n_steps=n_steps,
            speed=speed,
            speech_decoder=decoder,
            noise_generator=noise_gen,
        )
    elapsed = time.perf_counter() - t0
    pred_dur = duration.item() if duration.numel() == 1 else duration[0].item()
    print(f"  [{label}] predicted duration: {pred_dur:.3f}s  |  wall time: {elapsed:.2f}s")
    return audio


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clone voice from reference audio and run TTS inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--reference",   type=Path, required=True,
                        help="Reference audio file to clone")
    parser.add_argument("--onnx-dir",    type=Path, default=Path("assets/onnx"))
    parser.add_argument("--pt-dir",      type=Path, default=Path("assets/pt"))
    parser.add_argument("--output-dir",  type=Path, default=Path("/tmp/voice_clone_test"))
    parser.add_argument("--text",
                        default="Hello, this is a test of the SupertonicTTS voice synthesis system.")
    parser.add_argument("--lang",        default="en")
    parser.add_argument("--n-steps",     type=int,   default=10)
    parser.add_argument("--speed",       type=float, default=1.0)
    parser.add_argument("--skip-onnx",    action="store_true")
    parser.add_argument("--skip-pt",      action="store_true")
    parser.add_argument(
        "--single-crop", action="store_true",
        help="Use only the first crop_len-frame segment for the TTL style embedding "
             "instead of averaging all segments (default: average)",
    )
    parser.add_argument("--ttl-encoder-pt", type=Path, default=None,
                        help="Override path to TTL style encoder .pt (default: pt-dir/ttl-style-encoder.pt)")
    parser.add_argument("--dp-encoder-pt",  type=Path, default=None,
                        help="Override path to DP  style encoder .pt (default: pt-dir/dp-style-encoder.pt)")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ audio
    print(f"Reference : {args.reference}")
    audio = load_audio(args.reference, TARGET_SAMPLE_RATE)
    print(f"  loaded  : {audio.shape}  ({audio.size(-1)/TARGET_SAMPLE_RATE:.2f}s @ {TARGET_SAMPLE_RATE} Hz)")

    # ------------------------------------------------------------------ text
    print(f"\nText  : {args.text!r}")
    vectorizer = TextVectorizer()
    txt_ids, txt_msk = vectorizer.tokenize([args.text], lang_seq=args.lang)
    print(f"Tokens: {txt_ids.shape}")

    # ================================================================ ONNX path
    style_onnx = style_pt = None

    ttl_mode = "single crop" if args.single_crop else "average"
    print(f"\nTTL style mode: {ttl_mode}")

    if not args.skip_onnx:
        print("\n" + "=" * 60)
        print("ONNX — style extraction")
        print("=" * 60)
        t0 = time.perf_counter()
        style_onnx = extract_style_onnx(audio, args.onnx_dir, single_crop=args.single_crop)
        print(f"  ttl_enc : {style_onnx.ttl_enc.shape}  ({time.perf_counter()-t0:.2f}s)")
        print(f"  dur_prd : {style_onnx.dur_prd.shape}")

        print("\nONNX — TTS inference")
        gen = SpeechGenerator()
        gen.load_from_onnx(str(args.onnx_dir))
        dec = SpeechDecoder.load_from_onnx(str(args.onnx_dir / "vocoder.onnx"))
        audio_onnx = run_inference(gen, dec, txt_ids, txt_msk, style_onnx,
                                   args.n_steps, args.speed, "ONNX")
        _save_wav(audio_onnx, args.output_dir / "onnx_cloned.wav")

    # ================================================================== PT path
    if not args.skip_pt:
        print("\n" + "=" * 60)
        print("PT — style extraction")
        print("=" * 60)
        t0 = time.perf_counter()
        style_pt = extract_style_pt(
            audio, args.pt_dir, single_crop=args.single_crop,
            ttl_encoder_pt=args.ttl_encoder_pt, dp_encoder_pt=args.dp_encoder_pt,
        )
        print(f"  ttl_enc : {style_pt.ttl_enc.shape}  ({time.perf_counter()-t0:.2f}s)")
        print(f"  dur_prd : {style_pt.dur_prd.shape}")

        print("\nPT — TTS inference")
        gen = SpeechGenerator()
        gen.load_from_pt(str(args.pt_dir))
        dec = SpeechDecoder.load(str(args.pt_dir / "vocoder.pt"))
        audio_pt = run_inference(gen, dec, txt_ids, txt_msk, style_pt,
                                 args.n_steps, args.speed, "PT")
        _save_wav(audio_pt, args.output_dir / "pt_cloned.wav")

    # ============================================================ compare styles
    if style_onnx is not None and style_pt is not None:
        print("\n" + "=" * 60)
        print("Comparing ONNX vs PT style embeddings")
        print("=" * 60)
        for name, a, b in [
            ("ttl_enc", style_onnx.ttl_enc, style_pt.ttl_enc),
            ("dur_prd", style_onnx.dur_prd, style_pt.dur_prd),
        ]:
            diff = (a.float() - b.float()).abs()
            print(f"  {name}: max={diff.max():.6f}  mean={diff.mean():.6f}")

    print(f"\nOutputs in: {args.output_dir}")


if __name__ == "__main__":
    main()
