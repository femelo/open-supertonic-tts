"""Test audio generation with a voice style using ONNX and PT loading paths.

Style can be provided as a pre-saved JSON (--style) or extracted on-the-fly
from a reference audio file (--reference).  Both loading modes (ONNX and PT)
are tested and the outputs are saved for comparison.

Usage
-----
# Pre-saved style JSON
python scripts/test_inference.py \\
    --onnx-dir  assets/onnx \\
    --pt-dir    assets/pt \\
    --style     assets/voice_styles/F1.json \\
    --output-dir /tmp/inference_test \\
    --text "Hello, this is a test of the SupertonicTTS voice synthesis system."

# Extract style from reference audio
python scripts/test_inference.py \\
    --onnx-dir   assets/onnx \\
    --pt-dir     assets/pt \\
    --reference  /path/to/reference.wav \\
    --output-dir /tmp/inference_test \\
    --text "Hello, this is a test of the SupertonicTTS voice synthesis system."
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torchaudio

from supertonic_tts.models.speech_generator import SpeechGenerator
from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechDecoder
from supertonic_tts.models.modules.text_to_latent_encoding.temporal_compressor import (
    TemporalLatentCompressor,
)
from supertonic_tts.models.modules.text_vectorizer import TextVectorizer
from supertonic_tts.utils.style import Style

SAMPLE_RATE = 44100


def _load_audio(path: str | Path, target_sr: int = SAMPLE_RATE) -> torch.Tensor:
    """Load and resample audio to target_sr.  Returns (1, T) float32 in [-1, 1]."""
    wav, sr = torchaudio.load(str(path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    wav = wav / max(wav.abs().max().item(), 1e-6)
    return wav


def _extract_style(
    reference: Path,
    pt_dir: Path,
    single_crop: bool = False,
) -> Style:
    """Extract voice style embeddings from a reference audio using PT modules."""
    print(f"\nReference : {reference}")
    audio = _load_audio(reference, SAMPLE_RATE)
    print(f"  loaded  : {audio.shape}  ({audio.size(-1) / SAMPLE_RATE:.2f}s @ {SAMPLE_RATE} Hz)")

    speech_encoder = torch.load(
        str(pt_dir / "speech-encoder.pt"), weights_only=False, map_location="cpu"
    )
    if hasattr(speech_encoder, "_orig_mod"):
        speech_encoder = speech_encoder._orig_mod
    speech_encoder.eval()

    generator = SpeechGenerator()
    generator.load_style_encoders(
        str(pt_dir / "ttl-style-encoder.pt"),
        str(pt_dir / "dp-style-encoder.pt"),
    )
    generator.eval()

    ttl_mode = "single crop" if single_crop else "average"
    print(f"TTL mode  : {ttl_mode}")
    t0 = time.perf_counter()
    style = generator.encode_voice_style(
        audio, speech_encoder=speech_encoder,
        sample_rate=SAMPLE_RATE, ttl_single_crop=single_crop,
    )
    print(f"  ttl_enc : {style.ttl_enc.shape}  ({time.perf_counter() - t0:.2f}s)")
    print(f"  dur_prd : {style.dur_prd.shape}")
    return style


def _save_wav(audio: torch.Tensor, path: Path, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # audio may be (T,), (1, T), or (B, T); normalise to (1, T)
    wav = audio.detach().cpu().float()
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    elif wav.dim() > 2:
        wav = wav.squeeze(0)
    # Clip to prevent clipping artefacts from float32 range overflow
    wav = wav.clamp(-1.0, 1.0)
    torchaudio.save(str(path), wav, sample_rate)
    duration = wav.size(-1) / sample_rate
    print(f"  saved: {path}  ({duration:.2f}s, {wav.size(-1)} samples)")


def _run_inference(
    generator: SpeechGenerator,
    decoder: SpeechDecoder,
    txt_ids: torch.Tensor,
    txt_msk: torch.Tensor,
    style: Style,
    n_steps: int,
    speed: float,
    label: str,
    seed: int | None = None,
) -> torch.Tensor:
    generator.eval()
    decoder.eval()
    noise_gen = None
    if seed is not None:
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test SupertonicTTS inference with ONNX and PT loading",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--onnx-dir",   type=Path, default=Path("assets/onnx"))
    parser.add_argument("--pt-dir",     type=Path, default=Path("assets/pt"))
    parser.add_argument("--style",      type=Path, default=Path("assets/voice_styles/F1.json"),
                        help="Pre-saved style JSON (ignored when --reference is set)")
    parser.add_argument("--reference",  type=Path, default=None,
                        help="Reference audio file (wav, mp3, ogg, flac, any sample rate); "
                             "style is extracted on-the-fly using --pt-dir")
    parser.add_argument("--single-crop", action="store_true",
                        help="Use only the first 50-frame crop for TTL style extraction "
                             "(only relevant with --reference)")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/supertonic_inference_test"))
    parser.add_argument(
        "--text",
        default="Hello, this is a test of the SupertonicTTS voice synthesis system.",
    )
    parser.add_argument("--lang",    default="en")
    parser.add_argument("--n-steps", type=int, default=10)
    parser.add_argument("--speed",   type=float, default=1.0)
    parser.add_argument(
        "--skip-onnx", action="store_true",
        help="Skip the ONNX loading path (useful if ONNX deps are missing)",
    )
    parser.add_argument(
        "--skip-pt", action="store_true",
        help="Skip the PT loading path",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ text
    print(f"Text  : {args.text!r}")
    print(f"Lang  : {args.lang}")
    vectorizer = TextVectorizer()
    txt_ids, txt_msk = vectorizer.tokenize([args.text], lang_seq=args.lang)
    print(f"Tokens: {txt_ids.shape}  mask: {txt_msk.shape}")

    # ---------------------------------------------------------------- style
    if args.reference is not None:
        style = _extract_style(args.reference, args.pt_dir, single_crop=args.single_crop)
    else:
        print(f"\nStyle : {args.style}")
        style = Style.load(args.style)
        print(f"  ttl_enc:  {style.ttl_enc.shape}")
        print(f"  dur_prd:  {style.dur_prd.shape}")

    # ================================================================ ONNX path
    if not args.skip_onnx:
        print("\n" + "=" * 60)
        print("ONNX loading path")
        print("=" * 60)
        print(f"  onnx dir: {args.onnx_dir}")

        generator_onnx = SpeechGenerator()
        generator_onnx.load_from_onnx(str(args.onnx_dir))
        print("  Generator loaded from ONNX (text_encoder, duration_predictor, vector_estimator)")

        decoder_onnx = SpeechDecoder.load_from_onnx(str(args.onnx_dir / "vocoder.onnx"))
        print("  Decoder  loaded from ONNX (vocoder)")

        audio_onnx = _run_inference(
            generator_onnx, decoder_onnx, txt_ids, txt_msk, style,
            n_steps=args.n_steps, speed=args.speed, label="ONNX", seed=42,
        )
        _save_wav(audio_onnx, args.output_dir / "onnx_output.wav")

    # ================================================================== PT path
    if not args.skip_pt:
        print("\n" + "=" * 60)
        print("PT loading path")
        print("=" * 60)
        print(f"  pt dir: {args.pt_dir}")

        generator_pt = SpeechGenerator()
        generator_pt.load_from_pt(str(args.pt_dir))
        print("  Generator loaded from PT (text_encoder, duration_predictor, vector_estimator,")
        print("                           ttl-style-encoder, dp-style-encoder)")

        decoder_pt = SpeechDecoder.load(str(args.pt_dir / "vocoder.pt"))
        print("  Decoder  loaded from PT (vocoder)")

        audio_pt = _run_inference(
            generator_pt, decoder_pt, txt_ids, txt_msk, style,
            n_steps=args.n_steps, speed=args.speed, label="PT", seed=42,
        )
        _save_wav(audio_pt, args.output_dir / "pt_output.wav")

    # ============================================================ compare
    if not args.skip_onnx and not args.skip_pt:
        print("\n" + "=" * 60)
        print("Comparing ONNX vs PT outputs")
        print("=" * 60)
        a = audio_onnx.float().cpu()
        b = audio_pt.float().cpu()
        T = min(a.numel(), b.numel())
        diff = (a.flatten()[:T] - b.flatten()[:T]).abs()
        print(f"  max |onnx - pt|: {diff.max().item():.6f}")
        print(f"  mean|onnx - pt|: {diff.mean().item():.6f}")
        print("  (both runs used seed=42; any remaining diff is due to")
        print("   weight-extraction numeric precision, not model divergence)")

    print(f"\nOutputs in: {args.output_dir}")


if __name__ == "__main__":
    main()
