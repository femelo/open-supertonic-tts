"""``supertonic-tts`` command line: synthesize speech and clone voices.

    supertonic-tts synthesize "Hello there!" --voice F1 --output hello.wav
    supertonic-tts clone speaker.wav --output speaker.json
    supertonic-tts clone speaker.wav --refine-steps 150 --output speaker.json   # closer voice, GPU
    supertonic-tts synthesize "Now in your voice." --voice speaker.json --output me.wav
    supertonic-tts synthesize "Bonjour !" --lang fr --reference speaker.wav --output fr.wav
    supertonic-tts voices

Weights are downloaded from the Hugging Face Hub on first use (``--backend pt``
or ``onnx``), or read from a local directory with ``--model-dir``.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path


def _add_model_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("model")
    g.add_argument("--backend", choices=("pt", "onnx"), default=None,
                   help="pt: PyTorch weights; onnx: official ONNX graphs loaded into PyTorch "
                        "(default: whichever the repository or directory holds)")
    g.add_argument("--repo-id", default=None,
                   help="Hub repository, downloaded automatically (default: fdemelo/open-supertonic2-pytorch, "
                        "or Supertone/supertonic-2 with --backend onnx)")
    g.add_argument("--model-dir", type=Path, default=None, help="Local directory instead of the Hub")
    g.add_argument("--device", default="cuda" if _cuda() else "cpu")


def _cuda() -> bool:
    import torch
    return torch.cuda.is_available()


def _load(args: argparse.Namespace, voice_cloning: bool):
    from open_supertonic_tts.pipeline import OpenSupertonicTTS
    src = args.model_dir if args.model_dir is not None else args.repo_id
    return OpenSupertonicTTS.from_pretrained(src, backend=args.backend, voice_cloning=voice_cloning,
                                         device=args.device)


def cmd_synthesize(args: argparse.Namespace) -> None:
    tts = _load(args, voice_cloning=args.reference is not None)
    voice = (tts.clone_voice(args.reference, refine_steps=args.refine_steps, refine_method=args.refine_method,
                             lang=args.lang)
             if args.reference is not None else args.voice)
    t0 = time.perf_counter()
    wav = tts.synthesize(args.text, voice=voice, lang=args.lang, n_steps=args.n_steps,
                         speed=args.speed, seed=args.seed)
    dt = time.perf_counter() - t0
    tts.save_wav(wav, args.output)
    sec = wav.numel() / tts.sample_rate
    print(f"{args.output}: {sec:.2f} s of audio in {dt:.2f} s (RTF {dt / max(sec, 1e-6):.3f})")


def cmd_clone(args: argparse.Namespace) -> None:
    tts = _load(args, voice_cloning=True)
    style = tts.clone_voice(args.reference, single_crop=args.single_crop, refine_steps=args.refine_steps,
                            refine_method=args.refine_method, lang=args.lang, verbose=args.refine_steps > 0)
    out = args.output or args.reference.with_suffix(".json")
    style.save(out, source_file=str(args.reference), sample_rate=tts.sample_rate)
    print(f"{out}: style_ttl {tuple(style.ttl_enc.shape)}, style_dp {tuple(style.dur_prd.shape)}")


def cmd_voices(args: argparse.Namespace) -> None:
    tts = _load(args, voice_cloning=False)
    print(" ".join(tts.voices))


def main() -> None:
    ap = argparse.ArgumentParser(prog="supertonic-tts", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    s = sub.add_parser("synthesize", help="text → speech")
    s.add_argument("text")
    s.add_argument("--voice", default="F1", help="preset (F1–F5, M1–M5) or voice-style JSON")
    s.add_argument("--reference", type=Path, default=None,
                   help="clone the voice of this recording instead of --voice")
    s.add_argument("--refine-steps", type=int, default=0,
                   help="with --reference: fit the cloned style to the recording (150 ≈ 45 s on a GPU)")
    s.add_argument("--refine-method", default="guided", choices=("guided", "tokens"),
                   help="guided: search the style space around the encoders' style (default); tokens: free token fit")
    s.add_argument("--lang", default="en", choices=("en", "ko", "es", "pt", "fr"))
    s.add_argument("--n-steps", type=int, default=10, help="flow-matching steps (2 = fastest)")
    s.add_argument("--speed", type=float, default=1.0)
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--output", "-o", type=Path, default=Path("output.wav"))
    _add_model_args(s)
    s.set_defaults(func=cmd_synthesize)

    c = sub.add_parser("clone", help="reference recording → voice-style JSON")
    c.add_argument("reference", type=Path)
    c.add_argument("--output", "-o", type=Path, default=None, help="default: <reference>.json")
    c.add_argument("--single-crop", action="store_true",
                   help="use only the first 9 s instead of averaging chunks of longer references")
    c.add_argument("--refine-steps", type=int, default=0,
                   help="fit the style to the recording after encoding (150 ≈ 45 s on a GPU; much closer voice)")
    c.add_argument("--refine-method", default="guided", choices=("guided", "tokens"),
                   help="guided: search the style space around the encoders' style (default); tokens: free token fit")
    c.add_argument("--lang", default="en", choices=("en", "ko", "es", "pt", "fr"),
                   help="language of the reference, for the refinement sentences")
    _add_model_args(c)
    c.set_defaults(func=cmd_clone)

    v = sub.add_parser("voices", help="list the preset voices")
    _add_model_args(v)
    v.set_defaults(func=cmd_voices)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
