#!/usr/bin/env python3
"""Build the held-out speaker set for evaluating style encoders.

Picks speakers (deterministically, by seed) from a latent manifest with
global speaker labels (prepare_encoder_data.py), and for each one a
reference utterance (3–10 s, transcribed) and a second utterance for SIM-o.
Groups:

  seen_en    LibriTTS, VCTK — in the frozen TTS's training data (per the
             paper), so results here are optimistic
  unseen_en  OpenSLR UK/Irish dialects (slr83), Nigerian English (slr70)
  es, fr     OpenSLR Spanish sets, Att-HACK French
  external   clips given with --external (e.g. JFK); synthesized in English
             when their language is not supported by the tokenizer

Writes to --output-dir:
  eval_manifest.jsonl      one item per speaker / external clip
  heldout_speakers.json    speakers to exclude from style-encoder training
                           (train_style_encoders --exclude-speakers)
  external/                processed external clips (audio, spectrogram, latent)

Usage
-----
python -m open_supertonic_tts.training.build_style_eval_set \\
    --manifest   data/latents.jsonl \\
    --base-dir   . \\
    --encoder    pt/speech-encoder.pt \\
    --output-dir data/style_eval \\
    --external jfk=/path/to/jfk.wav:en --external dii=/path/to/dii.wav:kab
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from collections import defaultdict
from pathlib import Path

import torch

_LOG = logging.getLogger("build_style_eval_set")

# (group, corpora, lang, n_speakers) — corpora sampled round-robin
QUOTAS = [
    ("seen_en", ["libriTTS"], "en", 20),
    ("seen_en", ["vctk"], "en", 8),
    ("unseen_en", ["slr83"], "en", 10),
    ("unseen_en", ["slr70"], "en", 4),
    ("es", ["slr61", "slr71", "slr72", "slr73", "slr75"], "es", 6),
    ("fr", ["att_hack"], "fr", 3),
]
TOKENIZER_LANGS = {"en", "es", "fr", "pt", "ko"}
MIN_SEC, MAX_SEC = 3.0, 10.0


def _abs(p: str, base: Path) -> str:
    return p if Path(p).is_absolute() else str(base / p)


def pick_speakers(entries: list[dict], seed: int) -> list[dict]:
    from open_supertonic_tts.data.speakers import speaker_key

    rng = random.Random(seed)
    utts: dict[str, list[dict]] = defaultdict(list)
    for e in entries:
        if e.get("text") and MIN_SEC <= e.get("duration", 0) <= MAX_SEC:
            utts[speaker_key(e)].append(e)

    items = []
    for group, corpora, lang, n in QUOTAS:
        pools = {
            c: sorted(k for k, v in utts.items()
                      if k and k.split("/", 1)[0] == c and len(v) >= 2 and v[0]["lang"] == lang)
            for c in corpora
        }
        for c in pools:
            rng.shuffle(pools[c])
        chosen: list[str] = []
        while len(chosen) < n and any(pools.values()):
            for c in corpora:  # round-robin over corpora
                if pools[c] and len(chosen) < n:
                    chosen.append(pools[c].pop())
        if len(chosen) < n:
            _LOG.warning("%s/%s: only %d speakers available (wanted %d)", group, corpora, len(chosen), n)
        for key in chosen:
            us = sorted(utts[key], key=lambda e: e["audio_path"])
            long = [u for u in us if u["duration"] >= 5.0] or us
            ref = rng.choice(long)
            ref2 = rng.choice([u for u in us if u is not ref])
            items.append({
                "id": key.replace("/", "-"), "group": group, "speaker": key,
                "lang": lang, "synth_lang": lang,
                "ref": {k: ref[k] for k in ("audio_path", "spect_path", "text", "duration")},
                "ref2": {"audio_path": ref2["audio_path"]},
            })
    return items


def encode_references(items: list[dict], out_dir: Path, encoder_path: str, device: str) -> None:
    """Encode each dataset reference from its CURRENT spectrogram.

    Stored latents can be stale: audio caches were re-normalized in place
    after latents were precomputed (about 16% of precomputed_latents differ
    from their spectrogram), so latents are never reused here.
    """
    from open_supertonic_tts.models.modules.text_to_latent_encoding.temporal_compressor import (
        TemporalLatentCompressor,
    )
    from open_supertonic_tts.training.train_style_encoders import _load_speech_encoder

    lat_dir = out_dir / "latents"
    lat_dir.mkdir(parents=True, exist_ok=True)
    enc = _load_speech_encoder(encoder_path).to(device).eval()
    comp = TemporalLatentCompressor(input_dim=24, output_dim=144)
    with torch.no_grad():
        for it in items:
            spec = torch.load(it["ref"].pop("spect_path"), weights_only=True).float()[None].to(device)
            lat, _ = comp.compress(enc(spec))
            path = lat_dir / f"{it['id']}.lat.pt"
            torch.save(lat[0].cpu(), path)
            it["ref"]["latent_path"] = str(path)


def process_external(name: str, path: Path, lang: str, out_dir: Path, encoder_path: str,
                     device: str, transcriber) -> dict:
    from open_supertonic_tts.audio import cache_norm_audio
    from open_supertonic_tts.audio.vad import SileroVoiceActivityDetector
    from open_supertonic_tts.models.modules.text_to_latent_encoding.temporal_compressor import (
        TemporalLatentCompressor,
    )
    from open_supertonic_tts.training.train_style_encoders import _load_speech_encoder

    cache = out_dir / "external" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    audio_p, spec_p = cache_norm_audio(path, cache, SileroVoiceActivityDetector.load())
    enc = _load_speech_encoder(encoder_path).to(device).eval()
    with torch.no_grad():
        spec = torch.load(spec_p, weights_only=True).float()[None].to(device)
        comp, _ = TemporalLatentCompressor(input_dim=24, output_dim=144).compress(enc(spec))
    lat_p = cache / f"{name}.lat.pt"
    torch.save(comp[0].cpu(), lat_p)
    audio = torch.load(audio_p, weights_only=True)
    seconds = audio.numel() / 44100

    text = None
    if lang in TOKENIZER_LANGS and transcriber is not None:
        from open_supertonic_tts.training.eval_style import to_16k
        text = transcriber([to_16k(audio)], lang)[0].lower()
        _LOG.info("%s transcript: %s", name, text)
    return {
        "id": f"external-{name}", "group": "external", "speaker": f"external/{name}",
        "lang": lang, "synth_lang": lang if lang in TOKENIZER_LANGS else "en",
        "ref": {"audio_path": str(audio_p), "latent_path": str(lat_p), "text": text,
                "duration": seconds, "source": str(path)},
        "ref2": None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--base-dir", type=Path, required=True, help="Root that relative paths resolve against")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--encoder", default="pt/speech-encoder.pt",
                    help="Speech encoder for external clips")
    ap.add_argument("--external", action="append", default=[], metavar="NAME=PATH:LANG")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    entries = [json.loads(l) for l in open(args.manifest, encoding="utf-8")]
    items = pick_speakers(entries, args.seed)
    for it in items:
        for k in ("audio_path", "spect_path"):
            it["ref"][k] = _abs(it["ref"][k], args.base_dir)
        it["ref2"]["audio_path"] = _abs(it["ref2"]["audio_path"], args.base_dir)
    encode_references(items, args.output_dir, args.encoder, args.device)

    if args.external:
        from open_supertonic_tts.training.eval_style import Transcriber
        transcriber = Transcriber(device=args.device)
        for spec in args.external:
            name, _, rest = spec.partition("=")
            path, _, lang = rest.rpartition(":")
            items.append(process_external(name, Path(path), lang, args.output_dir,
                                          args.encoder, args.device, transcriber))

    with open(args.output_dir / "eval_manifest.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    held = sorted(it["speaker"] for it in items if it["group"] != "external")
    (args.output_dir / "heldout_speakers.json").write_text(json.dumps({
        "speakers": held,
        "note": "Exclude from style-encoder training: train_style_encoders --exclude-speakers",
        "seed": args.seed, "manifest": str(args.manifest),
    }, indent=1), encoding="utf-8")

    counts = defaultdict(int)
    for it in items:
        counts[it["group"]] += 1
    _LOG.info("%d items %s; %d held-out speakers → %s",
              len(items), dict(counts), len(held), args.output_dir)


if __name__ == "__main__":
    main()
