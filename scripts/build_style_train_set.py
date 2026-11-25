#!/usr/bin/env python3
"""Select the training utterances for style-encoder training.

From the master manifest (labels fixed by fix_speakers_and_langs.py) keep
utterances with text in a language the tokenizer supports (others would be
wrapped in language tags the frozen TTS never saw), drop the held-out
evaluation speakers, and sample at
most ``--cap`` utterances per speaker, so that speakers — not hours —
dominate: Hi-Fi TTS alone has 324k utterances from 10 speakers.

Writes ``selected.jsonl``.  Latents are then computed fresh from the current
spectrograms (stored latents can be stale after in-place cache
normalization):

    python scripts/precompute_latents.py --dataset <out>/selected.jsonl \\
        --encoder <speech-encoder.pt> --output-dir <out>/latents \\
        --manifest <out>/latents.jsonl --min-lat-frames 6

Usage
-----
python scripts/build_style_train_set.py \\
    --master  /home/flavio/working/tts_datasets/dataset.jsonl \\
    --exclude /home/flavio/working/tts_datasets/style_eval/heldout_speakers.json \\
    --output-dir /home/flavio/working/tts_datasets/style_train --cap 200
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path

from supertonic_tts.data.speakers import speaker_key
from supertonic_tts.models.modules.text_vectorizer import TextVectorizer

_LOG = logging.getLogger("build_style_train_set")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--master", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, required=True, help="heldout_speakers.json")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--cap", type=int, default=200, help="Max utterances per speaker")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    held = set(json.loads(args.exclude.read_text())["speakers"])
    by_spk: dict[str, list[dict]] = defaultdict(list)
    langs = set(TextVectorizer.AVAILABLE_LANGS)
    n_total = n_held = 0
    dropped_lang: Counter[str] = Counter()
    for line in open(args.master, encoding="utf-8"):
        e = json.loads(line)
        if not e.get("text"):
            continue
        n_total += 1
        if e.get("lang") not in langs:
            dropped_lang[e.get("lang")] += 1
            continue
        k = speaker_key(e)
        if k is None:
            continue
        if k in held:
            n_held += 1
            continue
        by_spk[k].append(e)

    rng = random.Random(args.seed)
    selected: list[dict] = []
    for k in sorted(by_spk):
        utts = sorted(by_spk[k], key=lambda e: e["audio_path"])
        rng.shuffle(utts)
        selected.extend(utts[: args.cap])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "selected.jsonl", "w", encoding="utf-8") as f:
        for e in selected:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    per_corpus = Counter(e.get("corpus") for e in selected)
    _LOG.info("%d transcribed utterances; dropped %d of held-out speakers and %d in "
              "unsupported languages %s", n_total, n_held, sum(dropped_lang.values()),
              dict(dropped_lang.most_common()))
    _LOG.info("selected %d utterances from %d speakers (cap %d): %s",
              len(selected), len(by_spk), args.cap, dict(per_corpus.most_common()))


if __name__ == "__main__":
    main()
