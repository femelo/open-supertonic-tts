#!/usr/bin/env python3
"""Repair speaker and language labels in existing dataset manifests.

Fixes, without touching any audio, spectrogram or latent file:

* ``speaker`` missing for corpora preprocessed one speaker at a time
  (LibriTTS incl. the repair set, Hi-Fi TTS, the OpenSLR crowd-sourced sets,
  JSUT) — recovered from the file path.
* ``speaker_id`` numbered per preprocessing run, so the same integer meant
  different people in different corpora — replaced by one global id per
  ``"<corpus>/<speaker>"`` key, shared by every manifest.
* ``lang`` of JSUT, written as "en" by the audio-only loader — set to "ja".
* adds a ``corpus`` field.

Rules live in :mod:`supertonic_tts.data.speakers`.  The speaker index is
built over all given manifests and written to ``speakers.json`` so later
manifests can reuse the same ids.  Originals are copied first to
``<root>/manifest_backup-<YYYYMMDD>/`` under their relative paths
(``--no-backup`` to skip).

Usage
-----
python scripts/fix_speakers_and_langs.py --root /home/flavio/working/tts_datasets --dry-run
python scripts/fix_speakers_and_langs.py --root /home/flavio/working/tts_datasets
"""
from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from supertonic_tts.data.speakers import build_speaker_index, label_entry, speaker_key

_LOG = logging.getLogger("fix_speakers_and_langs")

# Manifests under --root rewritten by default (globs, relative to root)
DEFAULT_MANIFESTS = [
    "dataset.jsonl",
    "train.jsonl",
    "val.jsonl",
    "val_*.jsonl",
    "speaker_diverse_dataset.jsonl",
    "speaker_diverse_latents/latents_dataset.jsonl",
    "precomputed_latents/latents_dataset.jsonl",
    "precomputed_latents/latents_dataset_with_speaker_ids.jsonl",
    "processed/*/*/dataset.jsonl",
]


def _iter(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def discover(root: Path, patterns: list[str]) -> list[Path]:
    found: list[Path] = []
    for pat in patterns:
        found.extend(sorted(root.glob(pat)))
    seen: set[Path] = set()
    return [p for p in found if not (p in seen or seen.add(p))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="tts_datasets directory")
    ap.add_argument("manifests", nargs="*", type=Path,
                    help="Manifests to fix (default: the standard set under --root)")
    ap.add_argument("--index", type=Path, default=None,
                    help="Speaker index JSON (default: <root>/speakers.json)")
    ap.add_argument("--dry-run", action="store_true", help="Report changes without writing")
    ap.add_argument("--no-backup", action="store_true", help="Do not keep copies of the originals")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    manifests = args.manifests or discover(args.root, DEFAULT_MANIFESTS)
    index_path = args.index or args.root / "speakers.json"
    _LOG.info("%d manifests", len(manifests))

    # ── Pass 1: global speaker index over every manifest ─────────────────────
    counts: Counter[str] = Counter()
    langs: dict[str, Counter[str]] = defaultdict(Counter)
    master = args.root / "dataset.jsonl"
    index_source = [master] if master in manifests else manifests
    for path in index_source:
        for e in map(label_entry, _iter(path)):
            k = speaker_key(e)
            if k is not None:
                counts[k] += 1
                langs[k][e.get("lang")] += 1
    index = build_speaker_index({"corpus": k.split("/", 1)[0], "speaker": k.split("/", 1)[1]} for k in counts)
    _LOG.info("speaker index: %d speakers from %s", len(index),
              ", ".join(p.name for p in index_source))

    # ── Pass 2: rewrite ───────────────────────────────────────────────────────
    backup_dir = args.root / f"manifest_backup-{datetime.date.today():%Y%m%d}"
    for path in manifests:
        n = filled = relang = reid = unknown = 0
        tmp = path.with_suffix(path.suffix + ".tmp")
        out = None if args.dry_run else open(tmp, "w", encoding="utf-8")
        try:
            for e in _iter(path):
                n += 1
                fixed = label_entry(e)
                if fixed.get("speaker") and not e.get("speaker"):
                    filled += 1
                if fixed.get("lang") != e.get("lang"):
                    relang += 1
                k = speaker_key(fixed)
                if k is not None:
                    if k not in index:
                        unknown += 1  # not in the master manifest: keep old id
                    else:
                        fixed["speaker_id"] = index[k]
                if fixed.get("speaker_id") != e.get("speaker_id"):
                    reid += 1
                if out is not None:
                    out.write(json.dumps(fixed, ensure_ascii=False) + "\n")
        finally:
            if out is not None:
                out.close()
        _LOG.info("%-70s %8d entries | speaker filled %7d | speaker_id changed %7d | lang fixed %5d%s",
                  str(path.relative_to(args.root)) if path.is_relative_to(args.root) else str(path),
                  n, filled, reid, relang, f" | NOT IN INDEX {unknown}" if unknown else "")
        if args.dry_run:
            continue
        if not args.no_backup:
            rel = path.resolve().relative_to(args.root.resolve()) if path.resolve().is_relative_to(args.root.resolve()) else Path(path.name)
            dest = backup_dir / rel
            if not dest.exists():  # never overwrite an earlier backup of the original
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
        os.replace(tmp, path)

    if not args.dry_run:
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(
                {k: {"speaker_id": i, "n_utts": counts[k],
                     "lang": langs[k].most_common(1)[0][0]} for k, i in index.items()},
                f, ensure_ascii=False, indent=1,
            )
        _LOG.info("wrote %s", index_path)


if __name__ == "__main__":
    main()
