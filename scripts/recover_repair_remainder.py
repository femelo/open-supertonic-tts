#!/usr/bin/env python3
"""Re-run the preprocessor on libriTTS_repair staging to recover utterances that failed
due to corrupt (zero-byte) .pt cache files, then append only new entries to the main
dataset.jsonl and train.jsonl (no duplicates)."""
from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

_LOG = logging.getLogger(__name__)

DATASET_DIR   = Path("/home/flavio/working/tts_datasets")
STAGING_DIR   = DATASET_DIR / "staging"   / "libriTTS_repair"
OUT_DIR       = DATASET_DIR / "processed" / "libriTTS_repair" / "0"
SAMPLE_RATE   = 44_100
MAX_WORKERS   = 12


def existing_wave_paths(jsonl: Path) -> set[str]:
    paths: set[str] = set()
    with open(jsonl) as f:
        for line in f:
            e = json.loads(line)
            p = e.get("input_wave_path") or e.get("wave_path") or ""
            if p:
                paths.add(str(p))
    return paths


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cmd = [
        sys.executable, "-m", "supertonic_tts.preprocess",
        "--input-dir",      str(STAGING_DIR),
        "--output-dir",     str(OUT_DIR),
        "--language",       "en",
        "--sample-rate",    str(SAMPLE_RATE),
        "--dataset-format", "ljspeech",
        "--max-workers",    str(MAX_WORKERS),
        "--text-casing",    "lower",
    ]
    _LOG.info("Running preprocessor: %s", " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        _LOG.error("Preprocessor failed (exit %d)", result.returncode)
        sys.exit(1)

    new_jsonl = OUT_DIR / "dataset.jsonl"
    if not new_jsonl.exists():
        _LOG.error("No dataset.jsonl produced")
        sys.exit(1)

    new_lines = [l for l in new_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    _LOG.info("Preprocessor produced %d total entries", len(new_lines))

    for target in [DATASET_DIR / "dataset.jsonl", DATASET_DIR / "train.jsonl"]:
        if not target.exists():
            continue
        existing = existing_wave_paths(target)
        added = 0
        with open(target, "a", encoding="utf-8") as f:
            for line in new_lines:
                e = json.loads(line)
                p = str(e.get("input_wave_path") or e.get("wave_path") or "")
                if p and p not in existing:
                    f.write(line + "\n")
                    added += 1
        _LOG.info("  Appended %d new entries to %s", added, target.name)

    _LOG.info("Done.")


if __name__ == "__main__":
    main()
