#!/usr/bin/env python3
"""Repair LibriTTS preprocessing errors in the dataset.

Root cause: normalized.txt files that start with a quote character (") cause the
ljspeech CSV reader to treat subsequent metadata.csv lines as a single quoted field,
concatenating them into one text entry.  This leaves 48k utterances unprocessed and
19k existing entries with garbage text.

Phase 1 – Strip leaked text from contaminated entries in all *.jsonl files.
Phase 2 – Recover the leaked utterances from the raw LibriTTS data, process them
          through supertonic-preprocess, and append to dataset.jsonl / train.jsonl.

Usage:
    python scripts/repair_libriTTS.py \\
        --dataset-dir /home/flavio/working/tts_datasets \\
        --raw-dir     /mnt/datasets/raw/libriTTS/extracted \\
        --max-workers 12
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

_LOG = logging.getLogger(__name__)
SAMPLE_RATE = 44_100
_SPLITS = ("train-clean-100", "train-clean-360", "train-other-500")


# ---------------------------------------------------------------------------
# Phase 1 helpers
# ---------------------------------------------------------------------------

def collect_leaked(dataset_jsonl: Path) -> dict[str, str]:
    """Return {utterance_id: raw_text_from_leak} for all leaked IDs in dataset.jsonl."""
    leaked: dict[str, str] = {}
    with open(dataset_jsonl) as f:
        for line in f:
            e = json.loads(line)
            if "libriTTS" not in (e.get("input_wave_path") or ""):
                continue
            text = e.get("text") or ""
            if "\n" not in text:
                continue
            for part in text.split("\n")[1:]:
                m = re.match(r"(\d+_\d+_\d+_\d+)\|(.*)", part.strip())
                if m:
                    uid, txt = m.group(1), m.group(2)
                    leaked.setdefault(uid, txt)
    return leaked


def strip_contamination(jsonl_files: list[Path], dry_run: bool) -> int:
    """Truncate text at the first \\n for all libriTTS entries. Returns count fixed."""
    total = 0
    for path in jsonl_files:
        if not path.exists():
            continue
        lines_out = []
        fixed = 0
        with open(path) as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                e = json.loads(line)
                text = e.get("text") or ""
                if "libriTTS" in (e.get("input_wave_path") or "") and "\n" in text:
                    e["text"] = text.split("\n")[0]
                    fixed += 1
                lines_out.append(json.dumps(e))
        _LOG.info("  %s: %d contaminated entries fixed", path.name, fixed)
        total += fixed
        if not dry_run and fixed:
            path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    return total


# ---------------------------------------------------------------------------
# Phase 2 helpers
# ---------------------------------------------------------------------------

def collect_existing_libritts_ids(dataset_jsonl: Path) -> set[str]:
    """Return the set of utterance IDs already present in dataset.jsonl for libriTTS."""
    ids: set[str] = set()
    with open(dataset_jsonl) as f:
        for line in f:
            e = json.loads(line)
            if "libriTTS" not in (e.get("input_wave_path") or ""):
                continue
            path = e.get("input_wave_path") or ""
            stem = Path(path).stem
            if stem:
                ids.add(stem)
    return ids


def build_wav_index(raw_extracted: Path) -> dict[str, Path]:
    """Index all WAV files under raw_extracted by stem for O(1) lookup."""
    _LOG.info("Building WAV index under %s …", raw_extracted)
    index: dict[str, Path] = {}
    for wav in raw_extracted.rglob("*.wav"):
        index[wav.stem] = wav
    _LOG.info("  Indexed %d WAVs", len(index))
    return index


def read_authoritative_text(utt_id: str, wav_path: Path) -> str:
    """Read the .normalized.txt next to the WAV and return its cleaned text."""
    txt = wav_path.with_name(utt_id + ".normalized.txt")
    if txt.exists():
        raw = txt.read_text(encoding="utf-8").strip()
        # Strip surrounding quotes that caused the original CSV parsing bug
        raw = raw.strip('"')
        return raw
    return ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset-dir", type=Path,
        default=Path("/home/flavio/working/tts_datasets"),
    )
    parser.add_argument(
        "--raw-dir", type=Path,
        default=Path("/mnt/datasets/raw/libriTTS/extracted"),
        help="Root of the extracted LibriTTS archives",
    )
    parser.add_argument("--max-workers", type=int, default=12)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Report what would be done without writing any files",
    )
    parser.add_argument(
        "--skip-phase1", action="store_true",
        help="Skip contamination stripping (already done); only recover leaked utterances",
    )
    parser.add_argument(
        "--skip-phase2", action="store_true",
        help="Only fix contamination; skip recovering leaked utterances",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    dataset_jsonl = args.dataset_dir / "dataset.jsonl"

    # ── Phase 1: strip contamination ─────────────────────────────────────────
    if args.skip_phase1:
        _LOG.info("=== Phase 1: skipped (already completed) ===")
    else:
        _LOG.info("=== Phase 1: collecting leaked IDs ===")
        leaked = collect_leaked(dataset_jsonl)
        _LOG.info("Found %d unique leaked utterance IDs", len(leaked))

        all_jsonl = [dataset_jsonl] + sorted(args.dataset_dir.glob("*.jsonl"))
        all_jsonl = list(dict.fromkeys(all_jsonl))  # deduplicate preserving order

        _LOG.info("=== Phase 1: stripping contamination from %d JSONL files ===", len(all_jsonl))
        total_fixed = strip_contamination(all_jsonl, args.dry_run)
        _LOG.info("Phase 1 done — %d entries fixed%s", total_fixed,
                  "  (dry-run, no files written)" if args.dry_run else "")

    if args.skip_phase2 or args.dry_run:
        return

    # ── Phase 2: recover missing utterances ──────────────────────────────────
    wav_index = build_wav_index(args.raw_dir)

    if args.skip_phase1:
        # Phase 1 already cleaned the dataset; diff raw WAVs against existing IDs
        _LOG.info("=== Phase 2: finding missing utterances by diff against existing dataset ===")
        existing_ids = collect_existing_libritts_ids(dataset_jsonl)
        _LOG.info("  Existing libriTTS IDs in dataset: %d", len(existing_ids))
        missing_ids = [uid for uid in wav_index if uid not in existing_ids]
        _LOG.info("  Raw WAVs not yet in dataset: %d", len(missing_ids))
    else:
        missing_ids = list(leaked.keys())

    _LOG.info("=== Phase 2: recovering %d utterances ===", len(missing_ids))

    # Collect (utt_id, wav_path, text) triples
    to_process: list[tuple[str, Path, str]] = []
    not_found: list[str] = []
    for utt_id in missing_ids:
        wav = wav_index.get(utt_id)
        if wav is None:
            not_found.append(utt_id)
            continue
        text = read_authoritative_text(utt_id, wav)
        if not text and not args.skip_phase1:
            text = leaked.get(utt_id, "")  # fall back to text from the leak
        if not text:
            continue
        to_process.append((utt_id, wav, text))

    _LOG.info("  To process: %d  (skipped—no text: %d)", len(to_process), len(missing_ids) - len(to_process) - len(not_found))
    if not_found[:5]:
        _LOG.warning("  First WAVs not found in index: %s", not_found[:5])

    if not to_process:
        _LOG.warning("No utterances to process — skipping Phase 2")
        return

    # Build staging directory (flat ljspeech layout)
    staging_dir = args.dataset_dir / "staging" / "libriTTS_repair"
    wavs_out = staging_dir / "wavs"
    wavs_out.mkdir(parents=True, exist_ok=True)

    _LOG.info("  Staging %d WAVs in %s …", len(to_process), staging_dir)
    with open(staging_dir / "metadata.csv", "w", encoding="utf-8") as mf:
        for utt_id, wav_src, text in to_process:
            dest = wavs_out / wav_src.name
            if not dest.exists():
                shutil.copy2(wav_src, dest)
            # Write without quotes to avoid the original CSV parsing bug
            mf.write(f"{utt_id}|{text}\n")

    # Run supertonic-preprocess
    out_dir = args.dataset_dir / "processed" / "libriTTS_repair" / "0"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", "supertonic_tts.preprocess",
        "--input-dir",      str(staging_dir),
        "--output-dir",     str(out_dir),
        "--language",       "en",
        "--sample-rate",    str(SAMPLE_RATE),
        "--dataset-format", "ljspeech",
        "--max-workers",    str(args.max_workers),
        "--text-casing",    "lower",
    ]
    _LOG.info("  Running: %s", " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        _LOG.error("  Preprocessor failed (exit %d)", result.returncode)
        return

    new_jsonl = out_dir / "dataset.jsonl"
    if not new_jsonl.exists():
        _LOG.error("  No dataset.jsonl produced by preprocessor")
        return

    new_lines = [l for l in new_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    _LOG.info("  Preprocessor produced %d entries", len(new_lines))

    # Append to dataset.jsonl and train.jsonl
    for target in [dataset_jsonl, args.dataset_dir / "train.jsonl"]:
        if not target.exists():
            continue
        with open(target, "a", encoding="utf-8") as f:
            for line in new_lines:
                f.write(line + "\n")
        _LOG.info("  Appended to %s", target.name)

    _LOG.info("=== Phase 2 done — %d new entries added ===", len(new_lines))


if __name__ == "__main__":
    main()
