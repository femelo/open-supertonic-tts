#!/usr/bin/env python3
"""Split dataset.jsonl into per-language train / val sets.

Strategy
--------
- Languages **with speaker labels** (e.g. en, zh, fr):
    Speakers are held out as complete groups so no speaker appears in both
    splits.  Speakers are chosen at random (fixed seed) until the combined
    validation fraction is as close as possible to ``--val-fraction``.

- Languages **without speaker labels** (small OpenSLR corpora, etc.):
    A deterministic per-utterance assignment based on a hash of the line
    offset, yielding approximately ``--val-fraction`` of each language.

The script makes **two streaming passes** over the source file so the full
dataset never needs to reside in memory.

Outputs (written to ``--output-dir``)
--------------------------------------
  train.jsonl           merged training set
  val.jsonl             merged validation set (all languages)
  val_{lang}.jsonl      per-language validation shard  (for diagnosis)
  split_report.json     summary of the split decisions
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path

from open_supertonic_tts.data.speakers import speaker_key

_LOG = logging.getLogger("split_dataset")


# ── Pass 1: collect statistics ────────────────────────────────────────────────

def _speaker_key(obj: dict) -> str | None:
    """Return a stable string key for the speaker, or None if unknown.

    Speaker names are only unique within a corpus, so the key is
    "<corpus>/<speaker>" (see open_supertonic_tts.data.speakers).
    """
    key = speaker_key(obj)
    if key is not None:
        return key
    sid = obj.get("speaker_id")
    return None if sid is None else f"id/{sid}"


def collect_stats(
    dataset_path: Path,
    report_interval: int = 100_000,
) -> tuple[
    dict[str, dict[str, int]],   # lang → speaker_key → count
    dict[str, int],              # lang → total (speaker-less)
    int,                         # total lines
]:
    """First pass: count utterances per (lang, speaker).

    Returns
    -------
    speaker_counts
        ``{lang: {speaker_key: utterance_count}}``
        Only populated for utterances that have a speaker key.
    nospeaker_counts
        ``{lang: utterance_count}``
        For utterances with no speaker key.
    total
        Total number of lines.
    """
    speaker_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    nospeaker_counts: dict[str, int] = defaultdict(int)
    total = 0

    _LOG.info("Pass 1 — collecting speaker statistics …")
    with open(dataset_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            total += 1
            if total % report_interval == 0:
                _LOG.info("  … %d lines", total)
            obj = json.loads(line)
            lang = obj.get("lang") or "unk"
            spk = _speaker_key(obj)
            if spk is not None:
                speaker_counts[lang][spk] += 1
            else:
                nospeaker_counts[lang] += 1

    _LOG.info("Pass 1 done — %d utterances, %d languages", total, len(speaker_counts) + len(nospeaker_counts.keys() - speaker_counts.keys()))
    return dict(speaker_counts), dict(nospeaker_counts), total


# ── Speaker selection ─────────────────────────────────────────────────────────

def select_val_speakers(
    speaker_counts: dict[str, int],
    val_fraction: float,
    rng: random.Random,
    min_val_speakers: int = 1,
) -> set[str]:
    """Greedily select a set of speakers whose combined utterances ≈ val_fraction.

    Speakers are shuffled first (so the choice is random, not biased toward
    large or small speakers) then added until the target fraction is met.
    """
    total = sum(speaker_counts.values())
    target = val_fraction * total
    speakers = list(speaker_counts.keys())
    rng.shuffle(speakers)

    val_speakers: set[str] = set()
    accumulated = 0
    for spk in speakers:
        if accumulated >= target and len(val_speakers) >= min_val_speakers:
            break
        val_speakers.add(spk)
        accumulated += speaker_counts[spk]

    return val_speakers


def plan_splits(
    speaker_counts: dict[str, dict[str, int]],
    nospeaker_counts: dict[str, int],
    val_fraction: float,
    seed: int,
) -> tuple[
    dict[str, set[str]],   # lang → set of val speaker keys
    dict[str, float],      # lang → effective val fraction (for no-speaker langs)
]:
    """Decide which speakers / utterances form the validation set."""
    rng = random.Random(seed)
    val_speakers: dict[str, set[str]] = {}

    # Languages with speaker labels
    for lang, counts in speaker_counts.items():
        if not counts:
            continue
        val_speakers[lang] = select_val_speakers(counts, val_fraction, rng)
        n_val = sum(counts[s] for s in val_speakers[lang])
        n_tot = sum(counts.values())
        _LOG.info(
            "  %s  →  %d val speakers / %d total  (%.1f%%  of %d utterances)",
            lang, len(val_speakers[lang]), len(counts),
            100.0 * n_val / n_tot, n_tot,
        )

    # No-speaker languages use deterministic per-utterance assignment
    for lang, n in nospeaker_counts.items():
        if lang in val_speakers:
            continue  # already handled above (mixed: some utts have speaker, some don't)
        _LOG.info(
            "  %s  →  utterance-level random split  (%.1f%%  of %d utterances)",
            lang, 100.0 * val_fraction, n,
        )

    return val_speakers, {}


# ── Deterministic utterance-level assignment ──────────────────────────────────

def _is_val_utterance(line_no: int, seed: int, val_fraction: float) -> bool:
    """Deterministically assign a utterance to val based on its line number."""
    digest = hashlib.md5(f"{seed}:{line_no}".encode()).digest()
    value = int.from_bytes(digest[:4], "little") / 0xFFFFFFFF
    return value < val_fraction


# ── Pass 2: write splits ───────────────────────────────────────────────────────

def write_splits(
    dataset_path: Path,
    output_dir: Path,
    val_speakers: dict[str, set[str]],
    val_fraction: float,
    seed: int,
    report_interval: int = 100_000,
) -> dict:
    """Second pass: route each line to the correct output file."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Open all output files up front (per-language val + merged train/val)
    train_fh = open(output_dir / "train.jsonl", "w", encoding="utf-8")
    val_fh   = open(output_dir / "val.jsonl",   "w", encoding="utf-8")
    lang_val_fh: dict[str, object] = {}

    counters: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0})
    # Per-language line counters for no-speaker hash (separate from global line_no)
    lang_line_no: dict[str, int] = defaultdict(int)

    _LOG.info("Pass 2 — writing splits …")
    try:
        with open(dataset_path, encoding="utf-8") as src:
            for line in src:
                line = line.strip()
                if not line:
                    continue

                obj = json.loads(line)
                lang = obj.get("lang") or "unk"
                spk = _speaker_key(obj)
                lang_line_no[lang] += 1

                # Decide train vs val
                if lang in val_speakers and spk is not None:
                    is_val = spk in val_speakers[lang]
                else:
                    is_val = _is_val_utterance(lang_line_no[lang], seed, val_fraction)

                out_line = line + "\n"
                if is_val:
                    val_fh.write(out_line)
                    counters[lang]["val"] += 1
                    # Open per-language val file lazily
                    if lang not in lang_val_fh:
                        lang_val_fh[lang] = open(output_dir / f"val_{lang}.jsonl", "w", encoding="utf-8")
                    lang_val_fh[lang].write(out_line)
                else:
                    train_fh.write(out_line)
                    counters[lang]["train"] += 1

                total = sum(v["train"] + v["val"] for v in counters.values())
                if total % report_interval == 0:
                    _LOG.info("  … %d lines written", total)

    finally:
        train_fh.close()
        val_fh.close()
        for fh in lang_val_fh.values():
            fh.close()

    return dict(counters)


# ── Report ────────────────────────────────────────────────────────────────────

def build_report(
    counters: dict[str, dict[str, int]],
    val_speakers: dict[str, set[str]],
    speaker_counts: dict[str, dict[str, int]],
    val_fraction: float,
    seed: int,
) -> dict:
    langs = sorted(counters)
    report = {
        "val_fraction_target": val_fraction,
        "seed": seed,
        "total_train": sum(v["train"] for v in counters.values()),
        "total_val":   sum(v["val"]   for v in counters.values()),
        "languages": {},
    }
    for lang in langs:
        n_train = counters[lang]["train"]
        n_val   = counters[lang]["val"]
        n_total = n_train + n_val
        entry: dict = {
            "train": n_train,
            "val":   n_val,
            "val_fraction": round(n_val / n_total, 4) if n_total else 0,
            "split_method": "speaker_disjoint" if lang in val_speakers else "utterance_hash",
        }
        if lang in val_speakers:
            n_spk_total = len(speaker_counts.get(lang, {}))
            n_spk_val   = len(val_speakers[lang])
            entry["val_speakers"] = sorted(val_speakers[lang])
            entry["n_val_speakers"]   = n_spk_val
            entry["n_total_speakers"] = n_spk_total
        report["languages"][lang] = entry
    return report


def print_summary(report: dict) -> None:
    print(f"\n{'Lang':<6}  {'Train':>8}  {'Val':>7}  {'Val%':>5}  Method")
    print("─" * 52)
    for lang, e in sorted(report["languages"].items()):
        method = "speaker" if e["split_method"] == "speaker_disjoint" else "random"
        spk_info = f"  ({e['n_val_speakers']}/{e['n_total_speakers']} spk)" if "n_val_speakers" in e else ""
        print(
            f"{lang:<6}  {e['train']:>8,}  {e['val']:>7,}  {100*e['val_fraction']:>4.1f}%  "
            f"{method}{spk_info}"
        )
    print("─" * 52)
    grand_total = report["total_train"] + report["total_val"]
    val_pct = 100 * report["total_val"] / grand_total if grand_total else 0.0
    print(
        f"{'TOTAL':<6}  {report['total_train']:>8,}  {report['total_val']:>7,}  "
        f"{val_pct:.1f}%"
    )


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "dataset",
        type=Path,
        metavar="dataset.jsonl",
        help="Source dataset file",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        required=True,
        metavar="DIR",
        help="Directory to write train.jsonl, val.jsonl, and per-language val shards",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.05,
        metavar="F",
        help="Target fraction of each language held out for validation (default: 0.05)",
    )
    parser.add_argument(
        "--min-val-speakers",
        type=int,
        default=1,
        metavar="N",
        help="Minimum number of validation speakers per language (default: 1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(levelname)s  %(message)s",
    )

    if not args.dataset.exists():
        _LOG.error("Dataset file not found: %s", args.dataset)
        sys.exit(1)

    # Pass 1
    speaker_counts, nospeaker_counts, total_lines = collect_stats(args.dataset)

    # Plan
    _LOG.info("Planning splits (val_fraction=%.2f, seed=%d) …", args.val_fraction, args.seed)
    val_speakers, _ = plan_splits(
        speaker_counts,
        nospeaker_counts,
        args.val_fraction,
        args.seed,
    )

    # Pass 2
    counters = write_splits(
        args.dataset,
        args.output_dir,
        val_speakers,
        args.val_fraction,
        args.seed,
    )

    # Report
    report = build_report(
        counters, val_speakers, speaker_counts, args.val_fraction, args.seed
    )
    report_path = args.output_dir / "split_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    print_summary(report)
    print(f"\nOutputs written to: {args.output_dir}/")
    print(f"  train.jsonl          {report['total_train']:,} utterances")
    print(f"  val.jsonl            {report['total_val']:,} utterances")
    print(f"  val_{{lang}}.jsonl     per-language validation shards")
    print(f"  split_report.json    full split decisions")


if __name__ == "__main__":
    main()
