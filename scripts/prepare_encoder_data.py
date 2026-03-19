#!/usr/bin/env python3
"""Download and preprocess the 34 public multilingual datasets for SpeechEncoder training.

The script downloads each dataset, converts it to a layout that
``supertonic-preprocess`` understands, runs the preprocessor, then merges all
``dataset.jsonl`` shards into a single file.

Usage
-----
# Minimal – download everything to ~/data and preprocess at 44100 Hz
python scripts/prepare_encoder_data.py --data-dir ~/data/encoder

# Skip already-downloaded archives
python scripts/prepare_encoder_data.py --data-dir ~/data/encoder --skip-download

# Process only specific datasets
python scripts/prepare_encoder_data.py --data-dir ~/data/encoder --datasets libriTTS slr83 slr86

# Use 16 CPU workers for VAD / spectrogram computation
python scripts/prepare_encoder_data.py --data-dir ~/data/encoder --max-workers 16
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

_LOG = logging.getLogger("prepare_encoder_data")

SAMPLE_RATE = 44100

# ── Dataset definitions ────────────────────────────────────────────────────────


@dataclass
class DatasetSpec:
    name: str
    lang: str
    urls: list[str]
    # One of: "ljspeech", "audio", "libriTTS", "openslr_tts",
    #         "aishell3", "hifi_tts", "vctk"
    fmt: str
    single_speaker: bool = False
    # Extra kwargs forwarded verbatim to supertonic-preprocess
    extra_args: list[str] = field(default_factory=list)


# NOTE: Download URLs are best-effort; some datasets require manual steps or
# have changed URLs over time.
DATASETS: list[DatasetSpec] = [
    # ── English ───────────────────────────────────────────────────────────────
    DatasetSpec(
        name="libriTTS",
        lang="en",
        urls=[
            "https://www.openslr.org/resources/60/train-clean-100.tar.gz",
            "https://www.openslr.org/resources/60/train-clean-360.tar.gz",
            "https://www.openslr.org/resources/60/train-other-500.tar.gz",
        ],
        fmt="libriTTS",
    ),
    DatasetSpec(
        name="vctk",
        lang="en",
        urls=[
            # VCTK 0.92 (wav48 edition; uses 48kHz — resampled to 44100 by librosa)
            "https://datashare.ed.ac.uk/bitstream/handle/10283/2950/VCTK-Corpus.tar.gz",
        ],
        fmt="vctk",
    ),
    DatasetSpec(
        name="hi_fi_tts",
        lang="en",
        urls=["https://www.openslr.org/resources/109/hi_fi_tts_v0.tar.gz"],
        fmt="hifi_tts",
    ),
    DatasetSpec(
        name="daps",
        lang="en",
        urls=[
            "https://zenodo.org/records/4660670/files/daps.tar.gz?download=1",
        ],
        fmt="audio",
    ),
    DatasetSpec(
        name="ears",
        lang="en",
        urls=[
            f"https://github.com/facebookresearch/ears_dataset/releases/download/dataset/p{i:03d}.zip"
            for i in range(108)
        ],
        fmt="audio",
        single_speaker=False,
    ),
    DatasetSpec(
        name="ptdb_tug",
        lang="en",
        urls=[
            "https://www2.spsc.tugraz.at/databases/PTDB-TUG/SPEECH_DATA_ZIPPED.zip",
        ],
        fmt="audio",
    ),
    DatasetSpec(
        name="ravdess",
        lang="en",
        urls=[
            "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip",
        ],
        fmt="audio",
    ),
    # ── Chinese ───────────────────────────────────────────────────────────────
    DatasetSpec(
        name="aishell3",
        lang="zh",
        urls=["https://www.openslr.org/resources/93/data_aishell3.tgz"],
        fmt="aishell3",
    ),
    # ── French ────────────────────────────────────────────────────────────────
    DatasetSpec(
        name="att_hack",
        lang="fr",
        urls=["https://www.openslr.org/resources/88/att-hack.tar.gz"],
        fmt="audio",
    ),
    # ── Japanese ──────────────────────────────────────────────────────────────
    DatasetSpec(
        name="jsut",
        lang="ja",
        urls=[
            "https://ss-takashi.sakura.ne.jp/corpus/jsut_ver1.1.zip",
        ],
        fmt="audio",
        single_speaker=True,
    ),
    # ── Afrikaans ─────────────────────────────────────────────────────────────
    DatasetSpec(
        name="slr32",
        lang="af",
        urls=["https://www.openslr.org/resources/32/af_za.tar.gz"],
        fmt="openslr_tts",
    ),
    # ── SLR 41-44 (crowd-sourced, circa 2018) ─────────────────────────────────
    DatasetSpec(
        name="slr41",  # Javanese
        lang="jv",
        urls=[
            "https://www.openslr.org/resources/41/jv_id_female.zip",
            "https://www.openslr.org/resources/41/jv_id_male.zip",
        ],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr42",  # Khmer
        lang="km",
        urls=["https://www.openslr.org/resources/42/km_kh_male.zip"],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr43",  # Nepali
        lang="ne",
        urls=["https://www.openslr.org/resources/43/ne_np_female.zip"],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr44",  # Sundanese
        lang="su",
        urls=[
            "https://www.openslr.org/resources/44/su_id_female.zip",
            "https://www.openslr.org/resources/44/su_id_male.zip",
        ],
        fmt="openslr_tts",
    ),
    # ── SLR 61-80 (Google crowdsourced high-quality multilingual) ─────────────
    DatasetSpec(
        name="slr61",  # Javanese (larger)
        lang="jv",
        urls=[
            "https://www.openslr.org/resources/61/jv_id_female.zip",
            "https://www.openslr.org/resources/61/jv_id_male.zip",
        ],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr63",  # Nepali
        lang="ne",
        urls=["https://www.openslr.org/resources/63/ne_np_female.zip"],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr64",  # Sundanese
        lang="su",
        urls=[
            "https://www.openslr.org/resources/64/su_id_female.zip",
            "https://www.openslr.org/resources/64/su_id_male.zip",
        ],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr65",  # Catalan
        lang="ca",
        urls=[
            "https://www.openslr.org/resources/65/ca_es_female.zip",
            "https://www.openslr.org/resources/65/ca_es_male.zip",
        ],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr66",  # Kazakh
        lang="kk",
        urls=[
            "https://www.openslr.org/resources/66/kk_kz_female.zip",
            "https://www.openslr.org/resources/66/kk_kz_male.zip",
        ],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr69",  # Bengali
        lang="bn",
        urls=[
            "https://www.openslr.org/resources/69/bn_bd_female.zip",
            "https://www.openslr.org/resources/69/bn_bd_male.zip",
        ],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr70",  # Javanese 10k
        lang="jv",
        urls=[
            "https://www.openslr.org/resources/70/jv_id_female.zip",
            "https://www.openslr.org/resources/70/jv_id_male.zip",
        ],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr71",  # Khmer
        lang="km",
        urls=["https://www.openslr.org/resources/71/km_kh_male.zip"],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr72",  # Luganda
        lang="lg",
        urls=[
            "https://www.openslr.org/resources/72/lg_ug_female.zip",
            "https://www.openslr.org/resources/72/lg_ug_male.zip",
        ],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr73",  # Malayalam
        lang="ml",
        urls=[
            "https://www.openslr.org/resources/73/ml_in_female.zip",
            "https://www.openslr.org/resources/73/ml_in_male.zip",
        ],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr74",  # Marathi
        lang="mr",
        urls=["https://www.openslr.org/resources/74/mr_in_female.zip"],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr75",  # Burmese / Myanmar
        lang="my",
        urls=["https://www.openslr.org/resources/75/my_mm_female.zip"],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr76",  # Odia
        lang="or",
        urls=["https://www.openslr.org/resources/76/or_in_female.zip"],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr77",  # Tamil
        lang="ta",
        urls=[
            "https://www.openslr.org/resources/77/ta_in_female.zip",
            "https://www.openslr.org/resources/77/ta_in_male.zip",
        ],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr78",  # Telugu
        lang="te",
        urls=[
            "https://www.openslr.org/resources/78/te_in_female.zip",
            "https://www.openslr.org/resources/78/te_in_male.zip",
        ],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr79",  # Tonga
        lang="to",
        urls=["https://www.openslr.org/resources/79/to_to_female.zip"],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr80",  # Yoruba
        lang="yo",
        urls=[
            "https://www.openslr.org/resources/80/yo_ng_female.zip",
            "https://www.openslr.org/resources/80/yo_ng_male.zip",
        ],
        fmt="openslr_tts",
    ),
    # ── Portuguese ────────────────────────────────────────────────────────────
    DatasetSpec(
        name="slr83",  # Crowdsourced Brazilian Portuguese
        lang="pt",
        urls=["https://www.openslr.org/resources/83/crowdsourced_pt_br.zip"],
        fmt="openslr_tts",
    ),
    DatasetSpec(
        name="slr86",  # Multilingual-TEDx Portuguese (pt-BR)
        lang="pt",
        urls=[
            "https://www.openslr.org/resources/86/ptbr_stt_all_female.zip",
            "https://www.openslr.org/resources/86/ptbr_stt_all_male.zip",
        ],
        fmt="openslr_tts",
    ),
]

DATASET_BY_NAME: dict[str, DatasetSpec] = {d.name: d for d in DATASETS}

# ── Download helpers ───────────────────────────────────────────────────────────


def _download_file(url: str, dest: Path) -> None:
    """Download *url* to *dest*, showing a simple progress indicator."""
    if dest.exists():
        _LOG.info("  already downloaded: %s", dest.name)
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    _LOG.info("  downloading %s → %s", url, dest.name)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(tmp, "wb") as fh:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            block = 1 << 20  # 1 MiB
            while True:
                chunk = resp.read(block)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = 100 * downloaded // total
                    print(f"\r    {pct:3d}%  {downloaded >> 20} / {total >> 20} MiB", end="", flush=True)
        print()
        tmp.rename(dest)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Download failed: {url}") from exc


def _extract(archive: Path, dest_dir: Path) -> None:
    """Extract *archive* (tar.gz / tgz / zip) into *dest_dir*."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    _LOG.info("  extracting %s", archive.name)
    if name.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")):
        with tarfile.open(archive) as tf:
            tf.extractall(dest_dir)
    elif name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest_dir)
    else:
        raise ValueError(f"Unrecognised archive format: {archive.name}")


# ── Format converters ──────────────────────────────────────────────────────────
# Each converter receives (raw_dir, staging_dir, spec) and must produce a
# directory layout accepted by ``supertonic-preprocess``.  It returns a list of
# (input_dir, format_str, extra_args) tuples to pass to the preprocessor.

ConvertResult = list[tuple[Path, str, list[str]]]


def _find_first(base: Path, name: str) -> Path | None:
    for p in base.rglob(name):
        return p
    return None


def _find_wavs(base: Path) -> Iterator[Path]:
    for ext in ("*.wav", "*.flac"):
        yield from base.rglob(ext)


# ── openslr_tts ───────────────────────────────────────────────────────────────
# Typical layout after extraction:
#   {lang}_{country}_{gender}/
#       line_index.tsv    (filename<TAB>text, no header; filename may include .wav)
#       wavs/
#           {spk}_{num}.wav
# Multiple gender archives are merged into one staging directory.

def convert_openslr_tts(raw_dir: Path, staging_dir: Path, spec: DatasetSpec) -> ConvertResult:
    staging_dir.mkdir(parents=True, exist_ok=True)
    wavs_out = staging_dir / "wavs"
    wavs_out.mkdir(exist_ok=True)
    meta_path = staging_dir / "metadata.csv"

    written = 0
    with open(meta_path, "w", encoding="utf-8", newline="") as meta_fh:
        meta_writer = csv.writer(meta_fh, delimiter="|")

        for index_file in sorted(raw_dir.rglob("line_index.tsv")):
            wavs_src = index_file.parent / "wavs"
            if not wavs_src.is_dir():
                # Some archives put wavs alongside the index
                wavs_src = index_file.parent

            with open(index_file, encoding="utf-8") as fh:
                for line in fh:
                    line = line.rstrip("\n")
                    if not line or "\t" not in line:
                        continue
                    parts = line.split("\t", 1)
                    if len(parts) != 2:
                        continue
                    stem, text = parts[0].strip(), parts[1].strip()
                    # stem may already have .wav
                    stem_clean = Path(stem).stem

                    # Locate the wav file
                    wav = wavs_src / f"{stem_clean}.wav"
                    if not wav.exists():
                        wav = wavs_src / stem
                        if not wav.exists():
                            _LOG.warning("    missing wav: %s", stem_clean)
                            continue

                    dest = wavs_out / wav.name
                    if not dest.exists():
                        shutil.copy2(wav, dest)
                    meta_writer.writerow([stem_clean, text])
                    written += 1

    if written == 0:
        _LOG.warning("  No utterances found in openslr_tts layout under %s", raw_dir)
        return []

    _LOG.info("  %d utterances staged for %s", written, spec.name)
    return [(staging_dir, "ljspeech", [])]


# ── libriTTS ──────────────────────────────────────────────────────────────────
# Layout:
#   LibriTTS/{split}/{speaker_id}/{chapter_id}/
#       {spk}_{chap}_{utt}.normalized.txt
#       {spk}_{chap}_{utt}.wav

def convert_libriTTS(raw_dir: Path, staging_dir: Path, spec: DatasetSpec) -> ConvertResult:
    staging_dir.mkdir(parents=True, exist_ok=True)
    results: ConvertResult = []

    # Each split becomes a separate ljspeech-style directory
    for txt_file in sorted(raw_dir.rglob("*.normalized.txt")):
        wav = txt_file.with_suffix(".wav")
        if not wav.exists():
            continue

        # Use speaker_id as sub-directory so multi-speaker info is preserved
        speaker_id = txt_file.parts[-3]  # .../speaker_id/chapter_id/file
        speaker_dir = staging_dir / speaker_id
        speaker_dir.mkdir(exist_ok=True)
        wavs_dir = speaker_dir / "wavs"
        wavs_dir.mkdir(exist_ok=True)

        dest_wav = wavs_dir / wav.name
        if not dest_wav.exists():
            shutil.copy2(wav, dest_wav)

        meta = speaker_dir / "metadata.csv"
        with open(meta, "a", encoding="utf-8") as mf:
            text = txt_file.read_text(encoding="utf-8").strip()
            mf.write(f"{wav.stem}|{text}\n")

    for speaker_dir in staging_dir.iterdir():
        if (speaker_dir / "metadata.csv").exists():
            results.append((speaker_dir, "ljspeech", ["--single-speaker"]))

    _LOG.info("  %d speaker dirs staged for libriTTS", len(results))
    return results


# ── VCTK ──────────────────────────────────────────────────────────────────────
# Layout (0.92):
#   VCTK-Corpus/
#       wav48/{speaker_id}/*.wav
#       txt/{speaker_id}/*.txt  (optional)

def convert_vctk(raw_dir: Path, staging_dir: Path, spec: DatasetSpec) -> ConvertResult:
    staging_dir.mkdir(parents=True, exist_ok=True)

    # Check for wav48 (48kHz) or wav16 (16kHz); prefer 48kHz
    for wav_root_name in ("wav48", "wav48_silence_trimmed", "wav16", "wav"):
        wav_root = _find_first(raw_dir, wav_root_name)
        if wav_root and wav_root.is_dir():
            break
    else:
        # Fall back: treat whole dir as audio
        return [(raw_dir, "audio", [])]

    # txt transcripts (optional)
    txt_root: Path | None = None
    for txt_root_name in ("txt",):
        cand = _find_first(raw_dir, txt_root_name)
        if cand and cand.is_dir():
            txt_root = cand
            break

    has_text = txt_root is not None

    if has_text:
        meta_path = staging_dir / "metadata.csv"
        wavs_out = staging_dir / "wavs"
        wavs_out.mkdir(exist_ok=True)
        written = 0
        with open(meta_path, "w", encoding="utf-8") as mf:
            for speaker_dir in sorted(wav_root.iterdir()):
                if not speaker_dir.is_dir():
                    continue
                for wav in sorted(speaker_dir.glob("*.wav")):
                    txt_path = txt_root / speaker_dir.name / wav.with_suffix(".txt").name
                    if not txt_path.exists():
                        continue
                    text = txt_path.read_text(encoding="utf-8").strip()
                    dest = wavs_out / f"{speaker_dir.name}_{wav.name}"
                    if not dest.exists():
                        shutil.copy2(wav, dest)
                    mf.write(f"{speaker_dir.name}_{wav.stem}|{speaker_dir.name}|{text}\n")
                    written += 1
        _LOG.info("  %d VCTK utterances staged (with text)", written)
        return [(staging_dir, "ljspeech", [])]

    # Audio-only fallback: use wav_root directly
    return [(wav_root, "audio", [])]


# ── Hi-Fi TTS ─────────────────────────────────────────────────────────────────
# Layout:
#   hi_fi_tts_v0/
#       {speaker_id}.json   (list of {"audio": "rel/path.wav", "text": "..."})
#       {speaker_id}/{session_id}/*.wav

def convert_hifi_tts(raw_dir: Path, staging_dir: Path, spec: DatasetSpec) -> ConvertResult:
    staging_dir.mkdir(parents=True, exist_ok=True)
    results: ConvertResult = []

    for manifest_json in sorted(raw_dir.glob("*.json")):
        try:
            entries = json.loads(manifest_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue

        if not isinstance(entries, list):
            continue

        speaker_id = manifest_json.stem
        speaker_dir = staging_dir / speaker_id
        speaker_dir.mkdir(exist_ok=True)
        wavs_dir = speaker_dir / "wavs"
        wavs_dir.mkdir(exist_ok=True)
        meta_path = speaker_dir / "metadata.csv"

        written = 0
        with open(meta_path, "w", encoding="utf-8") as mf:
            for entry in entries:
                rel_audio = entry.get("audio") or entry.get("audio_file")
                text = entry.get("text", "")
                if not rel_audio:
                    continue
                wav_src = raw_dir / rel_audio
                if not wav_src.exists():
                    continue
                dest = wavs_dir / wav_src.name
                if not dest.exists():
                    shutil.copy2(wav_src, dest)
                mf.write(f"{wav_src.stem}|{text}\n")
                written += 1

        if written:
            results.append((speaker_dir, "ljspeech", ["--single-speaker"]))
            _LOG.info("  %d utterances staged for Hi-Fi TTS speaker %s", written, speaker_id)

    return results


# ── AISHELL-3 ─────────────────────────────────────────────────────────────────
# Layout:
#   data_aishell3/train/
#       transcripts.txt   (utt_id<TAB>text  — pinyin)
#       wav/{speaker_id}/{utt_id}.wav

def convert_aishell3(raw_dir: Path, staging_dir: Path, spec: DatasetSpec) -> ConvertResult:
    staging_dir.mkdir(parents=True, exist_ok=True)
    results: ConvertResult = []

    for split_dir in ("train", "test"):
        src = _find_first(raw_dir, split_dir)
        if src is None or not src.is_dir():
            continue

        transcripts = src / "transcripts.txt"
        if not transcripts.exists():
            # Try content.txt
            transcripts = _find_first(src, "content.txt") or _find_first(src, "transcripts.txt")
        if transcripts is None:
            _LOG.warning("  AISHELL-3 split %s: no transcript file found", split_dir)
            continue

        text_map: dict[str, str] = {}
        with open(transcripts, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t", 1)
                if len(parts) == 2:
                    utt_id, text = parts[0].strip(), parts[1].strip()
                    # Remove stress marks like B1, B2 etc.
                    text_map[utt_id] = text

        wav_root = src / "wav"
        if not wav_root.is_dir():
            _LOG.warning("  AISHELL-3 split %s: wav/ dir not found", split_dir)
            continue

        split_staging = staging_dir / split_dir
        split_staging.mkdir(exist_ok=True)
        wavs_out = split_staging / "wavs"
        wavs_out.mkdir(exist_ok=True)
        meta_path = split_staging / "metadata.csv"

        written = 0
        with open(meta_path, "w", encoding="utf-8") as mf:
            for spk_dir in sorted(wav_root.iterdir()):
                if not spk_dir.is_dir():
                    continue
                for wav in sorted(spk_dir.glob("*.wav")):
                    utt_id = wav.stem
                    text = text_map.get(utt_id, "")
                    dest = wavs_out / wav.name
                    if not dest.exists():
                        shutil.copy2(wav, dest)
                    mf.write(f"{utt_id}|{spk_dir.name}|{text}\n")
                    written += 1

        if written:
            results.append((split_staging, "ljspeech", []))
            _LOG.info("  %d AISHELL-3/%s utterances staged", written, split_dir)

    return results


# ── Audio-only fallback ────────────────────────────────────────────────────────

def convert_audio(raw_dir: Path, staging_dir: Path, spec: DatasetSpec) -> ConvertResult:
    """Pass the raw dir straight through as an audio-only dataset."""
    return [(raw_dir, "audio", ["--single-speaker"] if spec.single_speaker else [])]


# ── Dispatch table ─────────────────────────────────────────────────────────────

_CONVERTERS: dict[str, Callable] = {
    "openslr_tts": convert_openslr_tts,
    "libriTTS": convert_libriTTS,
    "vctk": convert_vctk,
    "hifi_tts": convert_hifi_tts,
    "aishell3": convert_aishell3,
    "audio": convert_audio,
    "ljspeech": lambda raw, stg, spec: [(raw, "ljspeech", spec.extra_args)],
}


# ── supertonic-preprocess wrapper ─────────────────────────────────────────────

def run_preprocess(
    input_dir: Path,
    output_dir: Path,
    lang: str,
    fmt: str,
    max_workers: int,
    extra_args: list[str],
) -> Path:
    """Call supertonic-preprocess and return path to the produced dataset.jsonl."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "dataset.jsonl"

    if jsonl_path.exists():
        _LOG.info("  skipping preprocessing (dataset.jsonl already exists): %s", output_dir)
        return jsonl_path

    cmd = [
        sys.executable, "-m", "supertonic_tts.preprocess",
        "--input-dir", str(input_dir),
        "--output-dir", str(output_dir),
        "--language", lang,
        "--sample-rate", str(SAMPLE_RATE),
        "--dataset-format", fmt,
        "--max-workers", str(max_workers),
        "--text-casing", "lower",
    ] + extra_args

    _LOG.info("  running: %s", " ".join(cmd))
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        _LOG.error("  preprocess failed (exit %d) for %s", result.returncode, input_dir)
        return jsonl_path  # may not exist — caller will skip

    return jsonl_path


# ── Main pipeline ──────────────────────────────────────────────────────────────

def process_dataset(
    spec: DatasetSpec,
    data_dir: Path,
    skip_download: bool,
    max_workers: int,
) -> list[Path]:
    """Download, convert, and preprocess one dataset.  Returns produced .jsonl paths."""
    _LOG.info("=== %s (%s) ===", spec.name, spec.lang)

    raw_dir = data_dir / "raw" / spec.name
    staging_dir = data_dir / "staging" / spec.name
    processed_base = data_dir / "processed" / spec.name

    raw_dir.mkdir(parents=True, exist_ok=True)

    # ── Download ──────────────────────────────────────────────────────────────
    if not skip_download:
        for url in spec.urls:
            filename = url.split("/")[-1]
            archive_path = raw_dir / filename
            try:
                _download_file(url, archive_path)
            except RuntimeError as exc:
                _LOG.error("  SKIP %s: %s", spec.name, exc)
                return []

    # ── Extract ───────────────────────────────────────────────────────────────
    extract_dir = raw_dir / "extracted"
    if not extract_dir.exists() or not any(extract_dir.iterdir()):
        extract_dir.mkdir(exist_ok=True)
        for url in spec.urls:
            filename = url.split("/")[-1]
            archive_path = raw_dir / filename
            if archive_path.exists():
                try:
                    _extract(archive_path, extract_dir)
                except Exception as exc:
                    _LOG.error("  extraction failed: %s", exc)
                    return []
    else:
        _LOG.info("  already extracted: %s", extract_dir)

    # ── Convert to preprocess-compatible layout ────────────────────────────────
    converter = _CONVERTERS.get(spec.fmt)
    if converter is None:
        _LOG.error("  unknown format %r for %s", spec.fmt, spec.name)
        return []

    convert_results: ConvertResult = converter(extract_dir, staging_dir, spec)
    if not convert_results:
        _LOG.warning("  converter returned no outputs for %s", spec.name)
        return []

    # ── Preprocess ────────────────────────────────────────────────────────────
    jsonl_paths: list[Path] = []
    for idx, (input_dir, fmt, extra) in enumerate(convert_results):
        out_dir = processed_base / str(idx)
        jl = run_preprocess(input_dir, out_dir, spec.lang, fmt, max_workers, extra)
        if jl.exists():
            jsonl_paths.append(jl)

    return jsonl_paths


def merge_jsonl(jsonl_files: list[Path], output_path: Path) -> None:
    """Concatenate all dataset.jsonl files into a single merged file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(output_path, "w", encoding="utf-8") as out:
        for jl in jsonl_files:
            if not jl.exists():
                continue
            with open(jl, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        out.write(line + "\n")
                        total += 1
    _LOG.info("Merged %d utterances into %s", total, output_path)


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        metavar="DIR",
        help="Root directory for raw downloads, staging, and processed outputs",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        metavar="NAME",
        default=None,
        help="Dataset names to process (default: all 34).  "
             f"Available: {', '.join(DATASET_BY_NAME)}",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading; assume archives are already in <data-dir>/raw/",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=max(1, (os.cpu_count() or 4) - 2),
        help="CPU workers for VAD / spectrogram computation (default: ncpu-2)",
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Don't write the merged dataset.jsonl at the end",
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(levelname)s %(message)s",
    )

    # Select datasets to process
    if args.datasets:
        unknown = set(args.datasets) - set(DATASET_BY_NAME)
        if unknown:
            _LOG.error("Unknown dataset(s): %s", ", ".join(sorted(unknown)))
            sys.exit(1)
        specs = [DATASET_BY_NAME[n] for n in args.datasets]
    else:
        specs = DATASETS

    all_jsonl: list[Path] = []
    failed: list[str] = []

    for spec in specs:
        try:
            paths = process_dataset(
                spec,
                args.data_dir,
                args.skip_download,
                args.max_workers,
            )
            all_jsonl.extend(paths)
            if not paths:
                failed.append(spec.name)
        except Exception:
            _LOG.exception("Unhandled error processing %s", spec.name)
            failed.append(spec.name)

    if failed:
        _LOG.warning("The following datasets were skipped or failed: %s", ", ".join(failed))

    if not args.no_merge and all_jsonl:
        merged = args.data_dir / "dataset.jsonl"
        merge_jsonl(all_jsonl, merged)
        print(f"\nMerged dataset written to: {merged}")
        print(
            "Pass it to the autoencoder trainer:\n"
            f"  supertonic-train-autoencoder \\\n"
            f"    --dataset {merged} \\\n"
            f"    --decoder-onnx /path/to/vocoder.onnx \\\n"
            f"    --freeze-decoder \\\n"
            f"    --c-slm 0.0 \\\n"
            f"    --output-dir ./runs/encoder\n"
        )
    elif not all_jsonl:
        _LOG.error("No datasets were processed successfully.")
        sys.exit(1)


if __name__ == "__main__":
    main()
