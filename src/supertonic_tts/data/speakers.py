"""Corpus, speaker and language labels for merged multi-corpus manifests.

Speaker names are only unique within a corpus, so the global identity of a
speaker is the key ``"<corpus>/<speaker>"``.  ``speaker_id`` integers in a
merged manifest index these keys (see :func:`build_speaker_index`); the ids
written by ``preprocess.py`` are per-run and collide across corpora.

Several corpora were preprocessed one speaker at a time with
``--single-speaker``, which discards the speaker name; it is recovered here
from the file path.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import PurePath
from typing import Iterable

# Staging directories that hold re-processed copies of another corpus
CORPUS_ALIASES = {"libriTTS_repair": "libriTTS"}

# Languages the preprocessing assigned wrongly (audio-only loader defaulted to "en")
CORPUS_LANG = {"jsut": "ja"}

# Single-speaker corpora: every utterance is the same person
SINGLE_SPEAKER_CORPORA = {"jsut"}

# OpenSLR crowd-sourced sets (Google): "<dialect+gender>_<speaker>_<utterance>.wav"
_OPENSLR_STEM = re.compile(r"^([a-z]{3})_(\d+)_\d+$")


def corpus_of(path: str) -> str | None:
    """Corpus name from a path under ``tts_datasets/{raw,staging,processed}/<corpus>/``."""
    parts = PurePath(path).parts
    for i in range(len(parts) - 2):
        if parts[i] == "tts_datasets" and parts[i + 1] in ("raw", "staging", "processed"):
            name = parts[i + 2]
            return CORPUS_ALIASES.get(name, name)
    return None


def derive_speaker(corpus: str | None, path: str) -> str | None:
    """Speaker name recoverable from the file path, or None."""
    p = PurePath(path)
    if corpus == "libriTTS":
        # .../libriTTS/<spk>/wavs/<spk>_<chapter>_<para>_<sent>.wav
        # .../libriTTS_repair/wavs/<spk>_<chapter>_<para>_<sent>.wav
        return p.stem.split("_")[0]
    if corpus == "hi_fi_tts":
        # .../hi_fi_tts/<spk>/<split>/flacs/<file>.flac
        parts = p.parts
        if "hi_fi_tts" in parts:
            return parts[parts.index("hi_fi_tts") + 1]
        return None
    if corpus is not None and corpus.startswith("slr"):
        m = _OPENSLR_STEM.match(p.stem)
        return f"{m.group(1)}_{m.group(2)}" if m else None
    if corpus in SINGLE_SPEAKER_CORPORA:
        return corpus
    return None


def label_entry(e: dict) -> dict:
    """Return a copy of a manifest entry with ``corpus``, ``speaker`` and
    ``lang`` filled in or corrected.  ``speaker_id`` is left to the caller,
    which needs the global index."""
    out = dict(e)
    path = e.get("input_wave_path") or e.get("audio_path") or ""
    corpus = corpus_of(path)
    if corpus is not None:
        out["corpus"] = corpus
    if not out.get("speaker"):
        spk = derive_speaker(corpus, path)
        if spk is not None:
            out["speaker"] = spk
    if corpus in CORPUS_LANG:
        out["lang"] = CORPUS_LANG[corpus]
    return out


def speaker_key(e: dict) -> str | None:
    """Global speaker identity ``"<corpus>/<speaker>"`` of an entry, or None."""
    spk = e.get("speaker")
    if not spk:
        return None
    corpus = e.get("corpus") or corpus_of(e.get("input_wave_path") or e.get("audio_path") or "")
    return f"{corpus}/{spk}" if corpus else None


def build_speaker_index(entries: Iterable[dict]) -> dict[str, int]:
    """Deterministic ``speaker_key → speaker_id`` (sorted keys, ids from 0)."""
    keys = {k for k in map(speaker_key, entries) if k is not None}
    return {k: i for i, k in enumerate(sorted(keys))}


def speaker_counts(entries: Iterable[dict]) -> Counter[str]:
    return Counter(k for k in map(speaker_key, entries) if k is not None)
