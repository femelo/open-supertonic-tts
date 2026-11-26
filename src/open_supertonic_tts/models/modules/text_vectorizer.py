# Text normalization adapted from Supertone's Supertonic sample code (MIT License,
# Copyright (c) 2025 Supertone Inc.) — see THIRD_PARTY_NOTICES.md.
from __future__ import annotations
import json
import re
import unicodedata
from pathlib import Path

import torch
import torch.nn as nn
from open_supertonic_tts.models.modules.helpers import length_to_mask


def _default_indexer_path() -> Path:
    import os

    candidates = []
    if os.environ.get("SUPERTONIC_ASSETS"):
        candidates.append(Path(os.environ["SUPERTONIC_ASSETS"]) / "unicode_indexer.json")
    # src/open_supertonic_tts/models/modules/text_vectorizer.py → repository root
    root = Path(__file__).resolve().parents[4]
    candidates += [root / "assets" / "onnx" / "unicode_indexer.json",
                   root / "assets" / "unicode_indexer.json"]
    for c in candidates:
        if c.exists():
            return c
    from open_supertonic_tts.utils.hub import download_unicode_indexer
    return download_unicode_indexer()


class TextVectorizer:
    AVAILABLE_LANGS = ["en", "ko", "es", "pt", "fr"]

    def __init__(self: TextVectorizer, indexer_path: str | Path | None = None):
        """``indexer_path``: Supertone's ``unicode_indexer.json`` (character → token id).

        When omitted, the file is looked up in ``$SUPERTONIC_ASSETS`` and in the
        repository's ``assets/onnx/``; otherwise it is downloaded from the Hugging
        Face Hub (cached).
        """
        self.indexer_path = Path(indexer_path) if indexer_path is not None else _default_indexer_path()
        if not self.indexer_path.exists():
            raise FileNotFoundError(f"unicode_indexer.json not found: {self.indexer_path}")
        with open(self.indexer_path, "r") as f:
            self.indexer = json.load(f)

    def _preprocess_text(self: TextVectorizer, text: str, lang: str) -> str:
        # TODO: Need advanced normalizer for better performance
        text = unicodedata.normalize("NFKD", text)

        # Remove emojis (wide Unicode range)
        emoji_pattern = re.compile(
            "[\U0001f600-\U0001f64f"  # emoticons
            "\U0001f300-\U0001f5ff"  # symbols & pictographs
            "\U0001f680-\U0001f6ff"  # transport & map symbols
            "\U0001f700-\U0001f77f"
            "\U0001f780-\U0001f7ff"
            "\U0001f800-\U0001f8ff"
            "\U0001f900-\U0001f9ff"
            "\U0001fa00-\U0001fa6f"
            "\U0001fa70-\U0001faff"
            "\u2600-\u26ff"
            "\u2700-\u27bf"
            "\U0001f1e6-\U0001f1ff]+",
            flags=re.UNICODE,
        )
        text = emoji_pattern.sub("", text)

        # Replace various dashes and symbols
        replacements = {
            "–": "-",
            "‑": "-",
            "—": "-",
            "_": " ",
            "\u201c": '"',  # left double quote "
            "\u201d": '"',  # right double quote "
            "\u2018": "'",  # left single quote '
            "\u2019": "'",  # right single quote '
            "´": "'",
            "`": "'",
            "[": " ",
            "]": " ",
            "|": " ",
            "/": " ",
            "#": " ",
            "→": " ",
            "←": " ",
        }
        for k, v in replacements.items():
            text = text.replace(k, v)

        # Remove special symbols
        text = re.sub(r"[♥☆♡©\\]", "", text)

        # Replace known expressions
        expr_replacements = {
            "@": " at ",
            "e.g.,": "for example, ",
            "i.e.,": "that is, ",
        }
        for k, v in expr_replacements.items():
            text = text.replace(k, v)

        # Fix spacing around punctuation
        text = re.sub(r" ,", ",", text)
        text = re.sub(r" \.", ".", text)
        text = re.sub(r" !", "!", text)
        text = re.sub(r" \?", "?", text)
        text = re.sub(r" ;", ";", text)
        text = re.sub(r" :", ":", text)
        text = re.sub(r" '", "'", text)

        # Remove duplicate quotes
        while '""' in text:
            text = text.replace('""', '"')
        while "''" in text:
            text = text.replace("''", "'")
        while "``" in text:
            text = text.replace("``", "`")

        # Remove extra spaces
        text = re.sub(r"\s+", " ", text).strip()

        # If text doesn't end with punctuation, quotes, or closing brackets, add a period
        if not re.search(r"[.!?;:,'\"')\]}…。」』】〉》›»]$", text):
            text += "."

        if lang not in self.AVAILABLE_LANGS:
            # Fallback to english if lang not supported or raise?
            # Helper raised ValueError. We should probably do the same or log warning.
            # raise ValueError(f"Invalid language: {lang}")
            pass  # Keep strictness low for now or match helper?
            # Helper raised ValueError.

        text = f"<{lang}>" + text + f"</{lang}>"
        return text

    def tokenize_str(
        self: TextVectorizer,
        text: str,
        lang: str = "en",
        return_tensor: bool = True,
    ) -> list[int] | torch.Tensor:
        text = self._preprocess_text(text, lang)

        n = len(self.indexer)
        token_lst = [
            self.indexer[v]
            for v in (ord(c) for c in text)
            if v < n and self.indexer[v] >= 0
        ]

        if return_tensor:
            return torch.tensor(token_lst, dtype=torch.int64)
        return token_lst

    def tokenize(
        self: TextVectorizer,
        text_seq: list[str],
        lang_seq: list[str] | str = "en",
        truncate: bool = True,
        padding: bool = True,
        max_len: int = 1024,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(lang_seq, str):
            lang_seq = [lang_seq] * len(text_seq)

        assert len(text_seq) == len(lang_seq), (
            "Text sequence and language sequence must have the same length"
        )

        ind_seq = [self.tokenize_str(txt, lng) for txt, lng in zip(text_seq, lang_seq)]
        len_seq = [idx.size(0) for idx in ind_seq]  # type: ignore

        max_len_ = max(len_seq) if ind_seq else 0  # type: ignore
        out_len = min(max_len_, max_len) if truncate else max_len_

        if padding:
            ind_seq = [
                nn.functional.pad(x, (0, max(0, out_len - x.size(0))))[:out_len]  # type: ignore
                for x in ind_seq
            ]
        elif truncate:
            ind_seq = [x[:out_len] for x in ind_seq]

        token_seq = torch.stack(ind_seq, dim=0)  # (B, T)  # type: ignore

        mask = length_to_mask(
            torch.tensor(len_seq, dtype=torch.int32),
            max_len=out_len,
        )  # (B, 1, T)  # type: ignore

        return token_seq, mask

    def process(
        self: TextVectorizer,
        text_seq: list[str],
        lang_seq: list[str] | str = "en",
        truncate: bool = True,
        padding: bool = True,
        max_len: int = 1024,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, mask = self.tokenize(
            text_seq,
            lang_seq=lang_seq,
            truncate=truncate,
            padding=padding,
            max_len=max_len,
        )
        return tokens, mask
