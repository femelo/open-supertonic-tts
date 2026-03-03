from __future__ import annotations
import json
import re
import unicodedata
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


class TextVectorizer:
    vocab_size: int = 256
    offset: int = 1  # reserve 0 for padding
    AVAILABLE_LANGS = ["en", "ko", "es", "pt", "fr"]

    def __init__(self, indexer_path: Optional[str | Path] = None):
        if indexer_path is None:
            # Try to locate the default asset
            # src/supertonic_tts/models/modules/text_vectorizer.py -> ... -> assets/onnx/unicode_indexer.json
            current_file = Path(__file__)
            # 0: modules, 1: models, 2: supertonic_tts, 3: src, 4: root
            project_root = current_file.parents[4]
            indexer_path = project_root / "assets" / "onnx" / "unicode_indexer.json"

        self.indexer_path = Path(indexer_path)
        if self.indexer_path.exists():
            with open(self.indexer_path, "r") as f:
                self.indexer = json.load(f)
        else:
            # Fallback to a basic range if file not found (e.g. testing)
            print(f"Warning: Indexer not found at {self.indexer_path}")
            self.indexer = list(range(10000))  # Dummy fallback

    def _preprocess_text(self, text: str, lang: str) -> str:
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
        self, text: str, lang: str = "en", return_tensor: bool = True
    ) -> list[int] | torch.Tensor:
        text = self._preprocess_text(text, lang)

        unicode_values = [ord(char) for char in text]

        # Map via indexer and apply offset
        # Handle cases where unicode value might be out of range of indexer
        token_lst = []
        for val in unicode_values:
            if val < len(self.indexer):
                idx = self.indexer[val]
                if (
                    idx != -1
                ):  # assuming -1 is invalid in indexer based on file inspection
                    token_lst.append(idx + self.offset)
            # If val >= len(indexer) or idx == -1, skip or use unknown?
            # Helper implementation:
            # text_ids[i, : len(unicode_vals)] = np.array([self.indexer[val] for val in unicode_vals], dtype=np.int64)
            # It assumes all vals are in range and valid.

        if return_tensor:
            return torch.tensor(token_lst, dtype=torch.int64)
        return token_lst

    def tokenize(
        self,
        text_seq: list[str],
        lang_seq: list[str] | str = "en",
        truncate: bool = True,
        padding: bool = True,
        max_len: int = 1024,
    ) -> torch.Tensor:
        if isinstance(lang_seq, str):
            lang_seq = [lang_seq] * len(text_seq)

        assert len(text_seq) == len(lang_seq), (
            "Text sequence and language sequence must have the same length"
        )

        index_seq = [self.tokenize_str(txt, lng) for txt, lng in zip(text_seq, lang_seq)]

        max_len_ = max([idx.size(0) for idx in index_seq]) if index_seq else 0  # type: ignore
        out_len = min(max_len_, max_len) if truncate else max_len_

        if padding:
            index_seq = [
                nn.functional.pad(x, (0, max(0, out_len - x.size(0))))[:out_len]  # type: ignore
                for x in index_seq
            ]
        elif truncate:
            index_seq = [x[:out_len] for x in index_seq]

        return torch.stack(index_seq, dim=0)  # (B, T)  # type: ignore

    def vectorize_str(self, index_seq: torch.Tensor) -> torch.Tensor:
        # index_seq: (T,)
        # Mask for valid tokens (non-padding)
        mask = index_seq > 0
        # Prepare output: (T, vocab_size) initialized to 0
        out = torch.zeros((index_seq.size(0), self.vocab_size), device=index_seq.device)
        if mask.any():
            # Subtract offset to get back to 0-based indexer values
            indices = (index_seq[mask] - self.offset).to(torch.int64)
            # One-hot returns (N_nonzero, vocab_size)
            one_hot = nn.functional.one_hot(
                indices, num_classes=self.vocab_size
            ).float()
            out[mask] = one_hot
        return out

    def vectorize(
        self,
        index_seq: torch.Tensor,
    ) -> torch.Tensor:
        # Batch version of vectorize_str
        # split returns tensors of shape (1, T). We squeeze to (T,)
        vector_seq = [
            self.vectorize_str(s.squeeze(0)) for s in torch.split(index_seq, 1, dim=0)
        ]
        return torch.stack(vector_seq, dim=0)  # (B, T, C)

    def length_to_mask(self, lengths: torch.Tensor, max_len: Optional[int] = None) -> torch.Tensor:
        """
        Convert lengths to binary mask.

        Args:
            lengths: (B,)
            max_len: int

        Returns:
            mask: (B, 1, max_len)
        """
        max_len = max_len or int(lengths.max().item())
        ids = torch.arange(0, max_len, device=lengths.device)
        mask = (ids < lengths.unsqueeze(1)).float()
        return mask.unsqueeze(1)

    def process(
        self,
        text_seq: list[str],
        lang_seq: list[str] | str = "en",
        truncate: bool = True,
        padding: bool = True,
        max_len: int = 1024,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Combines tokenization (text -> indices)
        indices = self.tokenize(
            text_seq,
            lang_seq=lang_seq,
            truncate=truncate,
            padding=padding,
            max_len=max_len,
        )
        # Derive lengths from indices (non-zero counts)
        lengths = (indices > 0).sum(dim=1)
        mask = self.length_to_mask(lengths, max_len=indices.size(1))
        return indices, mask
