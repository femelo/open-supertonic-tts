from __future__ import annotations
import torch
import torch.nn as nn


class TextVectorizer:
    vocab_size: int = 256
    offset: int = 1  # reserve 0 for padding

    @staticmethod
    def tokenize_str(text: str, return_tensor: bool = True) -> list[int] | torch.Tensor:
        token_lst: list[int] = list(
            map(lambda idx: idx + TextVectorizer.offset, list(text.encode("utf-8")))
        )
        if return_tensor:
            return torch.tensor(token_lst, dtype=torch.int64)  # (T, )
        return token_lst  # list[int]

    @staticmethod
    def tokenize(
        text_seq: list[str],
        truncate: bool = True,
        padding: bool = True,
        max_len: int = 1024,
    ) -> torch.Tensor:
        index_seq = list(map(TextVectorizer.tokenize_str, text_seq))
        max_len_ = max([idx.size(0) for idx in index_seq])
        out_len = min(max_len_, max_len) if truncate else max_len_
        if padding:
            index_seq = [
                nn.functional.pad(x, (0, max(0, max_len_ - x.size(0))))[
                    :out_len
                ]
                for x in index_seq
            ]
        return torch.stack(index_seq, dim=0)  # (B, T)

    @staticmethod
    def vectorize_str(index_seq: torch.Tensor) -> torch.Tensor:
        index_seq_ = (index_seq[index_seq > 0] - TextVectorizer.offset).to(torch.int64)
        return nn.functional.one_hot(index_seq_, num_classes=TextVectorizer.vocab_size).float()  # (T, C)

    @staticmethod
    def vectorize(
        index_seq: torch.Tensor,
    ) -> torch.Tensor:
        vector_seq = list(map(TextVectorizer.vectorize_str, torch.split(index_seq, 1, dim=0)))
        return torch.stack(vector_seq, dim=0)  # (B, T, C)

    @staticmethod
    def process(
        text_seq: list[str],
        truncate: bool = True,
        padding: bool = True,
        max_len: int = 1024,
    ) -> torch.Tensor:
        index_seq: torch.Tensor = TextVectorizer.tokenize(
            text_seq,
            truncate=truncate,
            padding=padding,
            max_len=max_len,
        )
        vectorized: torch.Tensor = TextVectorizer.vectorize(
            index_seq=index_seq,
        )
        return vectorized  # (B, T, C)
