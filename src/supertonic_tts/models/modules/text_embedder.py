from __future__ import annotations
import torch
import torch.nn as nn

from supertonic_tts.models.modules.text_vectorizer import TextVectorizer


class TextEmbedder(nn.Module):
    def __init__(
        self: TextEmbedder,
        vocab_size: int = 256,
        embed_dim: int = 128,
    ) -> None:
        super().__init__()
        self.vectorizer = TextVectorizer()
        self.char_embedder = nn.Embedding(vocab_size, embed_dim)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def encode(self: TextEmbedder, tokens: torch.Tensor) -> torch.Tensor:
        x = self.vectorizer.vectorize(index_seq=tokens)
        x = self.char_embedder(x)  # (B, T, E)
        return x

    def forward(self: TextEmbedder, tokens: torch.Tensor) -> torch.Tensor:
        return self.encode(tokens)
