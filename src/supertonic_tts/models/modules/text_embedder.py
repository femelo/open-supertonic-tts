from __future__ import annotations
import torch
import torch.nn as nn


class TextEmbedder(nn.Module):
    def __init__(
        self: TextEmbedder,
        embed_dim: int = 256,
    ) -> None:
        super().__init__()
        self.vocab_size: int = 163  # different ids in the unicode_indexer.json
        self.char_embedder = nn.Embedding(self.vocab_size, embed_dim)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def encode(self: TextEmbedder, tokens: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.char_embedder(tokens)  # (B, T, E)

    def forward(self: TextEmbedder, tokens: torch.Tensor) -> torch.Tensor:
        return self.char_embedder(tokens)  # (B, T, E)
