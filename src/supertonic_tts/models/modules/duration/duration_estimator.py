from __future__ import annotations
import torch
from torch import nn


class DurationEstimator(nn.Module):
    def __init__(
        self: DurationEstimator,
        ref_embed_dim: int = 128,
        utt_embed_dim: int = 64,
        embed_dim: int = 64,
    ) -> None:
        super().__init__()
        self.linear1 = nn.Linear(ref_embed_dim + utt_embed_dim, embed_dim)
        self.prerelu = nn.PReLU()
        self.linear2 = nn.Linear(embed_dim, 1, bias=False)

    def forward(
        self: DurationEstimator, ref_embed: torch.Tensor, utt_embed: torch.Tensor
    ) -> torch.Tensor:
        x = torch.cat((ref_embed, utt_embed), dim=-1)  # (B, D_ref + D_utt)
        x = self.linear1(x)
        x = self.prerelu(x)
        x = self.linear2(x)
        return x.squeeze(-1)  # (B,)
