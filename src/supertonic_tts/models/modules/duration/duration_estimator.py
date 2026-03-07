from __future__ import annotations
import torch
from torch import nn


class DurationEstimator(nn.Module):
    def __init__(
        self: DurationEstimator,
        ref_embed_dim: int = 128,
        utt_embed_dim: int = 64,
        embed_dim: int = 128,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(ref_embed_dim + utt_embed_dim, embed_dim))

        # In ONNX it seems there's an 'activation' layer which is a PReLU or similar
        self.activation = nn.PReLU(1)

        self.layers.append(nn.Linear(embed_dim, 1))

    def forward(
        self: DurationEstimator, ref_embed: torch.Tensor, utt_embed: torch.Tensor
    ) -> torch.Tensor:
        ref_embed = torch.cat(
            torch.split(ref_embed, split_size_or_sections=1, dim=1),
            dim=2,
        ).squeeze(1)  # (B, C=128)
        x = torch.cat((ref_embed, utt_embed), dim=-1)  # (B, D_ref + D_utt)
        x = self.layers[0](x)
        x = self.activation(x)
        x = self.layers[1](x)
        return x.squeeze(-1)  # (B,)
    
    def predict(
        self: DurationEstimator,
        ref_embed: torch.Tensor,
        utt_embed: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            duration_pred = self.forward(ref_embed, utt_embed)
        return duration_pred
