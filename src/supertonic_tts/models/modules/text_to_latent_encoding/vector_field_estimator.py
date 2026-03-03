from __future__ import annotations
from typing import Any
import torch
from torch import nn
from supertonic_tts.models.modules.components import (
    DilatedConvNeXtBlock,
    ConvNeXtBlock,
    CrossAttentionBlock,
)


class TimeConditioningBlock(nn.Module):
    def __init__(self: TimeConditioningBlock, dim: int, embed_dim: int = 64) -> None:
        super().__init__()
        self.linear = nn.Linear(embed_dim, dim)

    def forward(
        self: TimeConditioningBlock,
        x: torch.Tensor,
        time_embed: torch.Tensor,
    ) -> torch.Tensor:
        time_emb = self.linear(time_embed)  # (B or 1, T, C)
        return x + time_emb


class TextConditioningBlock(nn.Module):
    def __init__(self: TextConditioningBlock, dim: int, embed_dim: int = 128) -> None:
        super().__init__()
        self.cross_attn1 = CrossAttentionBlock(dim, k_dim=embed_dim, v_dim=embed_dim)

    def forward(
        self: TextConditioningBlock,
        x: torch.Tensor,
        text_embed: torch.Tensor,  # (B, T, C=128)
        text_mask: torch.Tensor | None = None, # (B, 1, T)
    ) -> torch.Tensor:
        # text_mask is (B, 1, T). 1 means valid, 0 means pad.
        # SDPA attn_mask should be (B, 1, T_q, T_k) or (B, T_q, T_k)
        # q is x (B, T_lat, C), k is text_embed (B, T_txt, C)
        if text_mask is not None:
             # attn_mask: (B, 1, 1, T_txt) for SDPA to mask keys
             attn_mask = text_mask.unsqueeze(2) # (B, 1, 1, T_txt)
        else:
             attn_mask = None
             
        y, _ = self.cross_attn1(k=text_embed, v=text_embed, q=x, attn_mask=attn_mask)
        y += x
        return y


class ReferenceConditioningBlock(nn.Module):
    def __init__(
        self: ReferenceConditioningBlock, dim: int, embed_dim: int = 128
    ) -> None:
        super().__init__()
        self.cross_attn1 = CrossAttentionBlock(dim, k_dim=embed_dim, v_dim=embed_dim)

    def forward(
        self: ReferenceConditioningBlock,
        x: torch.Tensor,
        lref_embed: torch.Tensor,  # (B, T=50, C=128)
    ) -> torch.Tensor:
        y, _ = self.cross_attn1(k=lref_embed, v=lref_embed, q=x)
        y += x
        return y


class VectorFieldBlock(nn.Module):
    def __init__(
        self: VectorFieldBlock,
        hidden_dim: int = 256,
        intermediate_dim: int = 1024,
        time_embed_dim: int = 64,
        lref_embed_dim: int = 128,
        text_embed_dim: int = 128,
        cn_dilations: tuple[int, ...] = (1, 2, 4, 8),
        cn_scale_init_value: float | None = None,
    ) -> None:
        super().__init__()
        n_layers = len(cn_dilations)
        cn_scale_init_value = cn_scale_init_value or 1 / n_layers
        self.dl_cn_layers = nn.ModuleList(
            [
                DilatedConvNeXtBlock(
                    dim=hidden_dim,
                    intermediate_dim=intermediate_dim,
                    kernel_size=5,
                    dilation=dilation,
                    scale_init_value=cn_scale_init_value,
                    causal=False,
                )
                for dilation in cn_dilations
            ]
        )
        self.time_cond = TimeConditioningBlock(hidden_dim, embed_dim=time_embed_dim)
        self.conv_next1 = ConvNeXtBlock(
            dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            kernel_size=5,
        )
        self.text_cond = TextConditioningBlock(hidden_dim, embed_dim=text_embed_dim)
        self.conv_next2 = ConvNeXtBlock(
            dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            kernel_size=5,
        )
        self.ref_cond = ReferenceConditioningBlock(
            hidden_dim, embed_dim=lref_embed_dim
        )

    def forward(
        self: VectorFieldBlock,
        x: torch.Tensor,
        time_embed: torch.Tensor,
        text_embed: torch.Tensor,
        lref_embed: torch.Tensor,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for conv_block in self.dl_cn_layers:
            x = conv_block(x)
        x = self.time_cond(x, time_embed)
        x = self.conv_next1(x)
        x = self.text_cond(x, text_embed, text_mask=text_mask)
        x = self.conv_next2(x)
        x = self.ref_cond(x, lref_embed)
        return x


class VectorFieldEstimator(nn.Module):
    def __init__(
        self: VectorFieldEstimator,
        dim: int = 144,
        hidden_dim: int = 256,
        intermediate_dim: int = 1024,
        time_embed_dim: int = 64,
        lref_embed_dim: int = 128,
        text_embed_dim: int = 128,
        n_vf_blocks: int = 4,
        n_cn_layers: int = 4,
        cn_scale_init_value: float | None = None,
    ) -> None:
        super().__init__()
        self.linear1 = nn.Linear(dim, hidden_dim)
        self.vector_field = nn.ModuleList(
            [
                VectorFieldBlock(
                    hidden_dim=hidden_dim,
                    intermediate_dim=intermediate_dim,
                    time_embed_dim=time_embed_dim,
                    lref_embed_dim=lref_embed_dim,
                    text_embed_dim=text_embed_dim,
                    cn_dilations=(1, 2, 4, 8),
                )
                for _ in range(n_vf_blocks)
            ]
        )
        cn_scale_init_value = cn_scale_init_value or 1 / n_cn_layers
        self.cn_layers = nn.ModuleList(
            [
                ConvNeXtBlock(
                    dim=hidden_dim,
                    intermediate_dim=intermediate_dim,
                    kernel_size=5,
                    scale_init_value=cn_scale_init_value,
                )
                for _ in range(n_cn_layers)
            ]
        )
        self.linear2 = nn.Linear(hidden_dim, dim)

    def forward(
        self: VectorFieldEstimator,
        x: torch.Tensor,
        time_embed: torch.Tensor,
        text_embed: torch.Tensor,
        lref_embed: torch.Tensor,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.linear1(x)
        for block in self.vector_field:
            x = block(x, time_embed, text_embed, lref_embed, text_mask=text_mask)
        for conv_block in self.cn_layers:
            x = conv_block(x)
        v = self.linear2(x)
        return v

    def step(
        self: VectorFieldEstimator,
        x_t: torch.Tensor,  # (B, T, C) or scalar
        t_i: torch.Tensor,  # (B, T, C) or scalar
        t_f: torch.Tensor | None = None,  # (B, T, C)
        **cond_vars: Any,  # time_embed, text_embed, lref_embed, text_mask
    ) -> torch.Tensor:
        if t_i.ndim == 0:
            t_i = t_i.view(1, 1, 1)
        t_f = t_f or torch.tensor(1.0, device=t_i.device)
        if t_f.ndim == 0:
            t_f = t_f.view(1, 1, 1)
        dt = t_f - t_i
        # Midpoint ODE solver
        return x_t + dt * self(
            x_t + self(x_t, t_i, **cond_vars) * dt / 2, t_i + dt / 2, **cond_vars
        )
