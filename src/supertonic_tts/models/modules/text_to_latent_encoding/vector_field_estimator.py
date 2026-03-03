from __future__ import annotations
from typing import Any
import torch
from torch import nn
from supertonic_tts.models.modules.components import (
    DilatedConvNeXtBlock,
    ConvNeXtBlock,
    CrossAttentionBlock,
    ConvNextLayerList,
    TimeEncoder,
    LinearLayerWrapper,
    NetLayerWrapper,
    LayerNormWrapper,
)


class VectorFieldEstimator(nn.Module):
    def __init__(
        self: VectorFieldEstimator,
        input_dim: int = 144,
        hidden_dim: int = 1024,
        intermediate_dim: int = 4096,
        n_blocks: int = 4,
        n_cn_layers: int = 4,
        lref_embed_dim: int = 128,
        text_embed_dim: int = 128,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        # ONNX: tts.ttl.vector_field.proj_in.net.weight
        self.proj_in = NetLayerWrapper(input_dim, hidden_dim, bias=True)
        self.time_encoder = TimeEncoder(hidden_dim)

        # main_blocks is a flat list of components indexed 0 to 23
        self.main_blocks = nn.ModuleList()
        for i in range(n_blocks):
            # 0. convnext (Dilated list)
            self.main_blocks.append(
                ConvNextLayerList(
                    [
                        DilatedConvNeXtBlock(
                            dim=hidden_dim,
                            intermediate_dim=intermediate_dim,
                            dilation=3**j,
                            kernel_size=5,
                        )
                        for j in range(n_cn_layers)
                    ]
                )
            )
            # 1. linear
            self.main_blocks.append(NetLayerWrapper(hidden_dim, hidden_dim, bias=True))
            # 2. convnext (Single block)
            self.main_blocks.append(
                ConvNextLayerList(
                    [ConvNeXtBlock(dim=hidden_dim, intermediate_dim=intermediate_dim)]
                )
            )
            # 3. attn (Time)
            self.main_blocks.append(
                CrossAttentionBlock(
                    dim=hidden_dim, k_dim=hidden_dim, v_dim=hidden_dim, layer_norm=True
                )
            )
            # 4. convnext (Single block)
            self.main_blocks.append(
                ConvNextLayerList(
                    [ConvNeXtBlock(dim=hidden_dim, intermediate_dim=intermediate_dim)]
                )
            )
            # 5. attention (Text)
            self.main_blocks.append(
                CrossAttentionBlock(
                    dim=hidden_dim,
                    k_dim=text_embed_dim,
                    v_dim=text_embed_dim,
                    layer_norm=True,
                )
            )

        self.last_convnext = ConvNextLayerList(
            [
                ConvNeXtBlock(dim=hidden_dim, intermediate_dim=intermediate_dim)
                for _ in range(n_cn_layers)
            ]
        )
        # ONNX: tts.ttl.vector_field.proj_out.net.weight
        self.proj_out = NetLayerWrapper(hidden_dim, input_dim, bias=True)

    def forward(
        self: VectorFieldEstimator,
        x: torch.Tensor,
        time_embed: torch.Tensor,
        text_embed: torch.Tensor,
        lref_embed: torch.Tensor,
    ) -> torch.Tensor:
        x = self.proj_in(x)
        t_embed = self.time_encoder(time_embed)

        for i in range(0, len(self.main_blocks), 6):
            # 0. convnext
            x = self.main_blocks[i](x)
            # 1. linear
            x = self.main_blocks[i + 1](x)
            # 2. convnext
            x = self.main_blocks[i + 2](x)
            # 3. attn (Time)
            x = self.main_blocks[i + 3](k=t_embed, v=t_embed, q=x)[0]
            # 4. convnext
            x = self.main_blocks[i + 4](x)
            # 5. attention (Text)
            x = self.main_blocks[i + 5](k=text_embed, v=text_embed, q=x)[0]

        x = self.last_convnext(x)
        v = self.proj_out(x)
        return v

    def solve_midpoint(
        self: VectorFieldEstimator,
        x_t: torch.Tensor,
        t_i: torch.Tensor,
        t_f: torch.Tensor,
        **cond_vars: Any,
    ) -> torch.Tensor:
        if t_i.ndim == 0:
            t_i = t_i.view(1, 1, 1)
        if t_f.ndim == 0:
            t_f = t_f.view(1, 1, 1)
        dt = t_f - t_i
        # Midpoint ODE solver
        return x_t + dt * self(
            x_t + self(x_t, t_i, **cond_vars) * dt / 2, t_i + dt / 2, **cond_vars
        )
