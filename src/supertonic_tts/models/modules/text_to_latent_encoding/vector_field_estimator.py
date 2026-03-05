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
    NetLayerWrapper,
)


class VectorFieldEstimator(nn.Module):
    def __init__(
        self: VectorFieldEstimator,
        input_dim: int = 144,
        hidden_dim: int = 512,
        intermediate_dim: int = 1024,
        n_blocks: int = 4,
        n_cn_layers: int = 4,
        time_hidden_dim: int = 256,
        time_embed_dim: int = 64,
        text_embed_dim: int = 256,
        lref_embed_dim: int = 256,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        # ONNX: tts.ttl.vector_field.proj_in.net.weight
        self.proj_in = NetLayerWrapper(input_dim, hidden_dim, bias=True)
        self.time_encoder = TimeEncoder(embed_dim=time_embed_dim, hidden_dim=time_hidden_dim)

        # main_blocks is a flat list of components indexed 0 to 23
        self.main_blocks = nn.ModuleList()
        for i in range(n_blocks):
            # 1. Dilated ConvNext (dilated list)
            self.main_blocks.append(
                ConvNextLayerList(
                    [
                        DilatedConvNeXtBlock(
                            dim=hidden_dim,
                            intermediate_dim=intermediate_dim,
                            dilation=2 ** j,
                            kernel_size=5,
                        )
                        for j in range(n_cn_layers)
                    ]
                )
            )
            # 2. Time conditioning (Linear)
            self.main_blocks.append(
                NetLayerWrapper(time_embed_dim, hidden_dim, bias=True)
            )
            # 3. ConvNext (single block)
            self.main_blocks.append(
                ConvNextLayerList(
                    [ConvNeXtBlock(dim=hidden_dim, intermediate_dim=intermediate_dim)]
                )
            )
            # 4. Text conditioning
            self.main_blocks.append(
                CrossAttentionBlock(
                    dim=hidden_dim,
                    k_dim=text_embed_dim,
                    v_dim=text_embed_dim,
                    layer_norm=True,
                    n_heads=4,
                    use_residual=True,
                    use_pos_embed=True,
                    rotary_base=10000,
                    rotary_scale=1.0,
                )
            )
            # 5. ConvNext (single block)
            self.main_blocks.append(
                ConvNextLayerList(
                    [ConvNeXtBlock(dim=hidden_dim, intermediate_dim=intermediate_dim)]
                )
            )
            # 6. Reference conditioning
            self.main_blocks.append(
                NetLayerWrapper(lref_embed_dim, hidden_dim, bias=True)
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
        time_embed = self.time_encoder(time_embed)

        for i in range(0, len(self.main_blocks), 6):
            # 1. Dilated ConvNext (dilated list)
            x = self.main_blocks[i](x)
            # 2. Time conditioning
            x += self.main_blocks[i + 1](time_embed)
            # 3. ConvNext
            x = self.main_blocks[i + 2](x)
            # 4. Text conditioning
            x = self.main_blocks[i + 3](k=text_embed, v=text_embed, q=x)
            # 5. ConvNext
            x = self.main_blocks[i + 4](x)
            # 6. Reference conditioning
            x += self.main_blocks[i + 5](lref_embed)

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
