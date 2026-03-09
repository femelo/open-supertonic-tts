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
    LinearLayerWrapper,
    LayerNormWrapper,
)


class AttentionConditioningBlock(nn.Module):
    def __init__(
        self: AttentionConditioningBlock,
        in_dim: int,
        attn_dim: int,
        k_dim: int,
        v_dim: int,
        n_heads: int = 4,
        use_pos_embed: bool = False,
    ) -> None:
        super().__init__()
        # Primary attribute for the attention mechanism
        self.attn = CrossAttentionBlock(
            dim=attn_dim,
            q_dim=in_dim,
            k_dim=k_dim,
            v_dim=v_dim,
            output_dim=in_dim,
            n_heads=n_heads,
            use_pos_embed=use_pos_embed,
            use_residual=False,  # Residual is handled by the block itself
        )
        self.norm = LayerNormWrapper(in_dim)

    @property
    def attention(self: AttentionConditioningBlock) -> CrossAttentionBlock:
        """Alias for ONNX naming compatibility where some blocks use 'attention'."""
        return self.attn

    def forward(
        self: AttentionConditioningBlock,
        x: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        res = x
        x = self.attn(k=k, v=v, q=x, attn_mask=attn_mask, **kwargs)
        x = self.norm(x + res)
        return x


class TimeConditioningBlock(nn.Module):
    def __init__(self: TimeConditioningBlock, in_dim: int, out_dim: int) -> None:
        super().__init__()
        # Match ONNX: main_blocks.1.linear.linear.weight
        self.linear = LinearLayerWrapper(in_dim, out_dim)

    def forward(self: TimeConditioningBlock, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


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
        self.time_encoder = TimeEncoder(
            embed_dim=time_embed_dim, hidden_dim=time_hidden_dim
        )

        # main_blocks is a flat list of components indexed 0 to 23
        self.main_blocks = nn.ModuleList()
        for i in range(n_blocks):
            # 0. Dilated ConvNext (dilated list)
            self.main_blocks.append(
                ConvNextLayerList(
                    [
                        DilatedConvNeXtBlock(
                            dim=hidden_dim,
                            intermediate_dim=intermediate_dim,
                            dilation=2**j,
                            kernel_size=5,
                        )
                        for j in range(n_cn_layers)
                    ]
                )
            )
            # 1. Time conditioning (Linear)
            self.main_blocks.append(TimeConditioningBlock(time_embed_dim, hidden_dim))
            # 2. ConvNext (single block)
            self.main_blocks.append(
                ConvNextLayerList(
                    [ConvNeXtBlock(dim=hidden_dim, intermediate_dim=intermediate_dim)]
                )
            )
            # 3. Text conditioning (with RoPE)
            self.main_blocks.append(
                AttentionConditioningBlock(
                    in_dim=hidden_dim,
                    attn_dim=256,
                    k_dim=text_embed_dim,
                    v_dim=text_embed_dim,
                    n_heads=4,
                    use_pos_embed=True,
                )
            )
            # 4. ConvNext (single block)
            self.main_blocks.append(
                ConvNextLayerList(
                    [ConvNeXtBlock(dim=hidden_dim, intermediate_dim=intermediate_dim)]
                )
            )
            # 5. Reference conditioning
            self.main_blocks.append(
                AttentionConditioningBlock(
                    in_dim=hidden_dim,
                    attn_dim=256,
                    k_dim=lref_embed_dim,
                    v_dim=lref_embed_dim,
                    n_heads=4,
                    use_pos_embed=False,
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
        mask: torch.Tensor | None,
        time_embed: torch.Tensor,
        text_embed: torch.Tensor,
        lref_embed: torch.Tensor,
    ) -> torch.Tensor:
        x = self.proj_in(x)
        time_embed = self.time_encoder(time_embed)

        for i in range(0, len(self.main_blocks), 6):
            # 0. Dilated ConvNext
            x = self.main_blocks[i](x)
            # 1. Time conditioning
            x += self.main_blocks[i + 1](time_embed)
            # 2. ConvNext
            x = self.main_blocks[i + 2](x)
            # 3. Text conditioning
            x = self.main_blocks[i + 3](x=x, k=text_embed, v=text_embed, attn_mask=mask)
            # 4. ConvNext
            x = self.main_blocks[i + 4](x)
            # 5. Reference conditioning
            x = self.main_blocks[i + 5](x=x, k=lref_embed, v=lref_embed, attn_mask=mask)

        x = self.last_convnext(x)
        v = self.proj_out(x)
        return v

    def solve_midpoint(
        self: VectorFieldEstimator,
        x_t: torch.Tensor,
        t_i: torch.Tensor,
        t_f: torch.Tensor,
        mask: torch.Tensor | None,
        **cond_vars: Any,
    ) -> torch.Tensor:
        if t_i.ndim == 0:
            t_i = t_i.view(1, 1, 1)
        if t_f.ndim == 0:
            t_f = t_f.view(1, 1, 1)
        dt = t_f - t_i
        # Midpoint ODE solver
        return x_t + dt * self(
            x_t + self(x_t, t_i, mask=mask, **cond_vars) * dt / 2,
            t_i + dt / 2,
            mask=mask,
            **cond_vars,
        )
