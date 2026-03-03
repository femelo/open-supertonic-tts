from __future__ import annotations
import torch
from torch import nn
from supertonic_tts.models.modules.components import ConvNeXtBlock, CrossAttentionBlock
from supertonic_tts.models.modules.text_embedder import TextEmbedder


class ReferenceEncoder(nn.Module):
    def __init__(
        self: ReferenceEncoder,
        input_dim: int = 144,
        hidden_dim: int = 128,
        intermediate_dim: int = 512,
        n_cn_layers: int = 6,
        cn_scale_init_value: float | None = None,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, hidden_dim)
        cn_scale_init_value = cn_scale_init_value or 1 / n_cn_layers
        self.cn_layers = nn.ModuleList(
            [
                ConvNeXtBlock(
                    dim=hidden_dim,
                    intermediate_dim=intermediate_dim,
                    scale_init_value=cn_scale_init_value,
                    kernel_size=5,
                )
                for _ in range(n_cn_layers)
            ]
        )
        self.cross_attn1 = CrossAttentionBlock(hidden_dim, learnable_query_size=50)
        self.cross_attn2 = CrossAttentionBlock(hidden_dim)

    def forward(self: ReferenceEncoder, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)

        for conv_block in self.cn_layers:
            x = conv_block(x)

        y, q = self.cross_attn1(k=x, v=x, q=None)  # learnable query
        y, _ = self.cross_attn2(k=x, v=x, q=y + q)

        return y


class TextEncoder(nn.Module):
    def __init__(
        self: TextEncoder,
        vocab_size: int = 256,
        hidden_dim: int = 128,
        intermediate_dim: int = 512,
        n_cn_layers: int = 6,
        cn_scale_init_value: float | None = None,
    ) -> None:
        super().__init__()
        self.embedder = TextEmbedder(vocab_size=vocab_size, embed_dim=hidden_dim)
        cn_scale_init_value = cn_scale_init_value or 1 / n_cn_layers
        self.cn_layers = nn.ModuleList(
            [
                ConvNeXtBlock(
                    dim=hidden_dim,
                    intermediate_dim=intermediate_dim,
                    scale_init_value=cn_scale_init_value,
                    kernel_size=5,
                )
                for _ in range(n_cn_layers)
            ]
        )
        self.self_attn = nn.MultiheadAttention(
            hidden_dim, num_heads=4, batch_first=True
        )
        self.cross_attn1 = CrossAttentionBlock(hidden_dim)
        self.cross_attn2 = CrossAttentionBlock(hidden_dim)

    def forward(
        self: TextEncoder,
        txt_seq: torch.Tensor,    # (B, T, C)
        ref_embed: torch.Tensor,  # (B, T_ref=50, C_ref=128)
        text_mask: torch.Tensor | None = None, # (B, 1, T)
    ) -> torch.Tensor:
        x = self.embedder(txt_seq)

        for conv_block in self.cn_layers:
            x = conv_block(x)
        
        if text_mask is not None:
             x = x * text_mask.transpose(1, 2)

        if text_mask is not None:
             # key_padding_mask: (B, T). True means masked.
             key_padding_mask = text_mask.squeeze(1) == 0
             # attn_mask for cross_attn1/2: (B, T_q, T_k)
             # q is x (T tokens), k is ref_embed (always valid 50 tokens)
             # So we don't need attn_mask for cross_attn unless we mask q.
             # In helper.py, text_mask is used in text_encoder.
        else:
             key_padding_mask = None

        x_attn, _ = self.self_attn(q=x, k=x, v=x, key_padding_mask=key_padding_mask)
        x = x + x_attn # residual as per typical transformer block
        
        y, _ = self.cross_attn1(k=ref_embed, v=ref_embed, q=x)
        y, _ = self.cross_attn2(k=ref_embed, v=ref_embed, q=y + x)
        y += x

        if text_mask is not None:
            y = y * text_mask.transpose(1, 2)

        return y
