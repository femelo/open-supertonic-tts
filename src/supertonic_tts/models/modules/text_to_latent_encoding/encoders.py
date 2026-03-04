from __future__ import annotations
import torch
from torch import nn
from supertonic_tts.models.modules.components import (
    ConvNeXtBlock,
    CrossAttentionBlock,
    ConvNextLayerList,
    LinearLayerWrapper,
    LayerNormWrapper,
    TransformerAttnEncoder,
)
from supertonic_tts.models.modules.text_embedder import TextEmbedder


class ReferenceEncoder(nn.Module):
    def __init__(
        self: ReferenceEncoder,
        input_dim: int = 128,
        hidden_dim: int = 128,
        intermediate_dim: int = 512,
        n_cn_layers: int = 6,
        cn_scale_init_value: float | None = None,
    ) -> None:
        super().__init__()
        self.proj_in = LinearLayerWrapper(input_dim, hidden_dim)
        cn_scale_init_value = cn_scale_init_value or 1 / n_cn_layers
        self.convnext = ConvNextLayerList(
            [
                ConvNeXtBlock(
                    dim=hidden_dim,
                    intermediate_dim=intermediate_dim,
                    scale_init_value=cn_scale_init_value,
                )
                for _ in range(n_cn_layers)
            ]
        )
        self.style_token_layer = nn.ModuleDict(
            {
                "attention1": CrossAttentionBlock(
                    dim=hidden_dim,
                    k_dim=hidden_dim,
                    v_dim=hidden_dim,
                    learnable_query_size=8,
                    include_pos_params=False,
                ),
                "attention2": CrossAttentionBlock(
                    dim=hidden_dim,
                    k_dim=hidden_dim,
                    v_dim=hidden_dim,
                    output_dim=hidden_dim,
                    include_pos_params=False,
                ),
            }
        )

    def forward(self: ReferenceEncoder, x: torch.Tensor) -> torch.Tensor:
        # x is ref_latent (B, T_ref, C_ref)
        x = self.proj_in(x)
        x = self.convnext(x)

        y, q = self.style_token_layer["attention1"](k=x, v=x, q=None)  # learnable query
        y, _ = self.style_token_layer["attention2"](
            k=x, v=x, q=y + q
        )  # (B, T_y=8, C_y=128)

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
        self.text_embedder = TextEmbedder(vocab_size=vocab_size, embed_dim=hidden_dim)
        cn_scale_init_value = cn_scale_init_value or 1 / n_cn_layers
        self.convnext = ConvNextLayerList(
            [
                ConvNeXtBlock(
                    dim=hidden_dim,
                    intermediate_dim=intermediate_dim,
                    scale_init_value=cn_scale_init_value,
                )
                for _ in range(n_cn_layers)
            ]
        )
        # Match ONNX hierarchy exactly
        self.attn_encoder = TransformerAttnEncoder(
            dim=hidden_dim, intermediate_dim=intermediate_dim, n_layers=4, rel_dim=64
        )

    def forward(
        self: TextEncoder,
        txt_seq: torch.Tensor,
        text_mask: torch.Tensor | None = None,  # (B, T)
    ) -> torch.Tensor:
        x = self.text_embedder(txt_seq)
        x = self.convnext(x)

        if text_mask is not None:
            x = x * text_mask.unsqueeze(2)  # (B, T, C)

        x = self.attn_encoder(x, keypadding_mask=text_mask)  # (B, T, C)
        return x


class SpeechPromptedTextEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.attention1 = CrossAttentionBlock(dim=hidden_dim, include_pos_params=False)
        self.attention2 = CrossAttentionBlock(dim=hidden_dim, include_pos_params=False)
        self.norm = LayerNormWrapper(hidden_dim)

    def forward(self, x: torch.Tensor, ref_embed: torch.Tensor) -> torch.Tensor:
        y, _ = self.attention1(k=ref_embed, v=ref_embed, q=x)
        y, _ = self.attention2(k=ref_embed, v=ref_embed, q=y + x)
        y = self.norm(y + x)
        return y
