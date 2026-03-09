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
        input_dim: int = 256,
        hidden_dim: int = 256,
        intermediate_dim: int = 1024,
        style_ref_len: int = 50,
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
        self.style_query = nn.Parameter(torch.randn(1, style_ref_len, hidden_dim))
        self.style_token_layer = nn.ModuleDict(
            {
                "attention1": CrossAttentionBlock(
                    dim=hidden_dim,
                    k_dim=hidden_dim,
                    v_dim=hidden_dim,
                    use_residual=False,
                    use_pos_embed=False,
                ),
                "attention2": CrossAttentionBlock(
                    dim=hidden_dim,
                    k_dim=hidden_dim,
                    v_dim=hidden_dim,
                    output_dim=hidden_dim,
                    use_residual=False,
                    use_pos_embed=False,
                ),
            }
        )

    @property
    def style_ref(self: ReferenceEncoder) -> torch.Tensor:
        return self.style_query.detach()

    def forward(
        self: ReferenceEncoder,
        x: torch.Tensor,
    ) -> torch.Tensor:
        # x is ref_latent (B, T_ref, C_ref)
        x = self.proj_in(x)
        x = self.convnext(x)
        q = self.style_query
        y = self.style_token_layer["attention1"](k=x, v=x, q=q)
        y = self.style_token_layer["attention2"](
            k=x, v=x, q=y + q
        )  # (B, T_y=8, C_y=256)

        return y


class TextEncoder(nn.Module):
    def __init__(
        self: TextEncoder,
        hidden_dim: int = 256,
        intermediate_dim: int = 1024,
        n_cn_layers: int = 6,
        cn_scale_init_value: float | None = None,
    ) -> None:
        super().__init__()
        self.text_embedder = TextEmbedder(embed_dim=hidden_dim)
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
            dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            n_heads=4,
            n_layers=4,
            rel_dim=64,
            p_dropout=0.1,
        )

    def forward(
        self: TextEncoder,
        x_txt: torch.Tensor,
        x_msk: torch.Tensor | None = None,  # (B, T)
    ) -> torch.Tensor:
        x = self.text_embedder(x_txt)  # (B, T, C)
        x = self.convnext(x)

        if x_msk is not None:
            x = x * x_msk.unsqueeze(2)  # (B, T, C)

        x = self.attn_encoder(x, key_padding_mask=x_msk)  # (B, T, C)
        return x


class SpeechPromptedTextEncoder(nn.Module):
    def __init__(
        self: SpeechPromptedTextEncoder, hidden_dim: int = 256
    ) -> None:
        super().__init__()
        self.attention1 = CrossAttentionBlock(
            dim=hidden_dim,
            use_residual=False,
            use_pos_embed=False,
        )
        self.attention2 = CrossAttentionBlock(
            dim=hidden_dim,
            use_residual=False,
            use_pos_embed=False,
        )
        self.norm = LayerNormWrapper(hidden_dim)

    def forward(
        self: SpeechPromptedTextEncoder,
        x: torch.Tensor,
        ref_embed: torch.Tensor,
        x_msk: torch.Tensor | None = None,
    ) -> torch.Tensor:
        y = self.attention1(k=ref_embed, v=ref_embed, q=x, attn_mask=x_msk)
        y = self.attention2(k=ref_embed, v=ref_embed, q=y + x, attn_mask=x_msk)
        y = self.norm(y + x)
        return y
