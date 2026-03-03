from __future__ import annotations
import torch
from torch import nn
from supertonic_tts.models.modules.components import (
    ConvNeXtBlock,
    CrossAttentionBlock,
    ConvNextLayerList,
    RelativeMultiHeadAttention,
    LinearLayerWrapper,
    NetLayerWrapper,
    LayerNormWrapper,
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
        self.attn_encoder = nn.ModuleDict(
            {
                "attn_layers": nn.ModuleList(
                    [
                        RelativeMultiHeadAttention(hidden_dim, num_heads=2)
                        for _ in range(4)
                    ]
                ),
                "norm_layers_1": nn.ModuleList(
                    [LayerNormWrapper(hidden_dim) for _ in range(4)]
                ),
                "ffn_layers": nn.ModuleList(
                    [
                        nn.ModuleDict(
                            {
                                "conv_1": nn.Conv1d(hidden_dim, intermediate_dim, 1),
                                "conv_2": nn.Conv1d(intermediate_dim, hidden_dim, 1),
                            }
                        )
                        for _ in range(4)
                    ]
                ),
                "norm_layers_2": nn.ModuleList(
                    [LayerNormWrapper(hidden_dim) for _ in range(4)]
                ),
            }
        )

    def forward(
        self: TextEncoder,
        txt_seq: torch.Tensor,
    ) -> torch.Tensor:
        x = self.text_embedder(txt_seq)
        x = self.convnext(x)

        for i in range(4):
            # Attention block
            res = x
            x = self.attn_encoder["attn_layers"][i](x)
            x = self.attn_encoder["norm_layers_1"][i](x + res)

            # FFN block
            res = x
            # x is (B, T, C) -> (B, C, T) for Conv1d
            x = x.transpose(1, 2)
            x = self.attn_encoder["ffn_layers"][i]["conv_1"](x)
            x = torch.nn.functional.gelu(x)
            x = self.attn_encoder["ffn_layers"][i]["conv_2"](x)
            x = x.transpose(1, 2)
            x = self.attn_encoder["norm_layers_2"][i](x + res)

        return x


class SpeechPromptedTextEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        # In ONNX, speech_prompted_text_encoder uses individual projection weights
        # but W_key/W_value weight initializers are MISSING (exported as MatMul nodes).
        # We'll use CrossAttentionBlock and rely on the loader's MatMul matcher.
        self.attention1 = CrossAttentionBlock(dim=hidden_dim, include_pos_params=False)
        self.attention2 = CrossAttentionBlock(dim=hidden_dim, include_pos_params=False)
        self.norm = LayerNormWrapper(hidden_dim)

    def forward(self, x: torch.Tensor, ref_embed: torch.Tensor) -> torch.Tensor:
        y, _ = self.attention1(k=ref_embed, v=ref_embed, q=x)
        y, _ = self.attention2(k=ref_embed, v=ref_embed, q=y + x)
        y = self.norm(y + x)
        return y
