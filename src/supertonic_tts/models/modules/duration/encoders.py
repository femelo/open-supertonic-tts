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


class DPReferenceEncoder(nn.Module):
    def __init__(
        self: DPReferenceEncoder,
        input_dim: int = 144,
        hidden_dim: int = 64,
        intermediate_dim: int = 256,
        attn_dim: int = 16,
        n_cn_layers: int = 4,
        cn_scale_init_value: float | None = None,
    ) -> None:
        super().__init__()
        # In ONNX duration_predictor, there is NO style_encoder!
        # It seems the duration predictor only uses the sentence_encoder.
        # But our SpeechGenerator expects a style_encoder.
        # Let's keep it but it might not load any weights from duration_predictor.onnx
        self.proj_in = LinearLayerWrapper(input_dim, hidden_dim)
        cn_scale_init_value = cn_scale_init_value or 1 / n_cn_layers
        self.convnext = ConvNextLayerList(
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
        self.style_token_layer = nn.ModuleDict(
            {
                "attention1": CrossAttentionBlock(
                    dim=attn_dim,
                    k_dim=hidden_dim,
                    v_dim=hidden_dim,
                    learnable_query_size=8,
                    include_pos_params=False,
                ),
                "attention2": CrossAttentionBlock(
                    dim=attn_dim,
                    k_dim=hidden_dim,
                    v_dim=hidden_dim,
                    output_dim=attn_dim,
                    include_pos_params=False,
                ),
            }
        )

    def forward(self: DPReferenceEncoder, x: torch.Tensor) -> torch.Tensor:
        x = self.proj_in(x)
        x = self.convnext(x)

        y, q = self.style_token_layer["attention1"](k=x, v=x, q=None)  # learnable query
        y, _ = self.style_token_layer["attention2"](
            k=x, v=x, q=y + q
        )  # (B, T_y=8, C_y=16)

        # Stack over channel dimension
        y = torch.cat(torch.split(y, split_size_or_sections=1, dim=1), dim=2).squeeze(
            1
        )  # (B, C=128)

        return y


class DPTextEncoder(nn.Module):
    def __init__(
        self: DPTextEncoder,
        vocab_size: int = 256,
        hidden_dim: int = 64,
        intermediate_dim: int = 256,
        attn_dim: int = 64,  # Matches hidden_dim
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
                    kernel_size=5,
                )
                for _ in range(n_cn_layers)
            ]
        )
        self.sentence_token = nn.Parameter(torch.randn(hidden_dim))

        # Match ONNX exactly: tts.dp.sentence_encoder.attn_encoder.attn_layers.0...
        self.attn_encoder = nn.ModuleDict(
            {
                "attn_layers": nn.ModuleList(
                    [
                        RelativeMultiHeadAttention(hidden_dim, num_heads=2, rel_dim=32)
                        for _ in range(2)
                    ]
                ),
                "norm_layers_1": nn.ModuleList(
                    [LayerNormWrapper(hidden_dim) for _ in range(2)]
                ),
                "ffn_layers": nn.ModuleList(
                    [
                        nn.ModuleDict(
                            {
                                "conv_1": nn.Conv1d(hidden_dim, intermediate_dim, 1),
                                "conv_2": nn.Conv1d(intermediate_dim, hidden_dim, 1),
                            }
                        )
                        for _ in range(2)
                    ]
                ),
                "norm_layers_2": nn.ModuleList(
                    [LayerNormWrapper(hidden_dim) for _ in range(2)]
                ),
            }
        )
        self.proj_out = NetLayerWrapper(hidden_dim, hidden_dim, bias=False)

    def forward(
        self: DPTextEncoder,
        txt_seq: torch.Tensor,  # vectorized text (B, T, C)
        text_mask: torch.Tensor | None = None,  # (B, 1, T)
    ) -> torch.Tensor:
        x = self.text_embedder(txt_seq)
        x = self.convnext(x)

        if text_mask is not None:
            x = x * text_mask.transpose(1, 2)

        # Append sentence token
        batch_size = x.size(0)
        utt_token_expanded = self.sentence_token.reshape(1, 1, -1).expand(
            batch_size, -1, -1
        )
        x = torch.cat((utt_token_expanded, x), dim=1)  # (B, T + 1, D)

        if text_mask is not None:
            full_mask = torch.ones((batch_size, x.size(1)), device=x.device)
            full_mask[:, 1:] = text_mask.squeeze(1)
            key_padding_mask = full_mask == 0
        else:
            key_padding_mask = None

        for i in range(2):
            res = x
            x = self.attn_encoder["attn_layers"][i](
                x, key_padding_mask=key_padding_mask
            )
            x = self.attn_encoder["norm_layers_1"][i](x + res)

            res = x
            x = x.transpose(1, 2)
            x = self.attn_encoder["ffn_layers"][i]["conv_1"](x)
            x = torch.nn.functional.gelu(x)
            x = self.attn_encoder["ffn_layers"][i]["conv_2"](x)
            x = x.transpose(1, 2)
            x = self.attn_encoder["norm_layers_2"][i](x + res)

        y = self.proj_out(x[:, 0, :])  # (B, D=64)

        return y
