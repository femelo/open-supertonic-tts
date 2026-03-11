from __future__ import annotations
import torch
from torch import nn
from supertonic_tts.models.modules.components import (
    ConvNeXtBlock,
    CrossAttentionBlock,
    ConvNextLayerList,
    TransformerAttnEncoder,
    LinearLayerWrapper,
    NetLayerWrapper,
)
from supertonic_tts.models.modules.text_embedder import TextEmbedder


class DPReferenceEncoder(nn.Module):
    def __init__(
        self: DPReferenceEncoder,
        input_dim: int = 144,
        hidden_dim: int = 64,
        intermediate_dim: int = 256,
        style_ref_len: int = 8,
        attn_dim: int = 16,
        n_cn_layers: int = 4,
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
                    kernel_size=5,
                )
                for _ in range(n_cn_layers)
            ]
        )
        self.style_query = nn.Parameter(torch.randn(1, style_ref_len, attn_dim))
        self.style_token_layer = nn.ModuleDict(
            {
                "attention1": CrossAttentionBlock(
                    dim=attn_dim,
                    k_dim=hidden_dim,
                    v_dim=hidden_dim,
                    use_residual=False,
                    use_pos_embed=False,
                ),
                "attention2": CrossAttentionBlock(
                    dim=attn_dim,
                    k_dim=hidden_dim,
                    v_dim=hidden_dim,
                    output_dim=attn_dim,
                    use_residual=False,
                    use_pos_embed=False,
                ),
            }
        )

    @property
    def style_ref(self: DPReferenceEncoder) -> torch.Tensor:
        return self.style_query.detach()

    def forward(
        self: DPReferenceEncoder,
        x: torch.Tensor,
        x_ref: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.proj_in(x)
        x = self.convnext(x)
        q = self.style_query.expand(x.size(0), -1, -1)
        y = self.style_token_layer["attention1"](k=x, v=x, q=q)
        y = self.style_token_layer["attention2"](
            k=x, v=x, q=y + q
        )  # (B, T_y=8, C_y=16)

        return y


class DPTextEncoder(nn.Module):
    def __init__(
        self: DPTextEncoder,
        hidden_dim: int = 64,
        intermediate_dim: int = 256,
        attn_dim: int = 32,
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
                    kernel_size=5,
                )
                for _ in range(n_cn_layers)
            ]
        )
        self.sentence_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        # self.attn_encoder = nn.TransformerEncoder(
        #     nn.TransformerEncoderLayer(
        #         d_model=hidden_dim,
        #         nhead=2,
        #         dim_feedforward=intermediate_dim,
        #         batch_first=True,
        #         dropout=0.0,
        #     ),
        #     num_layers=2,
        # )
        self.attn_encoder = TransformerAttnEncoder(
            dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            n_heads=2,
            n_layers=2,
            rel_dim=attn_dim,
            p_dropout=0.0,
        )
        self.proj_out = NetLayerWrapper(hidden_dim, hidden_dim, bias=False)

    def forward(
        self: DPTextEncoder,
        x_txt: torch.Tensor,  # vectorized text (B, T, C)
        x_msk: torch.Tensor | None = None,  # (B, T)
    ) -> torch.Tensor:
        x = self.text_embedder(x_txt)  # (B, T, C)
        x = self.convnext(x)

        if x_msk is not None:
            x = x * x_msk.unsqueeze(2)  # (B, T, C)

        # Append sentence token
        batch_size = x.size(0)
        utt_token_expanded = self.sentence_token.expand(
            batch_size, -1, -1
        )
        x = torch.cat((utt_token_expanded, x), dim=1)  # (B, T + 1, D)

        if x_msk is not None:
            full_mask = torch.ones((batch_size, x.size(1)), device=x.device)
            full_mask[:, 1:] = x_msk.squeeze(1)
            src_mask = full_mask == 0
        else:
            src_mask = None

        x = self.attn_encoder(x, src_key_padding_mask=src_mask)
        y = self.proj_out(x[:, 0, :])  # (B, D=64)

        return y

    def predict(
        self: DPTextEncoder,
        x_txt: torch.Tensor,  # vectorized text (B, T, C)
        x_msk: torch.Tensor | None = None,  # (B, T)
    ) -> torch.Tensor:
        with torch.no_grad():
            y = self.forward(x_txt, x_msk)
        return y
