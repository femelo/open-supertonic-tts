from __future__ import annotations
import torch
from torch import nn
from open_supertonic_tts.models.modules.components import (
    ConvNextBlock,
    MultiHeadRelativeAttention,
    FeedForwardBlock,
    StyleEncoderCrossAttention,
)


# ---------------------------------------------------------------------------
# Duration Predictor Style Encoder
# ---------------------------------------------------------------------------


class DPStyleEncoder(nn.Module):
    def __init__(
        self: DPStyleEncoder,
        input_dim: int = 144,
        embed_dim: int = 64,
        ffnet_dim: int = 256,
        n_style: int = 8,
        stl_dim: int = 16,
        n_cn_layers: int = 4,
        cn_scale: float | None = None,
        prototype_dim: int | None = 64,
        n_units: int | None = 64,
    ) -> None:
        """Sizes follow tts.json ``dp.style_encoder``: 8 prototypes of 64 dims,
        attention width 64 (2 heads × 32), output 8 × 16 (``style_value_dim``).
        Pass ``prototype_dim=None, n_units=None`` for the older all-16 layout.
        """
        super().__init__()
        self.proj_in = nn.Linear(input_dim, embed_dim)

        # ConvNext stack
        self.convnext = nn.ModuleList(
            [
                ConvNextBlock(
                    dim=embed_dim,
                    interm_dim=ffnet_dim,
                    scale=cn_scale or 1.0,
                    per_item_edge=True,
                )
                for _ in range(n_cn_layers)
            ]
        )

        self.style_token_layer = StyleEncoderCrossAttention(
            dim=embed_dim,
            stl_dim=stl_dim,
            n_style=n_style,
            n_heads=2,
            prototype_dim=prototype_dim,
            n_units=n_units,
        )

    def forward(
        self: DPStyleEncoder,
        x: torch.Tensor,
        msk: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (B, C, T) channels-first; msk: (B, 1, T) valid-frame mask or None
        if msk is not None:
            msk = msk.to(x.dtype)
        x = self.proj_in(x.transpose(1, 2)).transpose(1, 2)  # (B, embed_dim, T)
        for block in self.convnext:
            x = block(x, msk)
        return self.style_token_layer(x, msk)  # (B, T_y=8, C_y=16)

    def save(self: DPStyleEncoder, path: str) -> None:
        torch.save(self, path)

    @staticmethod
    def load(path: str, map_location: str = "cpu") -> "DPStyleEncoder":
        return torch.load(path, weights_only=False, map_location=map_location)


class DPTextEncoder(nn.Module):
    def __init__(
        self: DPTextEncoder,
        vocab_size=163,
        embed_dim: int = 64,
        ffnet_dim: int = 256,
        n_cn_layers: int = 6,
        n_attn_layers: int = 2,
        n_heads: int = 2,
        window_size: int = 4,
        cn_scale: float | None = None,
    ) -> None:
        super().__init__()
        self.char_embedder = nn.Embedding(vocab_size, embed_dim)
        self.sentence_token = nn.Parameter(torch.randn(1, embed_dim, 1))

        # ConvNext stack
        self.convnext = nn.ModuleList(
            [
                ConvNextBlock(
                    dim=embed_dim,
                    interm_dim=ffnet_dim,
                    scale=cn_scale or 1.0,
                )
                for _ in range(n_cn_layers)
            ]
        )

        # Transformer attention encoder
        self.attn_layers = nn.ModuleList(
            [
                MultiHeadRelativeAttention(
                    channels=embed_dim,
                    n_heads=n_heads,
                    window_size=window_size,
                )
                for _ in range(n_attn_layers)
            ]
        )
        self.norm_layers_1 = nn.ModuleList(
            [nn.LayerNorm(embed_dim, eps=1e-6) for _ in range(n_attn_layers)]
        )
        self.ffn_layers = nn.ModuleList(
            [FeedForwardBlock(embed_dim, ffnet_dim) for _ in range(n_attn_layers)]
        )
        self.norm_layers_2 = nn.ModuleList(
            [nn.LayerNorm(embed_dim, eps=1e-6) for _ in range(n_attn_layers)]
        )

        # Final projection (no bias)
        self.proj_out = nn.Conv1d(embed_dim, embed_dim, 1, bias=False)

    def _apply_layer_norm(
        self: DPTextEncoder,
        norm: nn.Module,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Apply LayerNorm to a (B, C, T) tensor."""
        return norm(x.transpose(1, 2)).transpose(1, 2)

    def forward(
        self: DPTextEncoder,
        txt_ids: torch.Tensor,
        txt_msk: torch.Tensor,
    ) -> torch.Tensor:
        """
        txt_ids: (B, T)          int64
        txt_msk: (B, 1, T)       float32

        returns utt_emb: (B, 64) float32
        """
        B = txt_ids.shape[0]

        # Character embeddings: (B, T, 64) → (B, 64, T)
        x = self.char_embedder(txt_ids).transpose(1, 2)
        x = x * txt_msk  # zero out padding

        # Prepend sentence token: (B, 64, T+1)
        utt_token = self.sentence_token.expand(B, -1, -1)
        x = torch.cat([utt_token, x], dim=2)

        # Full mask including sentence token position (always 1)
        full_mask = torch.cat(
            [
                torch.ones(B, 1, 1, device=x.device, dtype=x.dtype),
                txt_msk,
            ],
            dim=2,
        )  # (B, 1, T+1)

        # ConvNext blocks
        for block in self.convnext:
            x = block(x) * full_mask

        convnext_out = x  # save for big skip-connection

        # Attention mask: (B, 1, T+1, T+1)  — 1 where both positions are real
        attn_mask = full_mask.unsqueeze(2) * full_mask.unsqueeze(-1)

        # Attention encoder (post-norm, 2 layers)
        x = x * full_mask  # initial masking before attention

        for attn, norm1, ffn, norm2 in zip(
            self.attn_layers, self.norm_layers_1, self.ffn_layers, self.norm_layers_2
        ):
            x = self._apply_layer_norm(norm1, x + attn(x, attn_mask))
            x = self._apply_layer_norm(norm2, x + ffn(x, full_mask))

        # Big residual: add back convnext output
        x = x * full_mask + convnext_out

        # Extract sentence-token position and project
        utt_emb = x[:, :, 0:1]  # (B, 64, 1)
        utt_emb = self.proj_out(utt_emb)  # (B, 64, 1)  — no bias
        return utt_emb.reshape(B, -1)  # (B, 64)
