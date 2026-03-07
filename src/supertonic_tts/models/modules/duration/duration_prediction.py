from __future__ import annotations
import torch
from torch import nn

from supertonic_tts.models.modules.duration.encoders import (
    DPReferenceEncoder,
    DPTextEncoder,
)
from supertonic_tts.models.modules.duration.duration_estimator import DurationEstimator


class DurationPredictor(nn.Module):
    def __init__(
        self: DurationPredictor,
        input_dim: int = 144,
        hidden_dim: int = 64,
        intermediate_dim: int = 256,
        attn_dim: int = 16,
        n_cn_layers: int = 4,
        txt_hidden_dim: int = 64,
        txt_interm_dim: int = 256,
        txt_attn_dim: int = 32,
        txt_cn_layers: int = 6,
    ) -> None:
        super().__init__()
        self.style_encoder = DPReferenceEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            attn_dim=attn_dim,
            n_cn_layers=n_cn_layers,
        )
        self.sentence_encoder = DPTextEncoder(
            hidden_dim=txt_hidden_dim,
            intermediate_dim=txt_interm_dim,
            attn_dim=txt_attn_dim,
            n_cn_layers=txt_cn_layers,
        )
        self.estimator = DurationEstimator(
            ref_embed_dim=128,  # Output dim of DPReferenceEncoder (8 * 16)
            utt_embed_dim=64,  # Output dim of DPTextEncoder
            embed_dim=128,     # hidden dim of estimator
        )

    def forward(
        self: DurationPredictor,
        x_lat: torch.Tensor,
        x_txt: torch.Tensor,
        txt_mask: torch.Tensor | None = None,  # (B, T)
    ) -> torch.Tensor:
        ref_embed = self.style_encoder(x_lat)
        utt_embed = self.sentence_encoder(x_txt, x_msk=txt_mask)
        duration_pred = self.estimator(ref_embed, utt_embed)
        return duration_pred  # (B,)
    
    def predict(
        self: DurationPredictor,
        x_txt: torch.Tensor,
        txt_mask: torch.Tensor | None,  # (B, T)
        ref_embed: torch.Tensor,
    ) -> torch.Tensor:
        utt_embed = self.sentence_encoder.predict(x_txt, x_msk=txt_mask)
        duration_pred = self.estimator.predict(utt_embed, ref_embed)
        return duration_pred
