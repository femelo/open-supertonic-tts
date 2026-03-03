from __future__ import annotations
import torch
from torch import nn

from supertonic_tts.models.modules.duration.encoders import DPReferenceEncoder, DPTextEncoder
from supertonic_tts.models.modules.duration.duration_estimator import DurationEstimator


class DurationPredictor(nn.Module):
    def __init__(
        self: DurationPredictor,
        input_dim: int = 144,
        hidden_dim: int = 64,
        ref_interm_dim: int = 256,
        ref_attn_dim: int = 16,
        ref_cn_layers: int = 4,
        utt_vocab_size: int = 256,
        utt_interm_dim: int = 256,
        utt_attn_dim: int = 256,
        utt_cn_layers: int = 6,
    ) -> None:
        super().__init__()
        self.ref_encoder: DPReferenceEncoder = DPReferenceEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            intermediate_dim=ref_interm_dim,
            attn_dim=ref_attn_dim,
            n_cn_layers=ref_cn_layers,
        )
        self.utt_encoder: DPTextEncoder = DPTextEncoder(
            vocab_size=utt_vocab_size,
            hidden_dim=hidden_dim,
            intermediate_dim=utt_interm_dim,
            attn_dim=utt_attn_dim,
            n_cn_layers=utt_cn_layers,
        )
        self.estimator: DurationEstimator = DurationEstimator(embed_dim=hidden_dim)

    def predict(
        self: DurationPredictor, x_ref: torch.Tensor, x_txt: torch.Tensor, text_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self(x_ref, x_txt, text_mask=text_mask).int()  # (B,)

    def forward(
        self: DurationPredictor, x_ref: torch.Tensor, x_txt: torch.Tensor, text_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        ref_embed = self.ref_encoder(x_ref)
        utt_embed = self.utt_encoder(x_txt, text_mask=text_mask)
        duration_pred = self.estimator(ref_embed, utt_embed)
        return duration_pred  # (B,)
