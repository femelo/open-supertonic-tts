from __future__ import annotations
import torch
from torch import nn

from supertonic_tts.models.modules.text_to_latent_encoding.vector_field_estimator import (
    VectorFieldEstimator,
)
from supertonic_tts.models.modules.text_to_latent_encoding.encoders import (
    ReferenceEncoder,
    TextEncoder,
    SpeechPromptedTextEncoder,
)


class LatentEncoder(nn.Module):
    def __init__(
        self: LatentEncoder,
        latent_dim: int = 144,
        ref_enc_hidden_dim: int = 128,
        ref_enc_interm_dim: int = 512,
        ref_enc_cn_layers: int = 6,
        txt_enc_vocab_size: int = 256,
        txt_enc_hidden_dim: int = 128,
        txt_enc_interm_dim: int = 512,
        txt_enc_cn_layers: int = 6,
        vf_est_hidden_dim: int = 1024,
        vf_est_interm_dim: int = 4096,
        vf_est_blocks: int = 4,
        vf_est_cn_layers: int = 4,
        lref_embed_dim: int = 128,
        text_embed_dim: int = 128,
    ) -> None:
        super().__init__()
        self.style_encoder = ReferenceEncoder(
            input_dim=latent_dim,
            hidden_dim=ref_enc_hidden_dim,
            intermediate_dim=ref_enc_interm_dim,
            n_cn_layers=ref_enc_cn_layers,
        )
        self.text_encoder = TextEncoder(
            vocab_size=txt_enc_vocab_size,
            hidden_dim=txt_enc_hidden_dim,
            intermediate_dim=txt_enc_interm_dim,
            n_cn_layers=txt_enc_cn_layers,
        )
        self.speech_prompted_text_encoder = SpeechPromptedTextEncoder(
            hidden_dim=text_embed_dim
        )
        self.vector_field = VectorFieldEstimator(
            input_dim=latent_dim,
            hidden_dim=vf_est_hidden_dim,
            intermediate_dim=vf_est_interm_dim,
            n_blocks=vf_est_blocks,
            n_cn_layers=vf_est_cn_layers,
            lref_embed_dim=lref_embed_dim,
            text_embed_dim=text_embed_dim,
        )

    def encode_condition(
        self: LatentEncoder,
        x_ref: torch.Tensor,
        x_txt: torch.Tensor,
        text_mask: torch.Tensor | None,
        seq_len: int,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lref_embed = self.style_encoder(x_ref)
        text_embed = self.text_encoder(x_txt, text_mask=text_mask)
        text_embed = self.speech_prompted_text_encoder(text_embed, lref_embed)

        time_steps = torch.linspace(0, 1, seq_len).to(x_ref.device)
        time_embed = time_steps[None, :, None].expand(batch_size, -1, 1)

        return lref_embed, text_embed, time_embed

    def forward(
        self: LatentEncoder,
        x_ref: torch.Tensor,
        x_txt: torch.Tensor,
        text_mask: torch.Tensor | None,
        x_lat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _C = x_lat.size()
        lref_embed, text_embed, time_embed = self.encode_condition(x_ref, x_txt, text_mask, T, B)

        v_hat = self.vector_field(x_lat, time_embed, text_embed, lref_embed)
        dx_t = v_hat

        return v_hat, dx_t

    def predict(
        self: LatentEncoder,
        x_ref: torch.Tensor,
        x_txt: torch.Tensor,
        text_mask: torch.Tensor | None,
        latent_length: torch.Tensor,
        latent_mask: torch.Tensor,
        n_steps: int = 10,
    ) -> torch.Tensor:
        batch_size = x_ref.size(0)
        seq_len = int(latent_length.max().item())
        lref_embed, text_embed, _ = self.encode_condition(
            x_ref, x_txt, text_mask, seq_len, batch_size
        )
        x = torch.randn(batch_size, seq_len, self.vector_field.input_dim).to(x_ref.device)
        time_steps = torch.linspace(0, 1, n_steps + 1).to(x_ref.device)

        cond_vars = {
            "text_embed": text_embed,
            "lref_embed": lref_embed,
        }

        with torch.no_grad():
            for i in range(n_steps):
                x = self.vector_field.solve_midpoint(
                    x,
                    time_steps[i],
                    time_steps[i + 1],
                    **cond_vars,
                )
        return x * latent_mask.unsqueeze(-1)
