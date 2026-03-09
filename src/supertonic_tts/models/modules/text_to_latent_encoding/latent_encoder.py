from __future__ import annotations
import torch
from torch import nn

from supertonic_tts.models.modules.text_to_latent_encoding.batch_expander import (
    BatchExpander,
)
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
        txt_enc_hidden_dim: int = 128,
        txt_enc_interm_dim: int = 512,
        txt_enc_cn_layers: int = 6,
        vf_est_hidden_dim: int = 1024,
        vf_est_interm_dim: int = 4096,
        vf_est_blocks: int = 4,
        vf_est_cn_layers: int = 4,
        lref_embed_dim: int = 128,
        text_embed_dim: int = 128,
        batch_exp_factor: int = 4,
        prob_both_uncond: float = 0.05,
        prob_text_uncond: float = 0.01,
        sigma_min: float = 1e-8,
    ) -> None:
        super().__init__()
        self.style_encoder = ReferenceEncoder(
            input_dim=latent_dim,
            hidden_dim=ref_enc_hidden_dim,
            intermediate_dim=ref_enc_interm_dim,
            n_cn_layers=ref_enc_cn_layers,
        )
        self.text_encoder = TextEncoder(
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
        self.bat_expander: BatchExpander = BatchExpander(
            expansion_factor=batch_exp_factor,
            prob_both_uncond=prob_both_uncond,
            prob_text_uncond=prob_text_uncond,
            lref_embed_dim=lref_embed_dim,
            text_embed_dim=text_embed_dim,
        )
        self.alpha = 1.0 - sigma_min

    def encode_training_condition(
        self: LatentEncoder,
        x_lat: torch.Tensor,
        x_txt: torch.Tensor,
        txt_msk: torch.Tensor | None,
        size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lref_embed = self.style_encoder(x_lat)
        text_embed = self.text_encoder(x_txt, x_msk=txt_msk)
        text_embed = self.speech_prompted_text_encoder(
            text_embed,
            lref_embed,
            x_msk=txt_msk,
        )

        with torch.no_grad():
            B, T = size
            time_steps = torch.arange(0, T).to(x_txt.device)
            time_embed = time_steps[None, :, None].expand(B, -1, 1)

        return lref_embed, text_embed, time_embed

    def forward(
        self: LatentEncoder,
        x_lat: torch.Tensor,
        seg_mask: torch.Tensor,
        lat_mask: torch.Tensor,
        x_txt: torch.Tensor,
        txt_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _C = x_lat.size()
        lref_embed, text_embed, time_embed = self.encode_training_condition(
            x_lat[:, seg_mask, :],
            x_txt,
            txt_msk=txt_mask,
            size=(B, T),
        )
        # Sample latent vector and conditioning variables for flow matching
        z_1, z_0, t, lat_mask_aug, time_embed_aug, lref_embed_aug, text_embed_aug = (
            self.bat_expander.sample(
                x_lat, lat_mask, time_embed, lref_embed, text_embed
            )
        )
        z_t = (1.0 - self.alpha * t) * z_0 + t * z_1
        v_hat = self.vector_field(
            z_t,
            mask=lat_mask_aug,
            time_embed=time_embed_aug,
            text_embed=text_embed_aug,
            lref_embed=lref_embed_aug,
        )
        dz_t = z_t - self.alpha * z_0

        # Invert mask to avoid leaking information through style encoding
        seg_mask = torch.logical_not(seg_mask)
        return v_hat[:, seg_mask, :], dz_t[:, seg_mask, :]

    def encode_inference_condition(
        self: LatentEncoder,
        x_txt: torch.Tensor,
        txt_msk: torch.Tensor | None,
        lref_embed: torch.Tensor,
        size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        text_embed = self.text_encoder(x_txt, x_msk=txt_msk)
        text_embed = self.speech_prompted_text_encoder(
            text_embed,
            lref_embed,
            x_msk=txt_msk,
        )

        B, T = size
        time_steps = torch.arange(0, T).to(x_txt.device)
        time_embed = time_steps[None, :, None].expand(B, -1, 1)

        return lref_embed, text_embed, time_embed

    def predict(
        self: LatentEncoder,
        x_txt: torch.Tensor,
        txt_mask: torch.Tensor | None,
        ref_embed: torch.Tensor,
        lat_mask: torch.Tensor,
        n_steps: int = 10,
    ) -> torch.Tensor:
        with torch.no_grad():
            B = x_txt.size(0)
            T = lat_mask.size(1)
            lref_embed, text_embed, time_embed = self.encode_inference_condition(
                x_txt,
                txt_msk=txt_mask,
                lref_embed=ref_embed,
                size=(B, T),
            )
            z = torch.randn(B, T, self.vector_field.input_dim).to(x_txt.device)
            time_steps = torch.linspace(0, 1, n_steps + 1).to(x_txt.device)

            cond_vars = {
                "time_embed": time_embed,
                "text_embed": text_embed,
                "lref_embed": lref_embed,
            }

            for i in range(n_steps):
                z = self.vector_field.solve_midpoint(
                    z,
                    time_steps[i],
                    time_steps[i + 1],
                    mask=lat_mask,
                    **cond_vars,
                )
            z *= lat_mask.unsqueeze(2)
        return z
