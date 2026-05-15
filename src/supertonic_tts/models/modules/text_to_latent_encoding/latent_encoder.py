from __future__ import annotations
import os
import torch
from torch import nn

from supertonic_tts.models.modules.text_to_latent_encoding.batch_expander import (
    BatchExpander,
)
from supertonic_tts.models.modules.text_to_latent_encoding.vector_field_estimator import (
    VectorFieldEstimator,
)
from supertonic_tts.models.modules.text_to_latent_encoding.encoders import (
    TTLStyleEncoder,
    TTLTextEncoder,
)


class TextToLatentWrapper(nn.Module):
    TE_ONNX_FILE: str = "text_encoder.onnx"
    VE_ONNX_FILE: str = "vector_estimator.onnx"

    def __init__(
        self: TextToLatentWrapper,
        latent_dim: int = 144,
        stl_enc_hidden_dim: int = 256,
        stl_enc_interm_dim: int = 1024,
        stl_enc_n_style: int = 50,
        stl_enc_stl_dim: int = 256,
        stl_enc_cn_layers: int = 6,
        txt_enc_vocab_size: int = 163,
        txt_enc_hidden_dim: int = 128,
        txt_enc_interm_dim: int = 512,
        txt_enc_cn_layers: int = 6,
        txt_enc_attn_layers: int = 4,
        txt_enc_attn_heads: int = 4,
        txt_enc_window_size: int = 4,
        vf_est_hidden_dim: int = 512,
        vf_est_interm_dim: int = 1024,
        vf_est_blocks: int = 4,
        vf_est_cn_layers: int = 4,
        vf_time_emb_dim: int = 64,
        batch_exp_factor: int = 4,
        prob_both_uncond: float = 0.05,
        prob_text_uncond: float = 0.01,
        sigma_min: float = 1e-8,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.style_encoder = TTLStyleEncoder(
            input_dim=latent_dim,
            embed_dim=stl_enc_hidden_dim,
            ffnet_dim=stl_enc_interm_dim,
            n_style=stl_enc_n_style,
            stl_dim=stl_enc_stl_dim,
            n_cn_layers=stl_enc_cn_layers,
        )
        self.text_encoder = TTLTextEncoder(
            vocab_size=txt_enc_vocab_size,
            embed_dim=txt_enc_hidden_dim,
            ffnet_dim=txt_enc_interm_dim,
            n_cn_layers=txt_enc_cn_layers,
            n_attn_layers=txt_enc_attn_layers,
            n_heads=txt_enc_attn_heads,
            window_size=txt_enc_window_size,
            txt_dim=txt_enc_hidden_dim,
            stl_dim=stl_enc_stl_dim,
            n_style=stl_enc_n_style,
        )
        self.vector_field = VectorFieldEstimator(
            latent_dim=latent_dim,
            hidden_dim=vf_est_hidden_dim,
            interm_dim=vf_est_interm_dim,
            txt_dim=txt_enc_hidden_dim,
            n_groups=vf_est_blocks,
            n_cn_layers=vf_est_cn_layers,
            time_emb_dim=vf_time_emb_dim,
        )
        self.bat_expander: BatchExpander = BatchExpander(
            expansion_factor=batch_exp_factor,
            prob_both_uncond=prob_both_uncond,
            prob_text_uncond=prob_text_uncond,
            stl_emb_dim=stl_enc_stl_dim,
            txt_emb_dim=txt_enc_hidden_dim,
        )
        self.alpha = 1.0 - sigma_min

    def load_from_onnx(
        self: TextToLatentWrapper,
        onnx_dir: str,
        training: bool = False,
    ) -> None:
        try:
            self.text_encoder = TTLTextEncoder.load_from_onnx(
                os.path.join(onnx_dir, self.TE_ONNX_FILE),
                training=training,
            )
            self.vector_field = VectorFieldEstimator.load_from_onnx(
                os.path.join(onnx_dir, self.VE_ONNX_FILE),
                training=training,
            )
        except Exception as e:
            raise IOError(f"Could not load text-to-latent module: {e}")

    def load_from_pt(
        self: TextToLatentWrapper,
        pt_dir: str,
        training: bool = False,
    ) -> None:
        self.text_encoder = TTLTextEncoder.load(os.path.join(pt_dir, "text_encoder.pt"))
        self.vector_field = VectorFieldEstimator.load(os.path.join(pt_dir, "vector_estimator.pt"))
        ttl_se = os.path.join(pt_dir, "ttl-style-encoder.pt")
        if os.path.exists(ttl_se):
            self.style_encoder = TTLStyleEncoder.load(ttl_se)
        if not training:
            self.text_encoder.eval()
            self.vector_field.eval()
            self.style_encoder.eval()

    def forward(
        self: TextToLatentWrapper,
        txt_ids: torch.Tensor,
        latent: torch.Tensor,
        seg_msk: torch.Tensor,
        txt_msk: torch.Tensor,
        lat_msk: torch.Tensor,
        latent_crop: torch.Tensor | None = None,
        time_reversal_prob: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # latent: (B, C, T) channels-first
        # Encode conditions
        if latent_crop is not None:
            crop = latent_crop
        else:
            crop = latent[:, :, seg_msk]
            if self.training and time_reversal_prob > 0.0 and torch.rand(1).item() < time_reversal_prob:
                crop = crop.flip(dims=[-1])
        stl_emb = self.style_encoder(crop)  # (B, n_style, stl_dim) time-first
        txt_emb = self.text_encoder(txt_ids, stl_emb=stl_emb, txt_msk=txt_msk)  # (B, C, T) ch-first

        # All tensors are channels-first (B, C, T); BatchExpander and VFE share this convention.
        stl_emb_cf = stl_emb.transpose(1, 2)  # (B, stl_dim, n_style) channels-first

        z_1, z_0, t, txt_emb_aug, stl_emb_aug, txt_msk_aug, lat_msk_aug = (
            self.bat_expander.sample(latent, txt_emb, stl_emb_cf, txt_msk, lat_msk)
        )
        # stl_emb_aug is (B*e, stl_dim, n_style); VFE expects time-first (B*e, n_style, stl_dim)
        stl_emb_aug = stl_emb_aug.transpose(1, 2)

        t_bcst = t[:, None, None]  # (B*e, 1, 1) for broadcasting with (B*e, C, T)
        z_t = (1.0 - self.alpha * t_bcst) * z_0 + t_bcst * z_1
        v_hat = self.vector_field.compute_velocity(
            z_t,
            txt_emb_aug,
            stl_emb_aug,
            lat_msk_aug,
            txt_msk_aug,
            t,
        )
        dz_t = z_t - self.alpha * z_0

        # Invert mask; v_hat/dz_t are channels-first (B*e, C, T) — index time on dim 2
        seg_msk = torch.logical_not(seg_msk)
        return v_hat[:, :, seg_msk], dz_t[:, :, seg_msk]

    def predict(
        self: TextToLatentWrapper,
        txt_ids: torch.Tensor,
        stl_emb: torch.Tensor,
        txt_msk: torch.Tensor | None,
        lat_msk: torch.Tensor,
        n_steps: int = 10,
        noise_generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        with torch.no_grad():
            B = txt_ids.size(0)
            T = lat_msk.size(-1)
            txt_emb = self.text_encoder(txt_ids, stl_emb=stl_emb, txt_msk=txt_msk)
            z = torch.randn(B, self.latent_dim, T, generator=noise_generator).to(txt_ids.device)
            time_steps = (
                (torch.arange(0, n_steps) / n_steps).view(-1, 1).to(txt_ids.device)
            )
            dt = torch.tensor([1.0 / n_steps]).to(txt_ids.device)

            for t in time_steps:
                z = self.vector_field.solve(
                    z,
                    txt_emb,
                    stl_emb,
                    lat_msk,
                    txt_msk,
                    t,
                    dt,
                )
            z *= lat_msk
        return z

    def save(self: TextToLatentWrapper, path: str) -> None:
        torch.save(self, path)

    @staticmethod
    def load(path: str, map_location: str = "cpu") -> "TextToLatentWrapper":
        return torch.load(path, weights_only=False, map_location=map_location)
