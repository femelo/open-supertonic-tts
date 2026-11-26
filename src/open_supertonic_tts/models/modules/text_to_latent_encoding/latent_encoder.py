from __future__ import annotations
import os
import torch
from torch import nn

from open_supertonic_tts.models.modules.text_to_latent_encoding.batch_expander import (
    BatchExpander,
)
from open_supertonic_tts.models.modules.text_to_latent_encoding.vector_field_estimator import (
    VectorFieldEstimator,
)
from open_supertonic_tts.models.modules.text_to_latent_encoding.encoders import (
    TTLStyleEncoder,
    TTLTextEncoder,
    load_ttl_prototypes,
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
        prob_both_uncond: float = 0.04,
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
            n_style=stl_enc_n_style,
        )
        self.alpha = 1.0 - sigma_min

    def _match_batch_expander(self: TextToLatentWrapper) -> None:
        """Resize the unconditional embeddings to the loaded text encoder / VFE.

        The constructor sizes them from its own arguments, which need not
        match pretrained modules (Supertonic-2 uses 256-dim text, not 128).
        Expansion factor and dropout rates are kept; the unconditional
        embeddings are re-initialised (the released ONNX does not contain them).
        """
        txt_dim = self.text_encoder.text_encoder.char_embedder.embedding_dim
        _, n_style, stl_dim = self.vector_field.style_attn[0].key.shape
        old = self.bat_expander
        if (
            old.txt_emb_dim == txt_dim
            and old.stl_emb_dim == stl_dim
            and getattr(old, "n_style", None) == n_style
        ):
            return
        self.bat_expander = BatchExpander(
            expansion_factor=old.e_factor,
            prob_both_uncond=old.p_both_uncond,
            prob_text_uncond=old.p_text_uncond,
            stl_emb_dim=stl_dim,
            txt_emb_dim=txt_dim,
            init_mean=old.mu_0,
            init_std_dev=old.sigma_0,
            n_style=n_style,
        ).to(old.uncond_txt_emb.device)

    def tie_style_prototypes(self: TextToLatentWrapper, trainable: bool = False) -> None:
        """Make the style encoder query with the VF estimator's prototypes P."""
        self.style_encoder.tie_prototypes(
            load_ttl_prototypes(self.vector_field), trainable=trainable
        )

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
        self._match_batch_expander()
        # The released ONNX has no style encoder: the constructor's fresh one
        # queries with the model's own prototypes
        self.tie_style_prototypes()

    def load_from_pt(
        self: TextToLatentWrapper,
        pt_dir: str,
        training: bool = False,
    ) -> None:
        self.text_encoder = TTLTextEncoder.load(os.path.join(pt_dir, "text_encoder.pt"))
        self.vector_field = VectorFieldEstimator.load(os.path.join(pt_dir, "vector_estimator.pt"))
        self._match_batch_expander()
        ttl_se = os.path.join(pt_dir, "ttl-style-encoder.pt")
        if os.path.exists(ttl_se):
            self.style_encoder = TTLStyleEncoder.load(ttl_se)
        else:
            # Fresh encoder: query with the model's own prototypes
            self.tie_style_prototypes()
        if not training:
            self.text_encoder.eval()
            self.vector_field.eval()
            self.style_encoder.eval()

    def forward(
        self: TextToLatentWrapper,
        txt_ids: torch.Tensor,
        latent: torch.Tensor,
        seg_msk: torch.Tensor | None,
        txt_msk: torch.Tensor,
        lat_msk: torch.Tensor,
        latent_crop: torch.Tensor | None = None,
        crop_msk: torch.Tensor | None = None,
        time_reversal_prob: float = 0.0,
        stl_emb: torch.Tensor | None = None,
        ref_stl_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Flow-matching forward pass.

        latent:      (B, C, T) channels-first target latent.
        seg_msk:     frames the reference was cut from; they are left out of
                     the loss.  Either (B, 1, T) per item, a (T,) bool shared
                     by the batch, or None when the reference comes from
                     another utterance.
        latent_crop: (B, C, T_ref) reference segments, with crop_msk
                     (B, 1, T_ref) marking their valid frames.  When None the
                     crop is cut from ``latent`` with a (T,) ``seg_msk``.

        stl_emb:     (B, n_style, stl_dim) style already computed by the caller
                     from ``latent_crop``; the style encoder is then skipped.
        ref_stl_emb: (B, n_style, stl_dim) reference style; when given, the
                     velocity it yields for the same noisy latents and time
                     steps is returned as a fourth output (no gradient).

        Returns v_hat and dz_t, both (B·Ke, C, T), and the loss mask
        (B·Ke, 1, T): valid frames outside the reference segment.
        """
        B, _, T = latent.shape
        if latent_crop is not None:
            crop = latent_crop
        else:
            if seg_msk is None or seg_msk.dim() != 1:
                raise ValueError("latent_crop is required unless seg_msk is a (T,) bool mask")
            crop = latent[:, :, seg_msk]
            crop_msk = lat_msk[:, :, seg_msk]
            if self.training and time_reversal_prob > 0.0 and torch.rand(1).item() < time_reversal_prob:
                crop = crop.flip(dims=[-1])
                crop_msk = crop_msk.flip(dims=[-1])
        if stl_emb is None:
            stl_emb = self.style_encoder(crop, crop_msk)  # (B, n_style, stl_dim) time-first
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
        # Target velocity of the path z_t = (1 − α·t)·z_0 + t·z_1 (paper eq. 1):
        # dz_t/dt = z_1 − α·z_0.  (z_t − α·z_0 equals t·(z_1 − z_0) — wrong.)
        dz_t = z_1 - self.alpha * z_0

        v_ref = None
        if ref_stl_emb is not None:
            with torch.no_grad():
                ref_txt = self.text_encoder(txt_ids, stl_emb=ref_stl_emb, txt_msk=txt_msk)
                e = v_hat.size(0) // B
                v_ref = self.vector_field.compute_velocity(
                    z_t, torch.repeat_interleave(ref_txt, e, dim=0),
                    torch.repeat_interleave(ref_stl_emb, e, dim=0),
                    lat_msk_aug, txt_msk_aug, t,
                )

        # Score valid frames outside the reference segment
        if seg_msk is None:
            loss_msk = lat_msk
        elif seg_msk.dim() == 1:
            loss_msk = lat_msk * torch.logical_not(seg_msk).to(lat_msk.dtype).view(1, 1, T)
        else:
            loss_msk = lat_msk * (1 - seg_msk.to(lat_msk.dtype))
        loss_msk = torch.repeat_interleave(loss_msk, v_hat.size(0) // B, dim=0)
        if v_ref is not None:
            return v_hat, dz_t, loss_msk, v_ref
        return v_hat, dz_t, loss_msk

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
