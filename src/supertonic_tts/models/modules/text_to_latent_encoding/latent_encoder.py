from __future__ import annotations
import torch
from torch import nn
import math

from supertonic_tts.models.modules.text_to_latent_encoding.vector_field_estimator import (
    VectorFieldEstimator,
)
from supertonic_tts.models.modules.text_to_latent_encoding.encoders import (
    ReferenceEncoder,
    TextEncoder,
)
from supertonic_tts.models.modules.text_to_latent_encoding.batch_expander import BatchExpander


class SinPositionalEmbedder(nn.Module):
    def __init__(
        self: SinPositionalEmbedder, embed_dim: int, max_len: int = 1000
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim

        # Create a matrix of [T_max_len, C]
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float)[:, None]

        # Calculate the division term: 10000^(2i/channels)
        # We use the log-space trick for numerical stability
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim)
        )

        # Fill Sine for even indices and Cosine for odd indices
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Register as buffer (stays on GPU but not updated by optimizer)
        self.register_buffer("pe", pe)

    def forward(
        self: SinPositionalEmbedder, seq_len: int, batch_sz: int | None = 0
    ) -> torch.Tensor:
        # Add the positional encoding up to the current sequence length
        # self.pe[:seq_len, :] ensures we only take what we need
        pe = self.pe[:seq_len, :][None, :, :]  # type: ignore
        return pe if batch_sz is None else pe.expand(batch_sz, -1, -1)


class LatentEncoder(nn.Module):
    def __init__(
        self: LatentEncoder,
        input_dim: int = 144,
        ref_enc_hidden_dim: int = 128,
        ref_enc_interm_dim: int = 512,
        ref_enc_cn_layers: int = 6,
        txt_enc_vocab_size: int = 256,
        txt_enc_hidden_dim: int = 128,
        txt_enc_interm_dim: int = 512,
        txt_enc_cn_layers: int = 6,
        vf_est_hidden_dim: int = 256,
        vf_est_interm_dim: int = 1024,
        vf_est_blocks: int = 4,
        vf_est_cn_layers: int = 4,
        time_embed_dim: int = 64,
        lref_embed_dim: int = 128,
        text_embed_dim: int = 128,
        batch_exp_factor: int = 4,
        p_uncond: float = 0.05,
    ) -> None:
        super().__init__()
        self.ref_encoder: ReferenceEncoder = ReferenceEncoder(
            input_dim=input_dim,
            hidden_dim=ref_enc_hidden_dim,
            intermediate_dim=ref_enc_interm_dim,
            n_cn_layers=ref_enc_cn_layers,
        )
        self.txt_encoder: TextEncoder = TextEncoder(
            vocab_size=txt_enc_vocab_size,
            hidden_dim=txt_enc_hidden_dim,
            intermediate_dim=txt_enc_interm_dim,
            n_cn_layers=txt_enc_cn_layers,
        )
        self.vf_estimator: VectorFieldEstimator = VectorFieldEstimator(
            dim=input_dim,
            hidden_dim=vf_est_hidden_dim,
            intermediate_dim=vf_est_interm_dim,
            time_embed_dim=time_embed_dim,
            lref_embed_dim=lref_embed_dim,
            text_embed_dim=text_embed_dim,
            n_vf_blocks=vf_est_blocks,
            n_cn_layers=vf_est_cn_layers,
        )
        self.bat_expander: BatchExpander = BatchExpander(
            expansion_factor=batch_exp_factor,
            p_uncond=p_uncond,
            lref_embed_dim=lref_embed_dim,
            text_embed_dim=text_embed_dim,
        )
        self.time_embed = SinPositionalEmbedder(embed_dim=time_embed_dim)

    def encode_condition(
        self: LatentEncoder,
        x_ref: torch.Tensor,
        x_txt: torch.Tensor,
        x_len: int,
        batch_sz: int | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lref_embed = self.ref_encoder(x_ref)
        text_embed = self.txt_encoder(x_txt, lref_embed, text_mask=text_mask)
        time_embed = self.time_embed(x_len, batch_sz)
        return lref_embed, text_embed, time_embed

    def forward(
        self: LatentEncoder, x_ref: torch.Tensor, x_txt: torch.Tensor, x_lat: torch.Tensor, text_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _C = x_lat.size()
        lref_embed, text_embed, time_embed = self.encode_condition(x_ref, x_txt, T, B, text_mask=text_mask)
        x_sample, dx_sample, time_embed_sample, lref_embed_sample, text_embed_sample = (
            self.bat_expander.sample(x_lat, time_embed, lref_embed, text_embed)
        )
        v_hat = self.vf_estimator(
            x_sample,
            time_embed=time_embed_sample,
            text_embed=text_embed_sample,
            lref_embed=lref_embed_sample,
            text_mask=text_mask,
        )
        return v_hat, dx_sample

    def predict(
        self: LatentEncoder,
        x_ref: torch.Tensor,
        x_txt: torch.Tensor,
        x_len: int,
        n_steps: int = 10,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.no_grad():
            lref_embed, text_embed, time_embed = self.encode_condition(
                x_ref, x_txt, x_len, text_mask=text_mask
            )
            # Sample noisy state at t=0
            x = torch.randn((1, x_len, x_ref.size(-1)), device=x_ref.device)
            time_steps = torch.linspace(0, 1.0, n_steps + 1)
            for i in range(n_steps):
                x = self.vf_estimator.step(
                    x,
                    time_steps[i],
                    time_steps[i + 1],
                    time_embed=time_embed,
                    text_embed=text_embed,
                    lref_embed=lref_embed,
                    text_mask=text_mask,
                )
        return x.squeeze(0)
