from __future__ import annotations
import datetime
import json
import torch
import torch.nn as nn
import random
from pathlib import Path

from supertonic_tts.models.modules.duration.duration_prediction import (
    DurationPredictorWrapper,
)
from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import (
    SpeechDecoder,
)
from supertonic_tts.models.modules.text_to_latent_encoding.latent_encoder import (
    TextToLatentWrapper,
)
from supertonic_tts.models.modules.text_to_latent_encoding.temporal_compressor import (
    TemporalLatentCompressor,
)
from supertonic_tts.models.modules.helpers import length_to_mask
from supertonic_tts.utils.style import Style


class SpeechGenerator(nn.Module):
    @staticmethod
    def from_config(config_path: str) -> SpeechGenerator:
        return SpeechGenerator()

    def __init__(
        self: SpeechGenerator,
        vocab_size: int = 163,
        latent_dim: int = 144,
        compressed_dim: int = 24,
        ttl_stl_enc_hidden_dim: int = 256,
        ttl_stl_enc_interm_dim: int = 1024,
        ttl_stl_n_style: int = 50,
        ttl_stl_enc_dim: int = 256,
        ttl_stl_enc_cn_layers: int = 6,
        ttl_txt_enc_hidden_dim: int = 128,
        ttl_txt_enc_interm_dim: int = 512,
        ttl_txt_enc_cn_layers: int = 6,
        ttl_txt_enc_attn_layers: int = 4,
        ttl_txt_enc_attn_heads: int = 4,
        ttl_txt_enc_window_size: int = 4,
        ttl_vf_est_hidden_dim: int = 512,
        ttl_vf_est_interm_dim: int = 1024,
        ttl_vf_est_blocks: int = 4,
        ttl_vf_est_cn_layers: int = 4,
        ttl_vf_est_time_emb_dim: int = 64,
        dur_prd_hidden_dim: int = 64,
        dur_prd_interm_dim: int = 256,
        dur_prd_stl_n_style: int = 8,
        dur_prd_stl_enc_dim: int = 16,
        dur_prd_stl_cn_layers: int = 4,
        dur_prd_attn_layers: int = 2,
        dur_prd_attn_heads: int = 2,
        dur_prd_window_size: int = 4,
        dur_prd_cn_layers: int = 6,
        dur_prd_stl_emb_dim: int = 128,
        dur_prd_utt_enc_hidden_dim: int = 64,
        dur_prd_out_hidden_dim: int = 128,
        dec_sample_rate: int = 44100,
        dec_base_chunk_size: int = 512,
        lat_crop_len: int = 50,
        lat_batch_exp_factor: int = 4,
        lat_prob_both_uncond: float = 0.05,
        lat_prob_text_uncond: float = 0.01,
        lat_sigma_min: float = 1e-8,
    ) -> None:
        super().__init__()
        self.lat_compressor: TemporalLatentCompressor = TemporalLatentCompressor(
            input_dim=compressed_dim,
            output_dim=latent_dim,
        )
        self.dur_predictor: DurationPredictorWrapper = DurationPredictorWrapper(
            stl_enc_input_dim=latent_dim,
            stl_enc_embed_dim=dur_prd_hidden_dim,
            stl_enc_ffnet_dim=dur_prd_interm_dim,
            stl_enc_n_style=dur_prd_stl_n_style,
            stl_enc_dim=dur_prd_stl_enc_dim,
            stl_enc_cn_layers=dur_prd_stl_cn_layers,
            dur_prd_txt_vocab_size=vocab_size,
            dur_prd_txt_hidden_dim=dur_prd_hidden_dim,
            dur_prd_txt_interm_dim=dur_prd_interm_dim,
            dur_prd_attn_layers=dur_prd_attn_layers,
            dur_prd_attn_heads=dur_prd_attn_heads,
            dur_prd_window_size=dur_prd_window_size,
            dur_prd_cn_layers=dur_prd_cn_layers,
            dur_prd_stl_emb_dim=dur_prd_stl_emb_dim,  # Output dim of DPReferenceEncoder (8 * 16)
            dur_prd_utt_emb_dim=dur_prd_utt_enc_hidden_dim,  # Output dim of DPTextEncoder
            dur_prd_out_hidden_dim=dur_prd_out_hidden_dim,  # Hidden dim of output head
        )
        self.lat_encoder: TextToLatentWrapper = TextToLatentWrapper(
            latent_dim=latent_dim,
            stl_enc_hidden_dim=ttl_stl_enc_hidden_dim,
            stl_enc_interm_dim=ttl_stl_enc_interm_dim,
            stl_enc_n_style=ttl_stl_n_style,
            stl_enc_stl_dim=ttl_stl_enc_dim,
            stl_enc_cn_layers=ttl_stl_enc_cn_layers,
            txt_enc_vocab_size=vocab_size,
            txt_enc_hidden_dim=ttl_txt_enc_hidden_dim,
            txt_enc_interm_dim=ttl_txt_enc_interm_dim,
            txt_enc_cn_layers=ttl_txt_enc_cn_layers,
            txt_enc_attn_layers=ttl_txt_enc_attn_layers,
            txt_enc_attn_heads=ttl_txt_enc_attn_heads,
            txt_enc_window_size=ttl_txt_enc_window_size,
            vf_est_hidden_dim=ttl_vf_est_hidden_dim,
            vf_est_interm_dim=ttl_vf_est_interm_dim,
            vf_est_blocks=ttl_vf_est_blocks,
            vf_est_cn_layers=ttl_vf_est_cn_layers,
            vf_time_emb_dim=ttl_vf_est_time_emb_dim,
            batch_exp_factor=lat_batch_exp_factor,
            prob_both_uncond=lat_prob_both_uncond,
            prob_text_uncond=lat_prob_text_uncond,
            sigma_min=lat_sigma_min,
        )
        self.crop_len: int = lat_crop_len
        self.style: Style = Style(ttl_enc=torch.empty(0), dur_prd=torch.empty(0))
        self.sample_rate: int = dec_sample_rate
        self.base_chunk_size: int = dec_base_chunk_size
        self.compression_factor: int = latent_dim // compressed_dim

    @property
    def ttl_enc_stl_emb(self: SpeechGenerator) -> torch.Tensor:
        return self.style.ttl_enc

    @ttl_enc_stl_emb.setter
    def ttl_enc_stl_emb(self: SpeechGenerator, value: torch.Tensor) -> None:
        self.style.ttl_enc = value.view(1, -1, -1)

    @property
    def dur_prd_stl_emb(self: SpeechGenerator) -> torch.Tensor:
        return self.style.dur_prd

    @dur_prd_stl_emb.setter
    def dur_prd_ref(self: SpeechGenerator, value: torch.Tensor) -> None:
        self.style.dur_prd = value.view(1, -1, -1)

    def load_style(
        self: SpeechGenerator,
        style_path: str | Path,
    ) -> None:
        self.style = Style.load(style_path)

    def export_voice_style(
        self: SpeechGenerator,
        lat_emb: torch.Tensor,
        output_path: str | Path,
        source_file: str = "",
    ) -> None:
        """Extract and save a voice style from a latent embedding.

        Parameters
        ----------
        lat_emb:
            Uncompressed latent from ``SpeechEncoder``, shape ``(B, C, T)``
            channels-first (same input as ``forward``).  A single utterance
            ``(1, C, T)`` is sufficient; if a batch is given the style
            encoders average implicitly via their attention pooling.
        output_path:
            Destination ``.json`` file.
        source_file:
            Optional filename to record in the metadata field.
        """
        with torch.no_grad():
            lat_cf, _ = self.lat_compressor(lat_emb)                # (B, latent_dim, T), (B, 1, T)
            stl_ttl_enc = self.lat_encoder.style_encoder(lat_cf)    # (B, n_style, stl_dim)
            stl_dur_prd = self.dur_predictor.style_encoder(lat_cf)  # (B, n_style, stl_dim)

        def _tensor_to_entry(t: torch.Tensor) -> dict:
            t = t.float().cpu()
            return {
                "data": t.tolist(),
                "dims": list(t.shape),
                "type": "float32",
            }

        style_dict = {
            "style_ttl": _tensor_to_entry(stl_ttl_enc),
            "style_dp": _tensor_to_entry(stl_dur_prd),
            "metadata": {
                "source_file": source_file,
                "source_sample_rate": self.sample_rate,
                "target_sample_rate": self.sample_rate,
                "extracted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            },
        }

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as f:
            json.dump(style_dict, f)

    def get_latent_mask(
        self: SpeechGenerator,
        duration: torch.Tensor,
    ) -> torch.Tensor:
        wav_length = (duration * self.sample_rate).long()
        latent_size = self.base_chunk_size * self.compression_factor
        latent_length = (wav_length + latent_size - 1) // latent_size
        return length_to_mask(latent_length)  # (B, 1, T)

    def sample_crop_mask(
        self: SpeechGenerator,
        latent_mask: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            T = latent_mask.size(-1)
            min_len = int(latent_mask.sum(dim=-1).min().item())
            mask = torch.zeros(T, dtype=torch.bool, device=latent_mask.device)
            min_len = max(min_len, self.crop_len)
            idx = random.randint(0, min_len - self.crop_len)
            mask[idx : idx + self.crop_len] = True
        return mask

    def load_from_onnx(
        self: SpeechGenerator,
        onnx_dir: str,
        training: bool = False,
    ) -> None:
        self.dur_predictor.load_from_onnx(onnx_dir, training)
        self.lat_encoder.load_from_onnx(onnx_dir, training)

    def forward(
        self: SpeechGenerator,
        txt_ids: torch.Tensor,
        lat_emb: torch.Tensor,
        txt_msk: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        lat_emb, lat_msk = self.lat_compressor(lat_emb)  # (B, C, T), (B, 1, T)
        seg_msk = self.sample_crop_mask(lat_msk)
        duration = self.dur_predictor(
            txt_ids,
            lat_emb,  # no need to crop for the duration prediction
            txt_msk=txt_msk,
        )
        v_hat, dz_t = self.lat_encoder(
            txt_ids,
            lat_emb,
            seg_msk,
            txt_msk,
            lat_msk,
        )
        return v_hat, dz_t, duration

    def predict(
        self: SpeechGenerator,
        txt_ids: torch.Tensor,
        txt_msk: torch.Tensor | None = None,
        ttl_enc_stl_emb: torch.Tensor | None = None,
        dur_prd_stl_emb: torch.Tensor | None = None,
        n_steps: int = 10,
        speed: float = 1.0,
        speech_decoder: SpeechDecoder | None = None,
        noise_generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ttl_enc_stl_emb = (
            ttl_enc_stl_emb if ttl_enc_stl_emb is not None else self.ttl_enc_stl_emb
        )
        dur_prd_stl_emb = (
            dur_prd_stl_emb if dur_prd_stl_emb is not None else self.dur_prd_stl_emb
        )
        duration = self.dur_predictor.predict(
            txt_ids,
            stl_emb=dur_prd_stl_emb,
            txt_msk=txt_msk,
        )  # Simple forward for now
        duration /= speed
        lat_msk = self.get_latent_mask(duration)
        lat_hat = self.lat_encoder.predict(
            txt_ids=txt_ids,
            stl_emb=ttl_enc_stl_emb,
            txt_msk=txt_msk,
            lat_msk=lat_msk,
            n_steps=n_steps,
            noise_generator=noise_generator,
        )
        if speech_decoder is None:
            return lat_hat, duration
        audio = speech_decoder.decode(lat_hat)
        return audio, duration
