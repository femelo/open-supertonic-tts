from __future__ import annotations
import torch
import torch.nn as nn
import random
from pathlib import Path

from supertonic_tts.models.modules.duration.duration_prediction import DurationPredictor
from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechDecoder
from supertonic_tts.models.modules.text_to_latent_encoding.latent_encoder import (
    LatentEncoder,
)
from supertonic_tts.models.modules.text_to_latent_encoding.temporal_compressor import (
    TemporalLatentCompressor,
)
from supertonic_tts.models.modules.helpers import length_to_mask
from supertonic_tts.utils.style import Style


class SpeechGenerator(nn.Module):
    @staticmethod
    def from_config(config_path: str | Path) -> SpeechGenerator:
        import json

        with open(config_path, "r") as f:
            config = json.load(f)

        ttl = config["ttl"]
        dp = config["dp"]

        ldim = ttl["vector_field"]["proj_in"]["ldim"]
        factor = ttl["vector_field"]["proj_in"]["chunk_compress_factor"]

        return SpeechGenerator(
            latent_dim=ldim * factor,
            compressed_dim=ldim,
            ref_enc_hidden_dim=ttl["style_encoder"]["convnext"]["idim"],
            ref_enc_interm_dim=ttl["style_encoder"]["convnext"]["intermediate_dim"],
            ref_enc_cn_layers=ttl["style_encoder"]["convnext"]["num_layers"],
            # txt_enc_vocab_size=163,  # Hardcoded for now based on ONNX observation
            txt_enc_hidden_dim=ttl["text_encoder"]["convnext"]["idim"],
            txt_enc_interm_dim=ttl["text_encoder"]["convnext"]["intermediate_dim"],
            txt_enc_cn_layers=ttl["text_encoder"]["convnext"]["num_layers"],
            vf_est_hidden_dim=512,  # Based on ONNX shapes
            vf_est_interm_dim=1024,  # Based on ONNX shapes
            vf_est_blocks=ttl["vector_field"]["main_blocks"]["n_blocks"],
            vf_est_cn_layers=ttl["vector_field"]["main_blocks"]["convnext_0"][
                "num_layers"
            ],
            dur_prd_hidden_dim=dp["style_encoder"]["convnext"]["idim"],
            dur_ref_interm_dim=dp["style_encoder"]["convnext"]["intermediate_dim"],
            dur_ref_attn_dim=dp["style_encoder"]["style_token_layer"][
                "style_value_dim"
            ],
            dur_ref_cn_layers=dp["style_encoder"]["convnext"]["num_layers"],
            utt_enc_hidden_dim=dp["sentence_encoder"]["convnext"]["idim"],
            utt_enc_interm_dim=dp["sentence_encoder"]["convnext"]["intermediate_dim"],
            utt_enc_attn_dim=dp["sentence_encoder"]["attn_encoder"]["hidden_channels"],
            utt_enc_cn_layers=dp["sentence_encoder"]["convnext"]["num_layers"],
            lref_embed_dim=ttl["style_encoder"]["style_token_layer"]["style_value_dim"],
            text_embed_dim=ttl["text_encoder"]["proj_out"]["odim"],
        )

    def __init__(
        self: SpeechGenerator,
        latent_dim: int = 144,
        compressed_dim: int = 24,
        ref_enc_hidden_dim: int = 128,
        ref_enc_interm_dim: int = 512,
        ref_enc_cn_layers: int = 6,
        txt_enc_hidden_dim: int = 128,
        txt_enc_interm_dim: int = 512,
        txt_enc_cn_layers: int = 6,
        vf_est_hidden_dim: int = 256,
        vf_est_interm_dim: int = 1024,
        vf_est_blocks: int = 4,
        vf_est_cn_layers: int = 4,
        dur_prd_hidden_dim: int = 64,
        dur_ref_interm_dim: int = 256,
        dur_ref_attn_dim: int = 16,
        dur_ref_cn_layers: int = 4,
        utt_enc_hidden_dim: int = 64,
        utt_enc_interm_dim: int = 256,
        utt_enc_attn_dim: int = 256,
        utt_enc_cn_layers: int = 6,
        lref_embed_dim: int = 128,
        text_embed_dim: int = 128,
        lat_crop_len: int = 50,
        lat_sample_rate: int = 44100,
        lat_base_chunk_size: int = 512,
    ) -> None:
        super().__init__()
        self.lat_compressor: TemporalLatentCompressor = TemporalLatentCompressor(
            input_dim=compressed_dim,
            output_dim=latent_dim,
        )
        self.dur_predictor: DurationPredictor = DurationPredictor(
            input_dim=latent_dim,
            hidden_dim=dur_prd_hidden_dim,
            intermediate_dim=dur_ref_interm_dim,
            attn_dim=dur_ref_attn_dim,
            n_cn_layers=dur_ref_cn_layers,
            txt_hidden_dim=utt_enc_hidden_dim,
            txt_interm_dim=utt_enc_interm_dim,
            txt_attn_dim=utt_enc_attn_dim,
            txt_cn_layers=utt_enc_cn_layers,
        )
        self.lat_encoder: LatentEncoder = LatentEncoder(
            latent_dim=latent_dim,
            ref_enc_hidden_dim=ref_enc_hidden_dim,
            ref_enc_interm_dim=ref_enc_interm_dim,
            ref_enc_cn_layers=ref_enc_cn_layers,
            txt_enc_hidden_dim=txt_enc_hidden_dim,
            txt_enc_interm_dim=txt_enc_interm_dim,
            txt_enc_cn_layers=txt_enc_cn_layers,
            vf_est_hidden_dim=vf_est_hidden_dim,
            vf_est_interm_dim=vf_est_interm_dim,
            vf_est_blocks=vf_est_blocks,
            vf_est_cn_layers=vf_est_cn_layers,
            lref_embed_dim=lref_embed_dim,
            text_embed_dim=text_embed_dim,
        )
        self.crop_len: int = lat_crop_len
        self.style: Style = Style(ttl_enc=torch.empty(), dur_prd=torch.empty())
        self.sample_rate: int = lat_sample_rate
        self.base_chunk_size: int = lat_base_chunk_size

    @property
    def ttl_enc_ref(self: SpeechGenerator) -> torch.Tensor:
        return self.style.ttl_enc

    @ttl_enc_ref.setter
    def ttl_enc_ref(self: SpeechGenerator, value: torch.Tensor) -> None:
        length = value.size(-2)
        mask = self.sample_mask(length)
        self.style.ttl_enc = value.view(1, -1, -1)[:, mask, :]

    @property
    def dur_prd_ref(self: SpeechGenerator) -> torch.Tensor:
        return self.style.dur_prd

    @dur_prd_ref.setter
    def dur_prd_ref(self: SpeechGenerator, value: torch.Tensor) -> None:
        length = value.size(-2)
        mask = self.sample_mask(length)
        self.style.dur_prd = value.view(1, -1, -1)[:, mask, :]

    def load_style(
        self: SpeechGenerator,
        style_path: str | Path,
    ) -> None:
        self.style = Style.load(style_path)

    def get_latent_attributes(
        self: SpeechGenerator,
        duration: torch.Tensor,
    ) -> torch.Tensor:
        wav_length = (duration * self.sample_rate).long()
        latent_size = self.base_chunk_size * self.lat_compressor.compression_factor
        latent_length = (wav_length + latent_size - 1) // latent_size
        latent_mask = length_to_mask(latent_length)
        return latent_mask

    def sample_mask(self: SpeechGenerator, seq_len: int) -> torch.Tensor:
        seq_len = max(seq_len, self.crop_len)
        mask = torch.zeros(seq_len, dtype=torch.bool)
        idx = random.randint(0, seq_len - self.crop_len)
        mask[idx : idx + self.crop_len] = True
        return mask

    def load_from_onnx(self: SpeechGenerator, onnx_dir: str | Path) -> None:
        from supertonic_tts.utils.onnx_loader import load_speech_generator_from_onnx

        load_speech_generator_from_onnx(self, onnx_dir)

    def forward(
        self: SpeechGenerator,
        x_txt: torch.Tensor,
        x_lat: torch.Tensor,
        text_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        device = x_lat.device
        x_lat = self.lat_compressor(x_lat)  # B, T, C
        mask = self.sample_mask(x_lat.size(1))
        mask = mask.to(device)
        x_lat = mask.view(1, -1, 1) * x_lat
        x_len = self.dur_predictor(x_lat, x_txt, x_ref=None, text_mask=text_mask)
        v_hat, dx_t = self.lat_encoder(x_lat, x_txt, x_ref=None, text_mask=text_mask)
        mask = torch.logical_not(mask)
        return v_hat[:, mask, :], dx_t[:, mask, :], x_len

    def predict(
        self: SpeechGenerator,
        x_lat: torch.Tensor,
        x_txt: torch.Tensor,
        x_lat_ref: torch.Tensor | None,
        x_dur_ref: torch.Tensor | None,
        txt_mask: torch.Tensor | None,
        speech_decoder: SpeechDecoder,
        n_steps: int = 10,
        speed: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_lat_ref = x_lat_ref if x_lat_ref is not None else self.ttl_enc_ref
        x_dur_ref = x_dur_ref if x_dur_ref is not None else self.dur_prd_ref
        with torch.no_grad():
            x_len = self.dur_predictor(x_lat, x_txt, x_ref=x_dur_ref, txt_mask=txt_mask)  # Simple forward for now
            duration = x_len / speed
            lat_mask = self.get_latent_attributes(duration)
            x_lat_hat = self.lat_encoder.predict(
                x_lat,
                x_txt,
                x_ref=x_lat_ref,
                txt_mask=txt_mask,
                lat_mask=lat_mask,
                n_steps=n_steps,
            )
            # x_lat_hat = self.lat_compressor.decompress(x_lat_hat)
            audio = speech_decoder.decode(x_lat_hat) 
        return audio, duration
