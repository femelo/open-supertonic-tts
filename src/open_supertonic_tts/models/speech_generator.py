from __future__ import annotations
import datetime
import json
import os
import torch
import torch.nn as nn
from pathlib import Path

from open_supertonic_tts.models.modules.duration.duration_prediction import (
    DurationPredictorWrapper,
)
from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import (
    SpeechDecoder,
    SpeechEncoder,
    SpeechPreprocessor,
)
from open_supertonic_tts.models.modules.text_to_latent_encoding.encoders import TTLStyleEncoder
from open_supertonic_tts.models.modules.text_to_latent_encoding.latent_encoder import (
    TextToLatentWrapper,
)
from open_supertonic_tts.models.modules.text_to_latent_encoding.temporal_compressor import (
    TemporalLatentCompressor,
)
from open_supertonic_tts.models.modules.text_to_latent_encoding.reference_crop import (
    encode_reference,
    sample_reference_crops,
    seconds_to_latent_frames,
)
from open_supertonic_tts.models.modules.helpers import length_to_mask
from open_supertonic_tts.utils.style import Style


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
        lat_ref_min_sec: float = 0.2,
        lat_ref_max_sec: float = 9.0,
        lat_ref_max_ratio: float = 0.5,
        lat_batch_exp_factor: int = 4,
        lat_prob_both_uncond: float = 0.04,
        lat_prob_text_uncond: float = 0.01,
        lat_sigma_min: float = 1e-8,
        training_mode: str | None = None,
    ) -> None:
        super().__init__()
        self._training_mode = training_mode
        self.lat_compressor: TemporalLatentCompressor = TemporalLatentCompressor(
            input_dim=compressed_dim,
            output_dim=latent_dim,
        )
        self.dur_predictor: DurationPredictorWrapper | None = (
            DurationPredictorWrapper(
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
                dur_prd_stl_emb_dim=dur_prd_stl_emb_dim,
                dur_prd_utt_emb_dim=dur_prd_utt_enc_hidden_dim,
                dur_prd_out_hidden_dim=dur_prd_out_hidden_dim,
            )
            if training_mode != "ttl"
            else None
        )
        self.lat_encoder: TextToLatentWrapper | None = (
            TextToLatentWrapper(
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
            if training_mode != "dp"
            else None
        )
        self.style: Style = Style(ttl_enc=torch.empty(0), dur_prd=torch.empty(0))
        self.sample_rate: int = dec_sample_rate
        self.base_chunk_size: int = dec_base_chunk_size
        self.compression_factor: int = latent_dim // compressed_dim
        # Reference segment bounds in compressed-latent frames (paper §4.2)
        self.ref_min_frames: int = seconds_to_latent_frames(
            lat_ref_min_sec, dec_sample_rate, dec_base_chunk_size, self.compression_factor
        )
        self.ref_max_frames: int = seconds_to_latent_frames(
            lat_ref_max_sec, dec_sample_rate, dec_base_chunk_size, self.compression_factor
        )
        self.ref_max_ratio: float = lat_ref_max_ratio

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

    def _encode_ttl_style(
        self: SpeechGenerator,
        compressed: torch.Tensor,
        lat_msk: torch.Tensor | None = None,
        single_crop: bool = False,
    ) -> torch.Tensor:
        """TTL style embedding of a whole reference.

        Parameters
        ----------
        compressed:
            Compressed latent ``(B, latent_dim, T_lat)``.
        lat_msk:
            ``(B, 1, T_lat)`` valid-frame mask, or ``None`` if unpadded.
        single_crop:
            If ``True``, use only the first ``ref_max_frames`` frames.

        References longer than ``ref_max_frames`` (the longest training crop)
        are split into near-equal chunks whose embeddings are averaged.

        Returns
        -------
        style embedding ``(B, n_style, stl_dim)``.
        """
        return encode_reference(
            self.lat_encoder.style_encoder,
            compressed,
            lat_msk,
            max_frames=self.ref_max_frames,
            single_crop=single_crop,
        )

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
            channels-first.  A single utterance ``(1, C, T)`` is sufficient.
        output_path:
            Destination ``.json`` file.
        source_file:
            Optional filename to record in the metadata field.
        """
        with torch.no_grad():
            lat_cf, lat_msk = self.lat_compressor(lat_emb)    # (B, latent_dim, T_lat)
            stl_ttl_enc = self._encode_ttl_style(lat_cf, lat_msk)  # (B, n_style, stl_dim)
            stl_dur_prd = self.dur_predictor.style_encoder(lat_cf, lat_msk)  # (B, n_style, stl_dim)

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

    def encode_voice_style(
        self: SpeechGenerator,
        audio: torch.Tensor,
        speech_encoder: SpeechEncoder,
        sample_rate: int = 44100,
        ttl_single_crop: bool = False,
    ) -> Style:
        """Extract voice style embeddings from a reference audio waveform.

        The TTL style encodes the whole reference when it is at most
        ``ref_max_frames`` long (9 s by default); longer references are split
        into near-equal chunks whose embeddings are averaged (or only the first
        ``ref_max_frames`` frames are used when ``ttl_single_crop=True``).
        The DP style uses the full latent.

        Parameters
        ----------
        audio:
            Reference waveform, shape ``(B, T)`` or ``(T,)``, values in [-1, 1];
            any level (each item is RMS-normalized to -20 dBFS here).
        speech_encoder:
            Trained :class:`SpeechEncoder` instance.
        sample_rate:
            Sample rate of ``audio`` in Hz (default 44100).
        ttl_single_crop:
            If ``True``, use only the first ``ref_max_frames`` frames of the
            latent for the TTL style embedding instead of averaging chunks.

        Returns
        -------
        :class:`~open_supertonic_tts.utils.style.Style` with ``ttl_enc`` and
        ``dur_prd`` embeddings, each ``(1, n_style, stl_dim)``.
        """
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)  # (1, T)

        device = next(self.parameters()).device
        # The speech encoder was trained on audio RMS-normalized to -20 dBFS
        # (open_supertonic_tts.audio.cache_norm_audio); match it per item.
        rms = audio.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        audio = (audio * (0.1 / rms)).clamp(-1.0, 1.0).to(device)
        speech_encoder = speech_encoder.to(device)

        preprocessor = SpeechPreprocessor(sample_rate=sample_rate).to(device)
        with torch.no_grad():
            mel = preprocessor(audio)                                             # (B, n_mels, T_spect)
            latent = speech_encoder(mel)                                          # (B, lat_ch, T_spect)
            compressed, lat_msk = self.lat_compressor(latent)                     # (B, latent_dim, T_lat)
            stl_ttl = self._encode_ttl_style(
                compressed, lat_msk, single_crop=ttl_single_crop
            )                                                                     # (B, n_style, stl_dim)
            stl_dp = self.dur_predictor.style_encoder(compressed, lat_msk)        # (B, n_style, stl_dim)

        return Style(ttl_enc=stl_ttl, dur_prd=stl_dp)

    def get_latent_mask(
        self: SpeechGenerator,
        duration: torch.Tensor,
    ) -> torch.Tensor:
        wav_length = (duration * self.sample_rate).long()
        latent_size = self.base_chunk_size * self.compression_factor
        latent_length = (wav_length + latent_size - 1) // latent_size
        return length_to_mask(latent_length)  # (B, 1, T)

    def load_from_onnx(
        self: SpeechGenerator,
        onnx_dir: str,
        training: bool = False,
    ) -> None:
        self.dur_predictor.load_from_onnx(onnx_dir, training)
        self.lat_encoder.load_from_onnx(onnx_dir, training)

    def load_from_pt(
        self: SpeechGenerator,
        pt_dir: str,
        training: bool = False,
    ) -> None:
        """Load all inference modules from PT files in ``pt_dir``.

        Loads DurationPredictor, TTLTextEncoder, VectorFieldEstimator, and
        optionally TTLStyleEncoder and DPStyleEncoder if present.
        """
        self.dur_predictor.load_from_pt(pt_dir, training)
        self.lat_encoder.load_from_pt(pt_dir, training)
        dp_se = os.path.join(pt_dir, "dp-style-encoder.pt")
        if os.path.exists(dp_se):
            from open_supertonic_tts.models.modules.duration.encoders import DPStyleEncoder
            self.dur_predictor.style_encoder = DPStyleEncoder.load(dp_se)
            if not training:
                self.dur_predictor.style_encoder.eval()

    def load_style_encoders(
        self: SpeechGenerator,
        ttl_path: str,
        dp_path: str,
    ) -> None:
        """Replace the style encoders with trained PT files.

        Call this after ``load_from_onnx()`` or ``load_from_pt()`` to inject
        the trained style encoders into the generator.
        """
        from open_supertonic_tts.models.modules.duration.encoders import DPStyleEncoder
        self.lat_encoder.style_encoder = TTLStyleEncoder.load(ttl_path)
        self.dur_predictor.style_encoder = DPStyleEncoder.load(dp_path)
        self.lat_encoder.style_encoder.eval()
        self.dur_predictor.style_encoder.eval()

    def ttl_forward(
        self: SpeechGenerator,
        txt_ids: torch.Tensor,
        lat_emb: torch.Tensor,
        txt_msk: torch.Tensor | None = None,
        time_reversal_prob: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.lat_encoder is not None, "lat_encoder not loaded (training_mode='dp'?)"
        lat_emb, lat_msk = self.lat_compressor(lat_emb)
        with torch.no_grad():
            crop, crop_msk, seg_msk = sample_reference_crops(
                lat_emb, lat_msk,
                min_frames=self.ref_min_frames,
                max_frames=self.ref_max_frames,
                max_ratio=self.ref_max_ratio,
                reverse_prob=time_reversal_prob if self.training else 0.0,
            )
        # v_hat, dz_t: (B·Ke, C, T); loss_msk: (B·Ke, 1, T) — valid frames outside the crop
        return self.lat_encoder(
            txt_ids, lat_emb, seg_msk, txt_msk, lat_msk,
            latent_crop=crop, crop_msk=crop_msk,
        )

    def dp_forward(
        self: SpeechGenerator,
        txt_ids: torch.Tensor,
        lat_emb: torch.Tensor,
        txt_msk: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.dur_predictor is not None, "dur_predictor not loaded (training_mode='ttl'?)"
        lat_emb, lat_msk = self.lat_compressor(lat_emb)
        return self.dur_predictor(txt_ids, lat_emb, txt_msk=txt_msk, lat_msk=lat_msk)

    def forward(
        self: SpeechGenerator,
        txt_ids: torch.Tensor,
        lat_emb: torch.Tensor,
        txt_msk: torch.Tensor | None = None,
        time_reversal_prob: float = 0.0,
    ) -> tuple[torch.Tensor, ...]:
        if self._training_mode != "dp":
            return self.ttl_forward(txt_ids, lat_emb, txt_msk, time_reversal_prob)
        else:
            return (self.dp_forward(txt_ids, lat_emb, txt_msk),)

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
