"""Train the TTL style encoder through sampling from the frozen TTS.

The flow-matching loss through a frozen vector field is exploitable: the style
encoder learns to damp the field where its target is unpredictable, which
lowers the L1 loss and produces mumbled speech (see train_style_encoders
--mode ttl).  This trainer scores what inference produces instead:

1. the style is computed from a reference crop (another utterance of the
   speaker, or the same utterance);
2. the target utterance's text is synthesized at its true length with a few
   differentiable Euler steps through the frozen text encoder and vector field;
3. the result is decoded by the frozen vocoder and compared with the target
   (also through the vocoder) in WavLM space — layer-3 timbre and layer-6
   texture, windowed over voiced frames — plus an autocorrelation pitch loss,
   the losses that keep per-clip fitted styles intelligible
   (open_supertonic_tts.models.modules.speaker_losses);
4. the flow-matching loss is kept as a secondary term.

Usage
-----
python -m open_supertonic_tts.training.train_style_encoder_sampling \\
    --pt-dir pt --latent-dataset <manifest of 2–6 s utterances> \\
    --exclude-speakers tts_datasets/style_eval/heldout_speakers.json \\
    --cross-utterance --voice-styles-dir voice_styles \\
    --output-dir runs/style_ttl_sampling
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
from lightning.pytorch.callbacks import LearningRateMonitor
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import AutoModel, UniSpeechSatForXVector

from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechDecoder
from open_supertonic_tts.models.modules.text_to_latent_encoding.reference_crop import seconds_to_latent_frames
from open_supertonic_tts.models.modules.speaker_losses import (
    _autocorrelation_pitch_loss,
    _wavlm_speaker_loss,
)
from open_supertonic_tts.training.train_style_encoders import (
    LatentDataModule,
    StyleEncoderTTLModel,
    TTLTerminalMetricsCallback,
    _build_checkpoints,
    _build_trainer,
    _load_speaker_set,
    build_arg_parser,
)

_LOGGER = logging.getLogger("open_supertonic_tts.training.train_style_encoder_sampling")

AUDIO_SR = 44100
SAMPLES_PER_FRAME = 6 * 512  # compressed latent frame → audio samples


class StyleEncoderSamplingModel(StyleEncoderTTLModel):
    def __init__(
        self,
        lambda_fm: float = 0.5,
        lambda_wavlm: float = 1.0,
        autocorr_pitch_scale: float = 1.0,
        n_ode_steps: int = 5,
        max_gen_frames: int = 90,
        wavlm_model: str = "microsoft/wavlm-base-plus",
        wavlm_layer: int = 3,
        wavlm_texture_layer: int = 6,
        timbre_energy_threshold: float = 0.01,
        texture_magnitude_weight: float = 0.01,
        max_wavlm_sec: float = 5.0,
        lambda_sv: float = 0.0,
        sv_model: str = "microsoft/unispeech-sat-base-plus-sv",
        **ttl_kwargs,
    ) -> None:
        super().__init__(**ttl_kwargs)
        self.save_hyperparameters()
        pt_dir = ttl_kwargs["pt_dir"]
        self.speech_decoder = SpeechDecoder.load(os.path.join(pt_dir, "vocoder.pt")).eval().requires_grad_(False)
        self.wavlm = AutoModel.from_pretrained(wavlm_model).eval().requires_grad_(False)
        self.resample = torchaudio.transforms.Resample(AUDIO_SR, 16000)
        # Speaker-verification model for an x-vector cosine loss.  Deliberately a
        # different model from the WavLM-SV that scores evaluation (eval_style).
        self.sv = (UniSpeechSatForXVector.from_pretrained(sv_model).eval().requires_grad_(False)
                   if lambda_sv > 0 else None)

    # Frozen parts are rebuilt from pt_dir / the hub, not stored
    _FROZEN = ("speech_decoder.", "wavlm.", "resample.", "sv.")

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        super().on_save_checkpoint(checkpoint)
        for k in [k for k in checkpoint["state_dict"] if k.startswith(self._FROZEN)]:
            del checkpoint["state_dict"][k]

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        super().on_load_checkpoint(checkpoint)
        for k, v in self.state_dict().items():
            if k.startswith(self._FROZEN) and k not in checkpoint["state_dict"]:
                checkpoint["state_dict"][k] = v

    def on_train_batch_start(self, batch, batch_idx) -> None:
        super().on_train_batch_start(batch, batch_idx)
        self.speech_decoder.eval()
        self.wavlm.eval()
        if self.sv is not None:
            self.sv.eval()

    # ------------------------------------------------------------------

    def _sample(self, txt_ids, stl, txt_msk, lat_msk) -> torch.Tensor:
        """Differentiable Euler solve in float32, one checkpoint per step."""
        w = self.lat_wrapper
        with torch.autocast(device_type=self.device.type, enabled=False):
            stl32, msk32, tmsk32 = stl.float(), lat_msk.float(), txt_msk.float()
            txt_emb = w.text_encoder(txt_ids, stl_emb=stl32, txt_msk=tmsk32)
            z = torch.randn(txt_ids.size(0), w.latent_dim, lat_msk.size(-1), device=self.device)
            n = self.hparams["n_ode_steps"]
            dt = torch.full((txt_ids.size(0),), 1.0 / n, device=self.device)
            for i in range(n):
                t = torch.full((txt_ids.size(0),), i / n, device=self.device)
                z = grad_checkpoint(w.vector_field.solve, z, txt_emb, stl32, msk32, tmsk32, t, dt,
                                    use_reentrant=False)
        return z * msk32

    def _wavlm_losses(self, lat_gen, lat_tgt, lat_msk) -> dict[str, torch.Tensor]:
        n_audio = lat_msk.sum((1, 2)).long() * SAMPLES_PER_FRAME
        with torch.autocast(device_type=self.device.type, enabled=False):
            audio_gen = self.speech_decoder(lat_gen.float())
            with torch.no_grad():
                audio_tgt = self.speech_decoder((lat_tgt * lat_msk).float())
            T = audio_gen.size(-1)
            amask = (torch.arange(T, device=self.device)[None] < n_audio[:, None]).float()
            m = int(self.hparams["max_wavlm_sec"] * AUDIO_SR)
            x_gen = self.resample((audio_gen * amask)[:, :m])
            with torch.no_grad():
                x_tgt = self.resample((audio_tgt * amask)[:, :m])
                out_tgt = self.wavlm(input_values=x_tgt, output_hidden_states=True)
            out_gen = self.wavlm(input_values=x_gen, output_hidden_states=True)
            l3, l6 = self.hparams["wavlm_layer"], self.hparams["wavlm_texture_layer"]
            loss_speaker, loss_timbre, loss_tex_cos, loss_tex_mag = _wavlm_speaker_loss(
                out_gen.hidden_states[l3].float(), out_tgt.hidden_states[l3].float(),
                out_gen.hidden_states[l6].float(), out_tgt.hidden_states[l6].float(),
                energy_threshold=self.hparams["timbre_energy_threshold"],
                texture_magnitude_weight=self.hparams["texture_magnitude_weight"],
            )
            loss_pitch = _autocorrelation_pitch_loss(x_gen, x_tgt)
            out = {
                "loss_wavlm": self.hparams["autocorr_pitch_scale"] * loss_pitch + loss_speaker,
                "loss_speaker": loss_speaker, "loss_timbre": loss_timbre, "loss_pitch": loss_pitch,
            }
            if self.sv is not None:
                n16 = (n_audio.clamp(max=m).float() * 16000 / AUDIO_SR).long()
                am = (torch.arange(x_gen.size(-1), device=self.device)[None] < n16[:, None]).long()
                e_gen = self.sv(input_values=x_gen, attention_mask=am).embeddings
                with torch.no_grad():
                    e_tgt = self.sv(input_values=x_tgt, attention_mask=am).embeddings
                out["loss_sv"] = (1 - F.cosine_similarity(e_gen, e_tgt, dim=-1)).mean()
        return out

    def _forward(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        compressed, lat_msk, txt_ids, txt_msk, latent_crop, crop_msk, seg_msk = self._prepare(batch)
        G = self.hparams["max_gen_frames"]
        if compressed.size(-1) > G:  # the manifest should already hold short utterances only
            compressed, lat_msk, seg_msk = compressed[..., :G], lat_msk[..., :G], seg_msk[..., :G]
        stl = self.ttl_style_encoder(latent_crop, crop_msk)
        penalty, stats = self._style_penalties(stl)
        loss_total = penalty

        loss_cfm = stl.new_zeros(()).float()
        if self.hparams["lambda_fm"] > 0:
            v_hat, dz_t, loss_msk = self.lat_wrapper(
                txt_ids, compressed, seg_msk, txt_msk, lat_msk,
                latent_crop=latent_crop, crop_msk=crop_msk, stl_emb=stl,
            )[:3]
            loss_cfm = ((v_hat - dz_t).abs() * loss_msk).sum() / (loss_msk.sum() * v_hat.size(1)).clamp(min=1)
            loss_total = loss_total + self.hparams["lambda_fm"] * loss_cfm

        if self.hparams["lambda_wavlm"] > 0 or self.hparams["lambda_sv"] > 0:
            lat_gen = self._sample(txt_ids, stl, txt_msk, lat_msk)
            w = self._wavlm_losses(lat_gen, compressed, lat_msk)
            loss_total = loss_total + self.hparams["lambda_wavlm"] * w["loss_wavlm"]
            if "loss_sv" in w:
                loss_total = loss_total + self.hparams["lambda_sv"] * w["loss_sv"]
            stats.update({k: v.detach() for k, v in w.items()})
        self._style_stats = stats
        return loss_cfm, loss_total


class SamplingMetricsCallback(TTLTerminalMetricsCallback):
    _KEYS = TTLTerminalMetricsCallback._KEYS + (
        "loss_wavlm", "loss_speaker", "loss_pitch", "loss_sv",
        "val_loss_wavlm", "val_loss_speaker", "val_loss_sv",
    )


def main() -> None:
    parser = build_arg_parser()
    s = parser.add_argument_group("sampling losses")
    s.add_argument("--lambda-fm", type=float, default=0.5)
    s.add_argument("--lambda-wavlm", type=float, default=1.0)
    s.add_argument("--autocorr-pitch-scale", type=float, default=1.0)
    s.add_argument("--n-ode-steps", type=int, default=5)
    s.add_argument("--max-gen-sec", type=float, default=6.3,
                   help="Utterances are generated whole; longer ones are truncated (filter the manifest)")
    s.add_argument("--wavlm-model", default="microsoft/wavlm-base-plus")
    s.add_argument("--timbre-energy-threshold", type=float, default=0.01)
    s.add_argument("--texture-magnitude-weight", type=float, default=0.01)
    s.add_argument("--lambda-sv", type=float, default=0.0,
                   help="x-vector cosine loss vs the target speaker (a different SV model from eval)")
    s.add_argument("--sv-model", default="microsoft/unispeech-sat-base-plus-sv")
    s.add_argument("--init-ttl", type=Path, default=None,
                   help="Start from this exported TTL style encoder (pickled module)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    torch.set_float32_matmul_precision("high")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.latent_dataset is None or args.pt_dir is None:
        parser.error("--latent-dataset and --pt-dir are required")

    data_module = LatentDataModule(
        manifest_path=args.latent_dataset, val_split=args.val_split, batch_size=args.batch_size,
        num_workers=args.num_workers, min_lat_frames=args.min_lat_frames,
        cross_utterance=args.cross_utterance, same_utterance_prob=args.same_utterance_prob,
        exclude_speakers=_load_speaker_set(args.exclude_speakers), ref_degrade_prob=args.ref_degrade_prob,
    )
    model = StyleEncoderSamplingModel(
        lambda_fm=args.lambda_fm, lambda_wavlm=args.lambda_wavlm,
        autocorr_pitch_scale=args.autocorr_pitch_scale, n_ode_steps=args.n_ode_steps,
        max_gen_frames=seconds_to_latent_frames(args.max_gen_sec, compression_factor=args.lat_n_codebooks),
        wavlm_model=args.wavlm_model, timbre_energy_threshold=args.timbre_energy_threshold,
        texture_magnitude_weight=args.texture_magnitude_weight,
        lambda_sv=args.lambda_sv, sv_model=args.sv_model,
        pt_dir=str(args.pt_dir), lat_channels=args.lat_channels, lat_n_codebooks=args.lat_n_codebooks,
        ttl_embed_dim=args.ttl_embed_dim, ttl_ffnet_dim=args.ttl_ffnet_dim, ttl_n_style=args.ttl_n_style,
        ttl_stl_dim=args.ttl_stl_dim, ttl_n_cn_layers=args.ttl_n_cn_layers,
        tie_prototypes=args.tie_prototypes, expansion_factor=args.expansion_factor,
        voice_styles_dir=str(args.voice_styles_dir) if args.voice_styles_dir else None,
        manifold_tau=args.manifold_tau, lambda_manifold=args.lambda_manifold,
        ref_min_frames=seconds_to_latent_frames(args.ref_min_sec, compression_factor=args.lat_n_codebooks),
        ref_max_frames=seconds_to_latent_frames(args.ref_max_sec, compression_factor=args.lat_n_codebooks),
        ref_max_ratio=args.ref_max_ratio,
        max_lat_frames=None, max_txt_tokens=args.max_txt_tokens if args.max_txt_tokens > 0 else None,
        learning_rate=args.learning_rate, lr_decay=args.lr_decay, grad_clip=args.grad_clip,
    )
    if args.init_ttl is not None:
        src = torch.load(args.init_ttl, map_location="cpu", weights_only=False)
        model.ttl_style_encoder.load_state_dict(src.state_dict())
        _LOGGER.info("TTL style encoder initialised from %s", args.init_ttl)
    best_ckpt, periodic_ckpt = _build_checkpoints(args)
    trainer = _build_trainer(args, [best_ckpt, periodic_ckpt, LearningRateMonitor(logging_interval="step"),
                                    SamplingMetricsCallback(log_every_n_steps=args.terminal_log_every)])
    data_module.setup("fit")
    trainer.fit(model, datamodule=data_module,
                ckpt_path=str(args.resume_from) if args.resume_from else None)
    if best_ckpt.best_model_path:
        model = StyleEncoderSamplingModel.load_from_checkpoint(best_ckpt.best_model_path)
    model.save(str(Path(args.output_dir) / "ttl-style-encoder.pt"))


if __name__ == "__main__":
    main()
