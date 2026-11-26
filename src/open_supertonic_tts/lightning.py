from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterator, Sequence, cast
import lightning
from lightning.pytorch.core.optimizer import LightningOptimizer
from lightning.pytorch.loggers import WandbLogger
import wandb
import logging

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from open_supertonic_tts.models.speech_generator import SpeechGenerator
from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import (
    SpeechEncoder,
    SpeechDecoder,
)
from open_supertonic_tts.models.modules.text_to_latent_encoding.temporal_compressor import (
    TemporalLatentCompressor,
)
from open_supertonic_tts.models.modules.discriminators import (
    MultiPeriodDiscriminator,
    MultiResolutionDiscriminator,
    WavLMDiscriminator,
)
from open_supertonic_tts.models.modules.losses import (
    GeneratorLoss,
    DiscriminatorLoss,
    MelCepstralDistortion,
    WavLMLoss,
    MultiResolutionSTFTLoss,
)
from open_supertonic_tts.data.dataset import Batch


_LOGGER = logging.getLogger("open_supertonic_tts.lightning")


@dataclass
class _SupertonicHparams:
    dec_sample_rate: int
    sample_rate: int
    learning_rate: float
    betas: tuple[float, float]
    eps: float
    lr_decay: float


@dataclass
class _AutoencoderHparams:
    c_gen: float
    c_slm: float
    c_mel: float
    c_dsc: float
    c_distill: float
    grad_clip: float
    learning_rate: float
    lr_discriminator: float
    betas: tuple[float, float]
    eps: float
    lr_decay: float
    val_per_language: bool
    sample_rate: int
    dsc_segment_size: int
    r1_gamma: float


class SupertonicModel(lightning.LightningModule):
    def __init__(
        self: SupertonicModel,
        *,
        # model
        vocab_size: int = 163,
        latent_dim: int = 144,
        compressed_dim: int = 24,
        # text-to-latent module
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
        # duration prediction module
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
        # speech decoder
        dec_sample_rate: int = 44100,
        dec_base_chunk_size: int = 512,
        # latent-related params
        lat_ref_min_sec: float = 0.2,
        lat_ref_max_sec: float = 9.0,
        lat_ref_max_ratio: float = 0.5,
        lat_crop_len: int | None = None,  # deprecated, ignored (kept so old checkpoints load)
        lat_batch_exp_factor: int = 4,
        lat_prob_both_uncond: float = 0.04,
        lat_prob_text_uncond: float = 0.01,
        lat_sigma_min: float = 1e-8,
        # training
        learning_rate: float = 2e-4,
        betas: tuple[float, float] = (0.8, 0.99),
        eps: float = 1e-9,
        lr_decay: float = 0.999875,
        init_lr_ratio: float = 1.0,
        warmup_epochs: int = 0,
        training_mode: str = "ttl",
        # audio testing
        sample_rate: int = 44100,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.automatic_optimization = False
        self._training_mode = training_mode

        self.generator: SpeechGenerator = SpeechGenerator(
            vocab_size=vocab_size,
            latent_dim=latent_dim,
            compressed_dim=compressed_dim,
            ttl_stl_enc_hidden_dim=ttl_stl_enc_hidden_dim,
            ttl_stl_enc_interm_dim=ttl_stl_enc_interm_dim,
            ttl_stl_n_style=ttl_stl_n_style,
            ttl_stl_enc_dim=ttl_stl_enc_dim,
            ttl_stl_enc_cn_layers=ttl_stl_enc_cn_layers,
            ttl_txt_enc_hidden_dim=ttl_txt_enc_hidden_dim,
            ttl_txt_enc_interm_dim=ttl_txt_enc_interm_dim,
            ttl_txt_enc_cn_layers=ttl_txt_enc_cn_layers,
            ttl_txt_enc_attn_layers=ttl_txt_enc_attn_layers,
            ttl_txt_enc_attn_heads=ttl_txt_enc_attn_heads,
            ttl_txt_enc_window_size=ttl_txt_enc_window_size,
            ttl_vf_est_hidden_dim=ttl_vf_est_hidden_dim,
            ttl_vf_est_interm_dim=ttl_vf_est_interm_dim,
            ttl_vf_est_blocks=ttl_vf_est_blocks,
            ttl_vf_est_cn_layers=ttl_vf_est_cn_layers,
            ttl_vf_est_time_emb_dim=ttl_vf_est_time_emb_dim,
            dur_prd_hidden_dim=dur_prd_hidden_dim,
            dur_prd_interm_dim=dur_prd_interm_dim,
            dur_prd_stl_n_style=dur_prd_stl_n_style,
            dur_prd_stl_enc_dim=dur_prd_stl_enc_dim,
            dur_prd_stl_cn_layers=dur_prd_stl_cn_layers,
            dur_prd_attn_layers=dur_prd_attn_layers,
            dur_prd_attn_heads=dur_prd_attn_heads,
            dur_prd_window_size=dur_prd_window_size,
            dur_prd_cn_layers=dur_prd_cn_layers,
            dur_prd_stl_emb_dim=dur_prd_stl_emb_dim,
            dur_prd_utt_enc_hidden_dim=dur_prd_utt_enc_hidden_dim,
            dur_prd_out_hidden_dim=dur_prd_out_hidden_dim,
            dec_sample_rate=dec_sample_rate,
            dec_base_chunk_size=dec_base_chunk_size,
            lat_ref_min_sec=lat_ref_min_sec,
            lat_ref_max_sec=lat_ref_max_sec,
            lat_ref_max_ratio=lat_ref_max_ratio,
            lat_batch_exp_factor=lat_batch_exp_factor,
            lat_prob_both_uncond=lat_prob_both_uncond,
            lat_prob_text_uncond=lat_prob_text_uncond,
            lat_sigma_min=lat_sigma_min,
            training_mode=training_mode,
        )
        self.duration_loss: nn.L1Loss = nn.L1Loss()
        self.flow_matching_loss: nn.L1Loss = nn.L1Loss(reduction="none")

        self.speech_encoder: SpeechEncoder | None = None
        self.speech_decoder: SpeechDecoder | None = None

    @property
    def _hp(self) -> _SupertonicHparams:
        return cast(_SupertonicHparams, self.hparams)

    def load_speech_autoencoder(
        self: SupertonicModel, decoder_path: str, encoder_path: str | None = None
    ) -> None:
        # Load and move to the current device — these are assigned after the Trainer
        # has placed the model, so self.device reflects the actual target device.
        self.speech_decoder = SpeechDecoder.load(decoder_path).to(self.device)
        self.speech_encoder = (
            SpeechEncoder.load(encoder_path).to(self.device) if encoder_path else None
        )

    def predict(
        self: SupertonicModel,
        txt_ids: torch.Tensor,
        txt_msk: torch.Tensor | None = None,
        n_steps: int = 10,
    ) -> torch.Tensor:
        if self.speech_decoder is None:
            raise AttributeError("Speech decoder not loaded.")
        with torch.no_grad():
            audio, _ = self.generator.predict(
                txt_ids,
                txt_msk=txt_msk,
                n_steps=n_steps,
                speech_decoder=self.speech_decoder,
            )
        return audio

    def predict_step(
        self: SupertonicModel,
        batch: torch.Tensor,
        batch_idx: int = 0,
        dataloader_idx: int = 0,
    ) -> torch.Tensor:
        return self.predict(batch)

    def forward(
        self: SupertonicModel, batch: Batch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        txt_ids = batch.token_sequence
        txt_msk = batch.token_seq_mask
        y_lat = batch.latent_sequence
        # Utterance duration in seconds: latent_seq_length counts spectrogram
        # frames of dec_base_chunk_size (= hop) samples
        y_dur = batch.latent_seq_length * self._hp.dec_base_chunk_size / self._hp.dec_sample_rate  # type: ignore

        with torch.autocast(self.device.type, enabled=False):
            if self._training_mode == "ttl":
                v_hat, dz_t, noncrop_lat_msk = self.generator.ttl_forward(
                    txt_ids, y_lat, txt_msk=txt_msk, time_reversal_prob=0.5
                )
                n_valid = (noncrop_lat_msk.sum() * v_hat.size(1)).clamp(min=1)
                loss_matching = (self.flow_matching_loss(v_hat, dz_t) * noncrop_lat_msk).sum() / n_valid
                loss_duration = torch.zeros(1, device=self.device)
            else:  # dp
                x_dur_hat = self.generator.dp_forward(txt_ids, y_lat, txt_msk=txt_msk)
                loss_duration = self.duration_loss(y_dur, x_dur_hat)
                loss_matching = torch.zeros(1, device=self.device)

        self.log_dict(
            {
                "loss_duration": loss_duration,
                "loss_matching": loss_matching,
            },
            batch_size=batch.audio_sequence.size(0),
        )

        return loss_duration, loss_matching

    def set_example_decoder(self: SupertonicModel, decoder_path: str | None) -> None:
        """Vocoder used only to log audio examples (not a registered submodule,
        so it is neither trained nor stored in checkpoints)."""
        self.__dict__["_example_decoder_path"] = decoder_path
        self.__dict__["_example_decoder"] = None

    def generate_audio_examples(
        self: SupertonicModel, batch: Batch, stage: str = "test", n_examples: int = 4
    ) -> None:
        """Log synthesized examples to W&B (TTL mode, with --decoder-path).

        Each example is generated from its own text, with the style of its own
        latent and its ground-truth duration.
        """
        path = self.__dict__.get("_example_decoder_path")
        if (path is None or self._training_mode != "ttl"
                or not isinstance(self.logger, WandbLogger)):
            return
        if self.__dict__.get("_example_decoder") is None:
            self.__dict__["_example_decoder"] = SpeechDecoder.load(path).to(self.device).eval()
        decoder = self.__dict__["_example_decoder"]
        g = self.generator
        n = min(n_examples, batch.token_sequence.size(0))
        with torch.no_grad(), torch.autocast(self.device.type, enabled=False):
            lat, lat_msk = g.lat_compressor(batch.latent_sequence[:n].float())
            stl = g._encode_ttl_style(lat, lat_msk)
            lat_hat = g.lat_encoder.predict(
                txt_ids=batch.token_sequence[:n], stl_emb=stl,
                txt_msk=batch.token_seq_mask[:n], lat_msk=lat_msk, n_steps=10,
            )
            audio = decoder.decode(lat_hat).float()
        items = []
        for idx in range(n):
            n_samples = int(lat_msk[idx].sum().item()) * g.compression_factor * g.base_chunk_size
            a = audio[idx, :n_samples]
            a = a / a.abs().max().clamp(min=0.01)
            items.append(wandb.Audio(a.cpu().numpy(), sample_rate=self._hp.sample_rate,
                                     caption=f"{stage}-{idx:06d}"))
        self.logger.experiment.log({f"{stage}_audio": items}, step=self.global_step)

    def training_step(self: SupertonicModel, batch: Batch) -> None:
        optimizer: LightningOptimizer = self.optimizers()  # type: ignore
        loss_duration, loss_matching = self(batch)
        # Only the active mode's loss has a graph (the other is a constant zero)
        self.manual_backward(loss_matching if self._training_mode == "ttl" else loss_duration)
        optimizer.step()
        optimizer.zero_grad()

    def on_train_epoch_end(self: SupertonicModel) -> None:
        self.lr_schedulers().step()  # type: ignore[union-attr]

    def validation_step(
        self: SupertonicModel, batch: Batch, batch_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            loss_duration, loss_matching = self(batch)
        self.log("validation_duration_loss", loss_duration, batch_size=batch.audio_sequence.size(0))
        self.log("validation_matching_loss", loss_matching, batch_size=batch.audio_sequence.size(0))

        if batch_idx == 0:
            self.generate_audio_examples(batch, stage="val")

        return loss_duration, loss_matching

    def test_step(
        self: SupertonicModel, batch: Batch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            loss_duration, loss_matching = self(batch)
        self.log("test_duration_loss", loss_duration, batch_size=batch.audio_sequence.size(0))
        self.log("test_matching_loss", loss_matching, batch_size=batch.audio_sequence.size(0))

        # Generate audio examples
        self.generate_audio_examples(batch, stage="test")

        return loss_duration, loss_matching

    def configure_optimizers(
        self: SupertonicModel,
    ) -> tuple[list[torch.optim.Optimizer], list[torch.optim.lr_scheduler.LRScheduler]]:
        if self._training_mode == "ttl":
            assert self.generator.lat_encoder is not None
            params = self.generator.lat_encoder.parameters()
        else:  # dp
            assert self.generator.dur_predictor is not None
            params = self.generator.dur_predictor.parameters()
        optimizer = torch.optim.AdamW(
            params,
            lr=self._hp.learning_rate,
            betas=self._hp.betas,
            eps=self._hp.eps,
        )
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=self._hp.lr_decay
        )
        return [optimizer], [scheduler]


class SpeechAutoencoderModel(lightning.LightningModule):
    def __init__(
        self: SpeechAutoencoderModel,
        # encoder
        enc_input_channels: int = 228,
        enc_hidden_dim: int = 512,
        enc_interm_dim: int = 2048,
        enc_cn_n_layers: int = 10,
        # decoder
        dec_input_channels: int = 24,
        dec_n_codebooks: int = 6,
        dec_hidden_dim: int = 512,
        dec_output_dim: int = 512,
        dec_interm_dim: int = 2048,
        dec_cn_dilations: tuple[int, ...] = (1, 2, 4, 1, 2, 4, 1, 1, 1, 1),
        # discriminators
        use_spectral_norm: bool = False,
        # WavLM / SLM
        slm_model: str = "microsoft/wavlm-base-plus",
        slm_sr: int = 16000,
        slm_layers: int = 7,
        sample_rate: int = 44100,
        # training
        c_mel: float = 45.0,
        c_gen: float = 1.0,
        c_dsc: float = 1.0,
        c_slm: float = 1.0,
        c_distill: float = 1.0,
        learning_rate: float = 2e-4,
        lr_discriminator: float | None = None,
        betas: tuple[float, float] = (0.8, 0.99),
        eps: float = 1e-9,
        lr_decay: float = 0.999875,
        grad_clip: float = 1.0,
        # validation
        val_per_language: bool = False,
        # discriminator
        dsc_segment_size: int = 65536,
        r1_gamma: float = 10.0,
        # memory
        enc_gradient_checkpointing: bool = False,
    ) -> None:
        # Default discriminator LR to 1/5th of generator LR (TTUR heuristic)
        if lr_discriminator is None:
            lr_discriminator = learning_rate / 5.0
        super().__init__()
        self.save_hyperparameters()
        self.automatic_optimization = False

        # The encoder outputs dec_input_channels (24) channels at mel frame rate.
        # TemporalLatentCompressor.compress then folds dec_n_codebooks (6) consecutive
        # frames into a single token, producing (B, 144, T_latent) where
        # T_latent = T_spect // n_codebooks.  The decoder's internal reshape
        # decompresses back to (B, 24, 6 * T_latent) for its embed layer, and
        # outputs T_latent * 6 * 512 ≈ T_spect * 512 = T_audio samples.
        enc_output_dim = dec_input_channels
        self.temporal_compressor = TemporalLatentCompressor(
            input_dim=dec_input_channels,
            output_dim=dec_input_channels * dec_n_codebooks,
        )
        self.encoder: SpeechEncoder = SpeechEncoder(
            input_channels=enc_input_channels,
            hidden_dim=enc_hidden_dim,
            output_dim=enc_output_dim,
            interm_dim=enc_interm_dim,
            cn_n_layers=enc_cn_n_layers,
            gradient_checkpointing=enc_gradient_checkpointing,
        )
        self.decoder: SpeechDecoder = SpeechDecoder(
            lat_channels=dec_input_channels,
            n_codebooks=dec_n_codebooks,
            hidden_dim=dec_hidden_dim,
            output_dim=dec_output_dim,
            interm_dim=dec_interm_dim,
            cn_dilations=dec_cn_dilations,
        )
        # Discriminators
        self.mpd = MultiPeriodDiscriminator(use_spectral_norm=use_spectral_norm)
        self.msd = MultiResolutionDiscriminator(use_spectral_norm=use_spectral_norm)
        self.wd = WavLMDiscriminator(slm_layers=slm_layers, use_spectral_norm=use_spectral_norm)
        # Losses wrappers
        self.stft_loss = MultiResolutionSTFTLoss()
        self.discriminator_loss = DiscriminatorLoss(
            mpd=self.mpd,
            msd=self.msd,
        )
        self.generator_loss = GeneratorLoss(
            mpd=self.mpd,
            msd=self.msd,
        )
        self.wavlm_loss = WavLMLoss(
            model=slm_model,
            wd=self.wd,
            model_sr=sample_rate,
            slm_sr=slm_sr,
            layers_to_match=list(range(slm_layers)),
        )
        # WavLM is a large frozen model (~376MB). Keep it on CPU when the SLM
        # loss is disabled so it doesn't waste GPU memory the entire run.
        if c_slm == 0:
            self.wavlm_loss.cpu()
        # Discriminators are only needed for adversarial training. Offload them
        # to CPU when both c_gen and c_dsc are zero to free GPU memory.
        if c_gen == 0 and c_dsc == 0:
            self.mpd.cpu()
            self.msd.cpu()
            self.wd.cpu()
        self.mcd = MelCepstralDistortion(sample_rate=sample_rate)
        # Generation group
        self.gen_group = nn.ModuleList(
            [self.encoder, self.decoder, self.mpd, self.msd, self.wd]
        )
        # Discrimination group
        self.dsc_group = nn.ModuleList([self.mpd, self.msd, self.wd])

        self._x_speech_hat: torch.Tensor | None = None
        self._x_latent_hat: torch.Tensor | None = None
        self._x_speech_embed: list[torch.Tensor] | None = None
        self._x_speech_hat_embed: list[torch.Tensor] | None = None
        self._x_speech_trimmed: torch.Tensor | None = None

        # Golden dataset injection — populated by set_golden_loader() in train script
        self._golden_loader: DataLoader | None = None
        self._golden_iter: Iterator[Batch] | None = None
        self._golden_every: int = 10
        self._golden_batch_count: int = 0

    @property
    def _hp(self) -> _AutoencoderHparams:
        return cast(_AutoencoderHparams, self.hparams)

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Reconcile state dict keys between compiled and uncompiled checkpoints.

        Handles two incompatibilities:

        1. torch.compile wraps submodules so their keys gain a ``._orig_mod.``
           segment (e.g. ``encoder.conv.weight`` → ``encoder._orig_mod.conv.weight``).
           Keys are remapped in either direction so compiled and uncompiled checkpoints
           are interchangeable.

        2. weight_norm ↔ spectral_norm schema mismatch.  weight_norm stores
           ``parametrizations.weight.original0`` / ``original1`` while spectral_norm
           uses ``parametrizations.weight.original`` + ``0._u`` / ``0._v``.
           When the checkpoint was saved with one norm and the model uses the other,
           the discriminator keys are simply dropped so they initialise fresh
           (equivalent to passing --reset-discriminators).
        """
        sd = checkpoint["state_dict"]
        fresh_model_sd = self.state_dict()
        model_keys = set(fresh_model_sd.keys())
        has_key_diff = bool(set(sd.keys()) - model_keys)
        has_shape_diff = any(
            k in fresh_model_sd and sd[k].shape != fresh_model_sd[k].shape
            for k in sd
        )
        if not has_key_diff and not has_shape_diff:
            return  # already compatible

        new_sd: dict = {}
        for k, v in sd.items():
            if k in model_keys:
                new_sd[k] = v
                continue
            # checkpoint key has no _orig_mod but model does → insert it
            first, _, rest = k.partition(".")
            with_orig = f"{first}._orig_mod.{rest}"
            if with_orig in model_keys:
                new_sd[with_orig] = v
                continue
            # checkpoint key has _orig_mod but model doesn't → strip it
            without_orig = k.replace("._orig_mod.", ".")
            if without_orig in model_keys:
                new_sd[without_orig] = v
                continue
            # weight_norm/spectral_norm schema mismatch: drop the incompatible key.
            # Missing spectral_norm keys are filled in below from the fresh model state.
            if "parametrizations.weight.original" in k:
                continue
            # no mapping found — keep as-is so the error is visible
            new_sd[k] = v

        # Drop any keys whose tensor shapes don't match the current model (e.g. when
        # slm_layers changed, the WavLMDiscriminator input channels change and the same
        # wd module is registered under multiple paths: wd.*, wavlm_loss.wd.*,
        # gen_group.4.*, dsc_group.2.*).
        wd_shape_mismatch = False
        for k in list(new_sd.keys()):
            if k in fresh_model_sd and new_sd[k].shape != fresh_model_sd[k].shape:
                del new_sd[k]
                wd_shape_mismatch = True
        if wd_shape_mismatch:
            _LOGGER.warning(
                "Shape mismatch detected (slm_layers changed?): "
                "dropped stale keys. Affected modules will start from fresh initialisation."
            )

        # Fill any keys that ended up missing (e.g. spectral_norm _u/_v/original after
        # dropping weight_norm original0/original1, or wd keys dropped above) with fresh
        # model values so that strict=True load_state_dict succeeds.
        missing = model_keys - set(new_sd.keys())
        norm_mismatch = False
        if missing:
            fresh = fresh_model_sd
            n_filled = 0
            for mk in missing:
                if mk in fresh:
                    new_sd[mk] = fresh[mk]
                    n_filled += 1
                    if "parametrizations.weight" in mk:
                        norm_mismatch = True
            if n_filled:
                _LOGGER.warning(
                    "Filled %d missing keys from fresh model state "
                    "(norm mismatch=%s, wd shape mismatch=%s).",
                    n_filled, norm_mismatch, wd_shape_mismatch,
                )

        checkpoint["state_dict"] = new_sd

        # The optimizer parameter-group sizes changed (weight_norm adds extra params).
        # Clear the stale optimizer states so Lightning doesn't try to restore them.
        if (norm_mismatch or wd_shape_mismatch) and "optimizer_states" in checkpoint:
            _LOGGER.warning("Clearing optimizer states due to norm parametrization mismatch.")
            checkpoint["optimizer_states"] = []

    def reset_discriminators(self) -> None:
        """Re-initialise discriminator weights and move them to the current device.

        Call this before reintroducing adversarial losses after a mel-only warmup
        phase where the discriminators were offloaded to CPU and excluded from the
        optimizer. Fresh weights + fresh Adam states give a clean starting point
        and prevent erratic large-logit behaviour caused by stale/uninitialised
        optimizer momentum.
        """
        device = next(self.encoder.parameters()).device
        for module in (self.mpd, self.msd, self.wd):
            module.to(device)
            for m in module.modules():
                if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
        _LOGGER.info("Discriminator weights re-initialised on %s", device)

    def reset_wavlm_discriminator(self) -> None:
        """Re-initialise only the WavLM discriminator weights and move it to the current device."""
        device = next(self.encoder.parameters()).device
        self.wd.to(device)
        for m in self.wd.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        _LOGGER.info("WavLM discriminator weights re-initialised on %s", device)

    def set_golden_loader(
        self: SpeechAutoencoderModel,
        loader: DataLoader,
        golden_every: int = 10,
    ) -> None:
        """Attach a golden DataLoader whose batches are injected every N training steps."""
        self._golden_loader = loader
        self._golden_iter = iter(loader)
        self._golden_every = golden_every
        self._golden_batch_count = 0
        _LOGGER.info("Golden loader attached — injecting every %d steps", golden_every)

    @staticmethod
    def _move_batch_to_device(batch: Batch, device: torch.device) -> Batch:
        def _t(x: torch.Tensor | None) -> torch.Tensor | None:
            return x.to(device) if x is not None else None
        return Batch(
            spect_sequence=batch.spect_sequence.to(device),
            spect_seq_length=batch.spect_seq_length.to(device),
            audio_sequence=batch.audio_sequence.to(device),
            audio_seq_length=batch.audio_seq_length.to(device),
            token_sequence=_t(batch.token_sequence),
            token_seq_length=_t(batch.token_seq_length),
            token_seq_mask=_t(batch.token_seq_mask),
            latent_sequence=_t(batch.latent_sequence),
            latent_seq_length=_t(batch.latent_seq_length),
            langs=batch.langs,
            target_latent=_t(batch.target_latent),
            style_ttl=_t(batch.style_ttl),
            style_dp=_t(batch.style_dp),
        )

    def load_decoder_from_onnx(self: SpeechAutoencoderModel, onnx_path: str) -> None:
        """Replace the decoder with weights loaded from an ONNX file.

        Rebuilds ``gen_group`` so that ``configure_optimizers`` sees the
        correct parameter set.  Call this before ``trainer.fit()``.
        """
        self.decoder = SpeechDecoder.load_from_onnx(onnx_path)
        self.gen_group = nn.ModuleList(
            [self.encoder, self.decoder, self.mpd, self.msd, self.wd]
        )

    def save(
        self: SpeechAutoencoderModel, encoder_path: str, decoder_path: str
    ) -> None:
        self.encoder.save(encoder_path)
        self.decoder.save(decoder_path)

    def forward(self: SpeechAutoencoderModel, batch: Batch) -> torch.Tensor:
        x_speech = batch.audio_sequence
        x_latent_hat = self.encoder.encode(x_speech)
        return x_latent_hat

    def training_step_g(self: SpeechAutoencoderModel, batch: Batch) -> torch.Tensor:
        x_speech = batch.audio_sequence          # (B, 1, T_audio)
        x_spect = batch.spect_sequence           # (B, n_mels, T_spect)

        x_latent_hat = self.encoder(x_spect)     # (B, 24, T_spect)
        # Compress: fold n_codebooks consecutive mel frames into one token
        # (B, T_spect, 24) → compress → (B, T_spect//n_cb, 144) → (B, 144, T_latent)
        x_latent_hat, _ = self.temporal_compressor.compress(x_latent_hat)  # (B, 144, T_latent)

        x_speech_hat = self.decoder(x_latent_hat)  # (B, T_hat)  — flat waveform
        x_speech_hat = x_speech_hat.unsqueeze(1)   # (B, 1, T_hat)

        # Align lengths: integer pooling may cause ±n_cb sample mismatch vs real audio
        T_align = min(x_speech_hat.size(-1), x_speech.size(-1))
        x_speech = x_speech[..., :T_align].float()
        x_speech_hat = x_speech_hat[..., :T_align].float()

        use_adv = self._hp.c_gen > 0 or self._hp.c_dsc > 0
        use_slm = self._hp.c_slm > 0
        with torch.no_grad():
            x_speech_embed = self.wavlm_loss.encode(x_speech.detach()) if use_slm else []
        x_speech_hat_embed = self.wavlm_loss.encode(x_speech_hat) if use_slm else []

        # Crop to a short window for discriminator input — the discriminator only
        # needs a few thousand samples to judge waveform quality, and running it
        # on full-length sequences (307k samples at max_spect_length=600) is the
        # dominant training cost. This matches standard HiFi-GAN practice.
        dsc_len = self._hp.dsc_segment_size
        if use_adv and x_speech.size(-1) > dsc_len:
            dsc_start = torch.randint(0, x_speech.size(-1) - dsc_len, (1,)).item()
            x_speech_dsc = x_speech[..., dsc_start : dsc_start + dsc_len]
            x_speech_hat_dsc = x_speech_hat[..., dsc_start : dsc_start + dsc_len]
        else:
            x_speech_dsc = x_speech
            x_speech_hat_dsc = x_speech_hat

        # Save for discriminator training step (training_step_d)
        self._x_speech_hat = x_speech_hat_dsc
        self._x_latent_hat = x_latent_hat
        self._x_speech_embed = x_speech_embed
        self._x_speech_hat_embed = x_speech_hat_embed
        self._x_speech_trimmed = x_speech_dsc

        with torch.autocast(self.device.type, enabled=False):
            # Likelihood loss (Mel spectrogram multi-resolution STFT loss)
            loss_mel = self.stft_loss(
                x_speech.detach().squeeze(1), x_speech_hat.squeeze(1)
            ).mean()
            # SLM loss (skipped when c_slm=0 to avoid allocating WavLM activations)
            loss_slm = (
                self.wavlm_loss.loss_from_embeddings(x_speech_embed, x_speech_hat_embed).mean()
                if use_slm
                else torch.tensor(0.0, device=self.device)
            )
            # Generator loss on the discriminator crop (skipped when adversarial training is disabled)
            loss_gen = (
                self.generator_loss(x_speech_dsc.detach(), x_speech_hat_dsc).mean()
                if use_adv
                else torch.tensor(0.0, device=self.device)
            )
            # Latent distillation loss — only on golden batches (target_latent is not None)
            use_distill = self._hp.c_distill > 0 and batch.target_latent is not None
            if use_distill:
                target = batch.target_latent.to(x_latent_hat)  # type: ignore[union-attr]
                T = min(x_latent_hat.size(-1), target.size(-1))
                loss_distill = torch.nn.functional.mse_loss(
                    x_latent_hat[..., :T], target[..., :T]
                )
            else:
                loss_distill = torch.tensor(0.0, device=self.device)
            # Total generation loss
            loss_gen_all = (
                self._hp.c_gen * loss_gen
                + self._hp.c_slm * loss_slm
                + self._hp.c_mel * loss_mel
                + self._hp.c_distill * loss_distill
            )

            self.log_dict(
                {
                    "loss_gen": loss_gen,
                    "loss_slm": loss_slm,
                    "loss_mel": loss_mel,
                    "loss_gen_all": loss_gen_all,
                },
                batch_size=batch.audio_sequence.size(0),
            )
            # Log loss_distill only on golden batches so W&B shows the real value
            # rather than a 1/golden_every diluted mean.
            if use_distill:
                self.log(
                    "loss_distill",
                    loss_distill,
                    batch_size=batch.audio_sequence.size(0),
                    on_step=True,
                    on_epoch=False,
                )

            return loss_gen_all

    def training_step_d(self: SpeechAutoencoderModel, batch: Batch) -> torch.Tensor:
        # From training_step_g
        if (
            self._x_speech_hat is None
            or self._x_speech_embed is None
            or self._x_speech_hat_embed is None
            or self._x_speech_trimmed is None
        ):
            raise ValueError(
                "Generation training step must be called before discrimination step."
            )
        x_speech = self._x_speech_trimmed.detach()   # aligned real audio from gen step
        x_speech_hat = self._x_speech_hat.detach()
        x_speech_embed = [e.detach() for e in self._x_speech_embed]
        x_speech_hat_embed = [e.detach() for e in self._x_speech_hat_embed]

        # Clear cross-step state to prevent stale tensors being reused
        self._x_speech_hat = None
        self._x_latent_hat = None
        self._x_speech_embed = None
        self._x_speech_hat_embed = None
        self._x_speech_trimmed = None

        use_slm = self._hp.c_slm > 0
        use_r1 = self._hp.r1_gamma > 0
        with torch.autocast(self.device.type, enabled=False):
            # Discrimination adversarial loss
            loss_dsc = self.discriminator_loss(x_speech, x_speech_hat).mean()
            # SLM loss (skipped when c_slm=0)
            loss_dsc_slm = (
                self.wavlm_loss.discriminator_from_embeddings(
                    x_speech_embed, x_speech_hat_embed
                ).mean()
                if use_slm
                else torch.tensor(0.0, device=self.device)
            )
            # R1 gradient penalty — penalises large discriminator gradients on
            # real samples, preventing the discriminator from becoming overconfident
            # and producing unbounded logits regardless of LR or loss weights.
            if use_r1:
                x_real_r1 = x_speech.detach().requires_grad_(True)
                real_out_mpd, _, _, _ = self.mpd(x_real_r1, x_real_r1)
                # R1 is applied to MPD only. MSD uses STFT which produces large
                # output tensors (time × freq bins); summing all logits before
                # differentiating inflates the gradient norm by orders of magnitude
                # relative to MPD, causing loss_r1 to explode to ~10^11.
                # Spectral norm already constrains MSD's Lipschitz constant.
                real_sum = torch.stack([r.sum() for r in real_out_mpd]).sum()
                r1_grads = torch.autograd.grad(
                    outputs=real_sum,
                    inputs=x_real_r1,
                    create_graph=True,
                    retain_graph=True,
                )[0]
                loss_r1 = r1_grads.pow(2).reshape(r1_grads.size(0), -1).sum(1).mean()
            else:
                loss_r1 = torch.tensor(0.0, device=self.device)
            # Total discrimination loss
            loss_dsc_all = (
                self._hp.c_dsc * loss_dsc
                + self._hp.c_slm * loss_dsc_slm
                + self._hp.r1_gamma * 0.5 * loss_r1
            )

            self.log_dict(
                {
                    "loss_dsc": loss_dsc,
                    "loss_dsc_slm": loss_dsc_slm,
                    "loss_r1": loss_r1,
                    "loss_dsc_all": loss_dsc_all,
                },
                batch_size=batch.audio_sequence.size(0),
            )

            return loss_dsc_all

    def _fetch_golden_batch(self: SpeechAutoencoderModel) -> Batch:
        assert self._golden_loader is not None and self._golden_iter is not None
        try:
            golden_batch = next(self._golden_iter)
        except StopIteration:
            self._golden_iter = iter(self._golden_loader)
            golden_batch = next(self._golden_iter)
        return self._move_batch_to_device(golden_batch, self.device)

    def training_step(self: SpeechAutoencoderModel, batch: Batch) -> None:
        optimizers = self.optimizers()
        assert isinstance(optimizers, list)
        optimizer_g, optimizer_d = optimizers

        # Replace the regular batch with a golden batch every golden_every steps
        if (
            self._golden_loader is not None
            and self._golden_batch_count % self._golden_every == 0
        ):
            batch = self._fetch_golden_batch()
        self._golden_batch_count += 1

        self.toggle_optimizer(optimizer_g)
        loss_gen = self.training_step_g(batch)
        self.manual_backward(loss_gen)
        self.clip_gradients(optimizer_g, gradient_clip_val=self._hp.grad_clip)  # type: ignore[arg-type]
        optimizer_g.step()
        optimizer_g.zero_grad()
        self.untoggle_optimizer(optimizer_g)

        if self._hp.c_gen > 0 or self._hp.c_dsc > 0:
            self.toggle_optimizer(optimizer_d)
            loss_dsc = self.training_step_d(batch)
            self.manual_backward(loss_dsc)
            self.clip_gradients(optimizer_d, gradient_clip_val=self._hp.grad_clip)  # type: ignore[arg-type]
            optimizer_d.step()
            optimizer_d.zero_grad()
            self.untoggle_optimizer(optimizer_d)
        else:
            # Adversarial training disabled — clear cross-step state that training_step_d
            # would normally consume, to avoid stale tensors accumulating.
            self._x_speech_hat = None
            self._x_latent_hat = None
            self._x_speech_embed = None
            self._x_speech_hat_embed = None
            self._x_speech_trimmed = None

    def on_train_epoch_end(self: SpeechAutoencoderModel) -> None:
        for scheduler in self.lr_schedulers():  # type: ignore[union-attr]
            scheduler.step()

    def _val_metrics(
        self: SpeechAutoencoderModel,
        x_speech: torch.Tensor,
        x_speech_hat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mel_loss, mcd) for a (sub-)batch of aligned waveforms."""
        loss_mel = self.stft_loss(
            x_speech.squeeze(1), x_speech_hat.squeeze(1)
        ).mean()
        mcd = self.mcd(x_speech, x_speech_hat)
        return loss_mel, mcd

    def validation_step(
        self: SpeechAutoencoderModel, batch: Batch, batch_idx: int
    ) -> None:
        x_speech = batch.audio_sequence   # (B, 1, T_audio)
        x_spect  = batch.spect_sequence   # (B, n_mels, T_spect)

        with torch.no_grad():
            x_latent_hat = self.encoder(x_spect)
            x_latent_hat, _ = self.temporal_compressor.compress(x_latent_hat)
            x_speech_hat = self.decoder(x_latent_hat).unsqueeze(1)

        T_align = min(x_speech_hat.size(-1), x_speech.size(-1))
        x_speech     = x_speech[..., :T_align].float()
        x_speech_hat = x_speech_hat[..., :T_align].float()

        loss_mel, mcd = self._val_metrics(x_speech, x_speech_hat)
        batch_size = batch.audio_sequence.size(0)
        self.log("val_mel_loss", loss_mel, prog_bar=True, sync_dist=True, batch_size=batch_size)
        self.log("val_mcd",      mcd,      prog_bar=True, sync_dist=True, batch_size=batch_size)

        # Log a few audio samples to WandB on the first validation batch so
        # reconstruction quality can be heard directly rather than inferred from numbers.
        if batch_idx == 0 and isinstance(self.logger, WandbLogger):
            n = min(3, x_speech.size(0))
            sr = self._hp.sample_rate
            self.logger.experiment.log(
                {
                    "val_audio/real": [
                        wandb.Audio(x_speech[i, 0].cpu().float().numpy(), sample_rate=sr)
                        for i in range(n)
                    ],
                    "val_audio/reconstructed": [
                        wandb.Audio(x_speech_hat[i, 0].cpu().float().numpy(), sample_rate=sr)
                        for i in range(n)
                    ],
                },
                step=self.global_step,
            )

        if self._hp.val_per_language and batch.langs:
            lang_indices: dict[str, list[int]] = defaultdict(list)
            for i, lang in enumerate(batch.langs):
                lang_indices[lang].append(i)

            for lang, idxs in lang_indices.items():
                idx_t = torch.tensor(idxs, device=x_speech.device)
                lang_mel, lang_mcd = self._val_metrics(
                    x_speech[idx_t], x_speech_hat[idx_t]
                )
                self.log(f"val_mel_loss/{lang}", lang_mel, sync_dist=True, batch_size=len(idxs))
                self.log(f"val_mcd/{lang}",      lang_mcd, sync_dist=True, batch_size=len(idxs))

    def configure_optimizers(
        self: SpeechAutoencoderModel,
    ) -> tuple[
        Sequence[torch.optim.Optimizer], Sequence[torch.optim.lr_scheduler.LRScheduler]
    ]:
        lrs = [self._hp.learning_rate, self._hp.lr_discriminator]
        optimizers = [
            torch.optim.AdamW(
                [p for p in group.parameters() if p.requires_grad and p.is_cuda],
                lr=lr,
                betas=self._hp.betas,
                eps=self._hp.eps,
            )
            for group, lr in zip((self.gen_group, self.dsc_group), lrs)
        ]
        schedulers = [
            torch.optim.lr_scheduler.ExponentialLR(
                optimizer, gamma=self._hp.lr_decay
            )
            for optimizer in optimizers
        ]
        return optimizers, schedulers
