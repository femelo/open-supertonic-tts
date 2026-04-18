"""Training script for SpeechAutoencoderModel (encoder + decoder + discriminators).

Supports both audio-only datasets (preprocessed with --dataset-format audio)
and full TTS datasets; only the audio / spectrogram columns are used.

Usage example
-------------
python -m supertonic_tts.train_autoencoder \
    --dataset /path/to/dataset.jsonl \
    --output-dir ./runs/autoencoder \
    --max-epochs 500 \
    --batch-size 8 \
    --gpus 1
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from rich.logging import RichHandler

import torch
import torch._inductor.config as config
import lightning
from lightning.pytorch.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import WandbLogger

from supertonic_tts.data.dataset import UtteranceDataModule
from supertonic_tts.lightning import SpeechAutoencoderModel


config.triton.cudagraph_skip_dynamic_graphs = True
config.triton.cudagraphs = False  # disable CUDA graph capture; private pool was eating ~9GB


_LOGGER = logging.getLogger("supertonic_tts.train_autoencoder")


class TerminalMetricsCallback(lightning.Callback):
    """Prints a compact metrics summary to the terminal every N training steps."""

    _KEYS = (
        "loss_gen_all",
        "loss_mel",
        "loss_gen",
        "loss_dsc",
        "loss_slm",
        "val_mel_loss",
        "val_mcd",
    )

    def __init__(self, log_every_n_steps: int = 200) -> None:
        self.log_every_n_steps = log_every_n_steps
        self._t_last: float = 0.0
        self._batches_since_log: int = 0
        self._total_batches: int = 0

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:  # type: ignore[override]  # noqa: ARG002
        if self._t_last == 0.0:
            self._t_last = time.perf_counter()

    def on_train_batch_end(
        self,
        trainer: lightning.Trainer,
        pl_module: lightning.LightningModule,
        outputs: object,
        batch: object,
        batch_idx: int,
    ) -> None:
        self._batches_since_log += 1
        self._total_batches += 1
        if self._total_batches % self.log_every_n_steps != 0:
            return
        now = time.perf_counter()
        secs_per_step = (now - self._t_last) / max(self._batches_since_log, 1)
        self._t_last = now
        self._batches_since_log = 0

        metrics = trainer.callback_metrics
        parts = [
            f"epoch={trainer.current_epoch}  step={trainer.global_step + 1}",
            f"s/step={secs_per_step:.2f}",
        ]
        for key in self._KEYS:
            if key in metrics:
                parts.append(f"{key}={metrics[key]:.4f}")
        _LOGGER.info("  |  ".join(parts))

    def on_validation_epoch_end(
        self,
        trainer: lightning.Trainer,
        pl_module: lightning.LightningModule,
    ) -> None:
        metrics = trainer.callback_metrics
        parts = [f"[val] epoch={trainer.current_epoch}"]
        for key in self._KEYS:
            if key in metrics:
                parts.append(f"{key}={metrics[key]:.4f}")
        if len(parts) > 1:
            _LOGGER.info("  |  ".join(parts))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the Supertonic speech autoencoder",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ------------------------------------------------------------------ data
    data = parser.add_argument_group("data")
    data.add_argument(
        "--dataset",
        dest="dataset_paths",
        metavar="PATH",
        nargs="+",
        required=True,
        help="Path(s) to training dataset.jsonl file(s) produced by the preprocessor",
    )
    data.add_argument(
        "--val-dataset",
        dest="val_dataset_paths",
        metavar="PATH",
        nargs="+",
        default=None,
        help="Path(s) to pre-split validation dataset.jsonl file(s). "
             "When provided, --validation-split is ignored and no utterances are "
             "held out from the training set.",
    )
    data.add_argument(
        "--validation-split",
        type=float,
        default=0.02,
        help="Fraction of data held out for validation",
    )
    data.add_argument(
        "--num-test-examples",
        type=int,
        default=50,
        help="Number of examples held out for testing",
    )
    data.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )
    data.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader worker processes",
    )
    data.add_argument(
        "--segment-size",
        type=int,
        default=8192,
        help="Minimum audio segment length in samples (shorter clips are zero-padded)",
    )
    data.add_argument(
        "--max-spect-length",
        type=int,
        default=None,
        metavar="T",
        help="Randomly crop spectrograms (and matching audio) to at most T frames per batch item. "
             "Strongly recommended to limit memory usage on long utterances.",
    )

    # --------------------------------------------------------------- encoder
    enc = parser.add_argument_group("encoder architecture")
    enc.add_argument("--enc-input-channels", type=int, default=228)
    enc.add_argument("--enc-hidden-dim", type=int, default=512)
    enc.add_argument("--enc-interm-dim", type=int, default=2048)
    enc.add_argument("--enc-cn-n-layers", type=int, default=10)
    enc.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        default=False,
        help="Enable gradient checkpointing on encoder ConvNextBlocks to reduce activation "
             "memory at the cost of ~30%% extra compute",
    )

    # --------------------------------------------------------------- decoder
    dec = parser.add_argument_group("decoder architecture")
    dec.add_argument("--dec-input-channels", type=int, default=24)
    dec.add_argument("--dec-n-codebooks", type=int, default=6)
    dec.add_argument("--dec-hidden-dim", type=int, default=512)
    dec.add_argument("--dec-output-dim", type=int, default=512)
    dec.add_argument("--dec-interm-dim", type=int, default=2048)
    dec.add_argument(
        "--decoder-onnx",
        type=Path,
        default=None,
        metavar="PATH",
        help="Load decoder weights from an ONNX file instead of initialising randomly",
    )
    dec.add_argument(
        "--freeze-decoder",
        action="store_true",
        default=False,
        help="Freeze decoder weights (useful when fine-tuning only the encoder)",
    )

    # ---------------------------------------------------------- discriminator
    dsc = parser.add_argument_group("discriminator")
    dsc.add_argument(
        "--reset-discriminators",
        action="store_true",
        default=False,
        help="Re-initialise discriminator weights before training. Use when reintroducing "
             "adversarial losses after a warmup phase where discriminators were offloaded "
             "to CPU and excluded from the optimizer.",
    )
    dsc.add_argument(
        "--reset-wavlm-discriminator",
        action="store_true",
        default=False,
        help="Re-initialise only the WavLM discriminator weights before training.",
    )
    dsc.add_argument(
        "--use-spectral-norm",
        action="store_true",
        default=False,
        help="Use spectral norm instead of weight norm in discriminators",
    )
    dsc.add_argument(
        "--dsc-segment-size",
        type=int,
        default=65536,
        metavar="SAMPLES",
        help="Audio segment length fed to the discriminators. Shorter = faster. "
             "Hard minimum: 43008 samples — the MSD's largest sub-discriminator "
             "(fft=2048, hop=512) needs ≥81 time frames or the Conv2d stack "
             "collapses the time dimension to 1 before the final 3×3 kernel. "
             "65536 ≈ 1.5s at 44.1kHz is a safe default. "
             "The mel loss still uses the full sequence; only adversarial passes are cropped.",
    )

    # --------------------------------------------------------------- WavLM
    slm = parser.add_argument_group("WavLM / SLM loss")
    slm.add_argument(
        "--slm-model",
        default="microsoft/wavlm-base-plus",
        help="HuggingFace model ID for the WavLM discriminator",
    )
    slm.add_argument("--slm-sr", type=int, default=16000)
    slm.add_argument(
        "--slm-layers",
        type=int,
        default=7,
        help="Number of WavLM layers to use for SLM loss and WavLM discriminator (first N layers). "
             "Default 7 uses only acoustic/phonetic layers, excluding higher semantic layers.",
    )
    slm.add_argument(
        "--sample-rate",
        type=int,
        default=44100,
        help="Audio sample rate used during preprocessing",
    )

    # ------------------------------------------------------- loss weights
    loss = parser.add_argument_group("loss weights")
    loss.add_argument("--c-mel", type=float, default=45.0)
    loss.add_argument("--c-gen", type=float, default=1.0)
    loss.add_argument("--c-dsc", type=float, default=1.0)
    loss.add_argument("--c-slm", type=float, default=1.0)
    loss.add_argument(
        "--r1-gamma",
        type=float,
        default=10.0,
        help="R1 gradient penalty weight for the discriminator. Penalises large "
             "discriminator gradients on real samples, preventing logit explosion. "
             "Set to 0 to disable. Typical range: 1–10.",
    )

    # ---------------------------------------------------------- optimiser
    opt = parser.add_argument_group("optimiser")
    opt.add_argument("--learning-rate", type=float, default=2e-4)
    opt.add_argument(
        "--lr-discriminator",
        type=float,
        default=None,
        metavar="LR",
        help="Learning rate for the discriminator optimiser (TTUR). "
             "Defaults to learning_rate / 5. Set explicitly to override.",
    )
    opt.add_argument("--lr-decay", type=float, default=0.999875)
    opt.add_argument("--grad-clip", type=float, default=1.0)

    # ----------------------------------------------------------- trainer
    tr = parser.add_argument_group("trainer")
    tr.add_argument("--max-epochs", type=int, default=500)
    tr.add_argument(
        "--gpus",
        type=int,
        default=1,
        help="Number of GPUs (0 = CPU)",
    )
    tr.add_argument(
        "--precision",
        choices=("32", "16-mixed", "bf16-mixed"),
        default="16-mixed",
        help="Floating-point precision",
    )
    tr.add_argument(
        "--accumulate-grad-batches",
        type=int,
        default=1,
    )
    tr.add_argument(
        "--compile",
        action="store_true",
        default=False,
        help="Apply torch.compile to the encoder and decoder for faster training "
             "(requires PyTorch >= 2.0; adds a one-time compilation overhead on the "
             "first batch)",
    )
    tr.add_argument(
        "--compile-mode",
        default="default",
        choices=("default", "reduce-overhead", "max-autotune"),
        help="torch.compile mode (default: 'default'). "
             "'reduce-overhead' lowers per-step CPU overhead via CUDA graphs. "
             "'max-autotune' searches for the fastest kernel configuration (slow to compile).",
    )
    tr.add_argument(
        "--val-check-interval",
        type=int,
        default=1000,
        metavar="STEPS",
        help="Run validation every N training steps. At B=64 on 953K utterances "
             "one epoch is ~14,900 steps, so 1000 steps ≈ every 4 minutes at "
             "typical throughput — fine-grained enough to catch divergence early.",
    )

    # ----------------------------------------------------------- output
    out = parser.add_argument_group("output")
    out.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for checkpoints and exported encoder/decoder weights",
    )
    out.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Resume training from a Lightning checkpoint",
    )
    out.add_argument(
        "--checkpoint-every-n-steps",
        type=int,
        default=2000,
        metavar="N",
        help="Save a periodic checkpoint every N training steps regardless of metric "
             "improvement. At B=64 on 953K utterances, 2000 steps ≈ every ~8 minutes.",
    )

    # ----------------------------------------------------------- logging
    log = parser.add_argument_group("logging")
    log.add_argument(
        "--val-per-language",
        action="store_true",
        default=False,
        help="Log val_mcd/{lang} and val_mel_loss/{lang} curves in addition to "
             "the aggregated metrics. Requires --val-dataset to be effective.",
    )
    log.add_argument(
        "--wandb-project",
        default=None,
        help="WandB project name (omit to disable WandB)",
    )
    log.add_argument("--wandb-run-name", default=None)
    log.add_argument(
        "--terminal-log-every",
        type=int,
        default=200,
        metavar="N",
        help="Print a metrics summary to the terminal every N training steps",
    )
    log.add_argument("--debug", action="store_true")

    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(name)s: %(message)s",
        handlers=[RichHandler(rich_tracebacks=True, show_time=False)],
    )

    torch.set_float32_matmul_precision("high")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # MSD hard minimum: fft=2048 sub-discriminator needs ≥81 time frames,
    # which requires T ≥ (81-1)*512+2048 = 43008 samples (center=False).
    _MSD_MIN = 43008
    if args.dsc_segment_size < _MSD_MIN:
        parser.error(
            f"--dsc-segment-size {args.dsc_segment_size} is too small. "
            f"The MSD fft=2048 sub-discriminator collapses the time dimension "
            f"to <3 frames, causing a Conv2d kernel-size error. "
            f"Minimum: {_MSD_MIN} samples."
        )

    # ------------------------------------------------------------------ data
    # Round max_spect_length down to the nearest multiple of dec_n_codebooks so
    # that TemporalLatentCompressor.compress never needs to zero-pad, avoiding
    # a decoder output that is slightly longer than the real audio.
    if args.max_spect_length is not None:
        n_cb = args.dec_n_codebooks
        args.max_spect_length = (args.max_spect_length // n_cb) * n_cb

    data_module = UtteranceDataModule(
        dataset_paths=args.dataset_paths,
        validation_split=args.validation_split,
        num_test_examples=args.num_test_examples,
        # max_seq_length is irrelevant for audio-only datasets (token_sequence
        # is None), but UtteranceDataModule requires the argument.
        max_seq_length=10_000,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        # No encoder_path: the autoencoder trains from raw audio / spectrograms,
        # not from pre-encoded latents.
        encoder_path=None,
        max_spect_length=args.max_spect_length,
        val_dataset_paths=args.val_dataset_paths,
        # Ensure short utterances are padded to at least the discriminator segment
        # size so the fallback path in training_step never feeds sub-minimum audio.
        min_audio_length=max(args.segment_size, args.dsc_segment_size),
    )

    # ----------------------------------------------------------------- model
    model = SpeechAutoencoderModel(
        enc_input_channels=args.enc_input_channels,
        enc_hidden_dim=args.enc_hidden_dim,
        enc_interm_dim=args.enc_interm_dim,
        enc_cn_n_layers=args.enc_cn_n_layers,
        dec_input_channels=args.dec_input_channels,
        dec_hidden_dim=args.dec_hidden_dim,
        dec_output_dim=args.dec_output_dim,
        dec_interm_dim=args.dec_interm_dim,
        use_spectral_norm=args.use_spectral_norm,
        slm_model=args.slm_model,
        slm_sr=args.slm_sr,
        slm_layers=args.slm_layers,
        sample_rate=args.sample_rate,
        c_mel=args.c_mel,
        c_gen=args.c_gen,
        c_dsc=args.c_dsc,
        c_slm=args.c_slm,
        learning_rate=args.learning_rate,
        lr_discriminator=args.lr_discriminator,
        lr_decay=args.lr_decay,
        grad_clip=args.grad_clip,
        val_per_language=args.val_per_language,
        dsc_segment_size=args.dsc_segment_size,
        r1_gamma=args.r1_gamma,
        enc_gradient_checkpointing=args.gradient_checkpointing,
    )

    # --------------------------------------------------------------- callbacks
    # Best checkpoints by val_mel_loss — comparable across warmup and adversarial
    # phases since it doesn't change definition when c_gen/c_dsc are reintroduced.
    best_checkpoint_callback = ModelCheckpoint(
        dirpath=args.output_dir / "checkpoints",
        filename="best-{epoch:04d}-{val_mel_loss:.4f}",
        monitor="val_mel_loss",
        mode="min",
        save_top_k=5,
        save_last=True,
    )
    # Periodic checkpoint every N steps regardless of metric, so there is always
    # a recent save to fall back to when stopping manually mid-training.
    periodic_checkpoint_callback = ModelCheckpoint(
        dirpath=args.output_dir / "checkpoints",
        filename="periodic-{step:07d}",
        every_n_train_steps=args.checkpoint_every_n_steps,
        save_top_k=-1,  # keep all periodic checkpoints
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    terminal_logger = TerminalMetricsCallback(log_every_n_steps=args.terminal_log_every)
    callbacks = [
        best_checkpoint_callback,
        periodic_checkpoint_callback,
        lr_monitor,
        terminal_logger,
    ]

    # ---------------------------------------------------------------- logger
    logger: lightning.pytorch.loggers.Logger | bool  # type: ignore[name-defined]
    if args.wandb_project:
        logger = WandbLogger(
            project=args.wandb_project,
            name=args.wandb_run_name,
            save_dir=str(args.output_dir),
        )
    else:
        logger = True  # default TensorBoard logger

    # ----------------------------------------- reset discriminators if requested
    if args.reset_discriminators:
        model.reset_discriminators()
        _LOGGER.info(
            "Discriminators re-initialised — use this when reintroducing adversarial "
            "losses after a warmup phase where discriminators were offloaded to CPU."
        )
    if args.reset_wavlm_discriminator:
        model.reset_wavlm_discriminator()

    # --------------------------------------------------- load decoder from ONNX
    if args.decoder_onnx:
        model.load_decoder_from_onnx(str(args.decoder_onnx))
        _LOGGER.info("Decoder loaded from ONNX: %s", args.decoder_onnx)

    # --------------------------------------------------------- freeze decoder
    if args.freeze_decoder:
        model.decoder.requires_grad_(False)
        _LOGGER.info("Decoder parameters frozen")

    # --------------------------------------------------------- torch.compile
    if args.compile:
        model.encoder = torch.compile(model.encoder, mode=args.compile_mode)  # type: ignore[assignment]
        model.decoder = torch.compile(model.decoder, mode=args.compile_mode)  # type: ignore[assignment]
        _LOGGER.info("torch.compile applied to encoder and decoder (mode=%s)", args.compile_mode)

    # --------------------------------------------------------------- trainer
    accelerator = "gpu" if args.gpus > 0 else "cpu"
    devices = args.gpus if args.gpus > 0 else 1

    trainer = lightning.Trainer(
        max_epochs=args.max_epochs,
        accelerator=accelerator,
        devices=devices,
        precision=args.precision,
        accumulate_grad_batches=args.accumulate_grad_batches,
        val_check_interval=args.val_check_interval,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=10,
    )

    # ------------------------------------------------------------------ fit
    _LOGGER.info(
        "Starting autoencoder training — output dir: %s", args.output_dir
    )
    trainer.fit(
        model,
        datamodule=data_module,
        ckpt_path=str(args.resume_from) if args.resume_from else None,
    )

    # ------------------------------------------------ export encoder/decoder
    best_ckpt = best_checkpoint_callback.best_model_path
    if best_ckpt:
        _LOGGER.info("Loading best checkpoint: %s", best_ckpt)
        model = SpeechAutoencoderModel.load_from_checkpoint(best_ckpt)

    encoder_path = str(args.output_dir / "encoder.pt")
    decoder_path = str(args.output_dir / "decoder.pt")
    model.save(encoder_path, decoder_path)
    _LOGGER.info("Saved encoder → %s", encoder_path)
    _LOGGER.info("Saved decoder → %s", decoder_path)


if __name__ == "__main__":
    main()
