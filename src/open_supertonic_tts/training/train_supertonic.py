"""Train the Supertonic TTS: text-to-latent module or duration predictor.

The two parts are trained separately (``--training-mode ttl`` / ``dp``), as
in the paper.  Latents are computed on the fly from the cached spectrograms
with a frozen speech encoder (``--encoder-path``): train the speech
autoencoder first (``supertonic-train-autoencoder``), or use the released
``speech-encoder.pt`` to stay in Supertone's latent space.

At the end the trained modules are exported to ``<output-dir>/export/`` in the
layout ``SpeechGenerator.load_from_pt`` reads (TTL: text_encoder.pt,
vector_estimator.pt, ttl-style-encoder.pt; DP: duration_predictor.pt,
dp-style-encoder.pt).

    supertonic-train-tts --training-mode ttl \
        --dataset data/train.jsonl --encoder-path pt/speech-encoder.pt \
        --decoder-path pt/vocoder.pt --output-dir runs/tts_ttl
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import lightning
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from open_supertonic_tts.data.dataset import UtteranceDataModule
from open_supertonic_tts.lightning import SupertonicModel


_LOGGER = logging.getLogger("open_supertonic_tts.training.train_supertonic")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the Supertonic TTS model (text-to-latent + duration predictor)",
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
        help="Path(s) to dataset.jsonl file(s) produced by the preprocessor",
    )
    data.add_argument(
        "--encoder-path",
        required=True,
        metavar="PATH",
        help="Path to a pre-trained SpeechEncoder (.pt) used to encode latents on-the-fly",
    )
    data.add_argument(
        "--decoder-path",
        default=None,
        metavar="PATH",
        help="Vocoder (.pt) used only to log audio examples to W&B in ttl mode",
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
        "--max-seq-length",
        type=int,
        default=500,
        help="Maximum token sequence length; longer utterances are skipped",
    )

    # ---------------------------------------------------------------- model
    mdl = parser.add_argument_group("model")
    mdl.add_argument("--vocab-size", type=int, default=163)
    mdl.add_argument(
        "--latent-dim",
        type=int,
        default=144,
        help="Compressed latent dimension (output_dim of TemporalLatentCompressor)",
    )
    mdl.add_argument(
        "--compressed-dim",
        type=int,
        default=24,
        help="Per-frame latent dimension (output_dim of SpeechEncoder)",
    )

    # ------------------------------------------------------- text-to-latent
    ttl = parser.add_argument_group("text-to-latent module")
    ttl.add_argument("--ttl-stl-enc-hidden-dim", type=int, default=256)
    ttl.add_argument("--ttl-stl-enc-interm-dim", type=int, default=1024)
    ttl.add_argument("--ttl-stl-n-style", type=int, default=50)
    ttl.add_argument("--ttl-stl-enc-dim", type=int, default=256)
    ttl.add_argument("--ttl-stl-enc-cn-layers", type=int, default=6)
    ttl.add_argument("--ttl-txt-enc-hidden-dim", type=int, default=128)
    ttl.add_argument("--ttl-txt-enc-interm-dim", type=int, default=512)
    ttl.add_argument("--ttl-txt-enc-cn-layers", type=int, default=6)
    ttl.add_argument("--ttl-txt-enc-attn-layers", type=int, default=4)
    ttl.add_argument("--ttl-txt-enc-attn-heads", type=int, default=4)
    ttl.add_argument("--ttl-txt-enc-window-size", type=int, default=4)
    ttl.add_argument("--ttl-vf-est-hidden-dim", type=int, default=512)
    ttl.add_argument("--ttl-vf-est-interm-dim", type=int, default=1024)
    ttl.add_argument("--ttl-vf-est-blocks", type=int, default=4)
    ttl.add_argument("--ttl-vf-est-cn-layers", type=int, default=4)
    ttl.add_argument("--ttl-vf-est-time-emb-dim", type=int, default=64)

    # -------------------------------------------------- duration predictor
    dur = parser.add_argument_group("duration predictor")
    dur.add_argument("--dur-prd-hidden-dim", type=int, default=64)
    dur.add_argument("--dur-prd-interm-dim", type=int, default=256)
    dur.add_argument("--dur-prd-stl-n-style", type=int, default=8)
    dur.add_argument("--dur-prd-stl-enc-dim", type=int, default=16)
    dur.add_argument("--dur-prd-stl-cn-layers", type=int, default=4)
    dur.add_argument("--dur-prd-attn-layers", type=int, default=2)
    dur.add_argument("--dur-prd-attn-heads", type=int, default=2)
    dur.add_argument("--dur-prd-window-size", type=int, default=4)
    dur.add_argument("--dur-prd-cn-layers", type=int, default=6)
    dur.add_argument("--dur-prd-stl-emb-dim", type=int, default=128)
    dur.add_argument("--dur-prd-utt-enc-hidden-dim", type=int, default=64)
    dur.add_argument("--dur-prd-out-hidden-dim", type=int, default=128)

    # ---------------------------------------------------- speech decoder ref
    dec = parser.add_argument_group("speech decoder reference")
    dec.add_argument(
        "--dec-sample-rate",
        type=int,
        default=44100,
        help="Sample rate of the speech decoder (used to convert latent lengths to durations)",
    )
    dec.add_argument("--dec-base-chunk-size", type=int, default=512)
    dec.add_argument(
        "--sample-rate",
        type=int,
        default=44100,
        help="Audio sample rate (for WandB audio logging)",
    )

    # ------------------------------------------------------- latent settings
    lat = parser.add_argument_group("latent / flow-matching")
    lat.add_argument("--lat-ref-min-sec", type=float, default=0.2,
                     help="Shortest TTL reference crop in seconds (paper §4.2)")
    lat.add_argument("--lat-ref-max-sec", type=float, default=9.0,
                     help="Longest TTL reference crop in seconds (paper §4.2)")
    lat.add_argument("--lat-ref-max-ratio", type=float, default=0.5,
                     help="Reference crop may cover at most this fraction of the utterance")
    lat.add_argument("--lat-batch-exp-factor", type=int, default=4)
    lat.add_argument("--lat-prob-both-uncond", type=float, default=0.04)
    lat.add_argument("--lat-prob-text-uncond", type=float, default=0.01)
    lat.add_argument("--lat-sigma-min", type=float, default=1e-8)

    # ---------------------------------------------------------- optimiser
    opt = parser.add_argument_group("optimiser")
    opt.add_argument("--learning-rate", type=float, default=2e-4)
    opt.add_argument("--lr-decay", type=float, default=0.999875)
    opt.add_argument(
        "--training-mode",
        choices=("ttl", "dp"),
        default="ttl",
        help=(
            "ttl: train only the speech-generation path (TTLStyleEncoder + TextEncoder + VFE) "
            "using GT duration with time-reversal crop blindfold; "
            "dp: train only the duration-prediction path (DPStyleEncoder + DurationPredictor)"
        ),
    )

    # ----------------------------------------------------------- trainer
    tr = parser.add_argument_group("trainer")
    tr.add_argument("--max-epochs", type=int, default=500)
    tr.add_argument("--max-steps", type=int, default=-1, help="Stop after this many steps (-1: no limit)")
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
        "--val-check-interval",
        type=float,
        default=1.0,
        help="How often to run validation (fraction of epoch or integer steps)",
    )

    # ----------------------------------------------------------- output
    out = parser.add_argument_group("output")
    out.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for checkpoints",
    )
    out.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Resume training from a Lightning checkpoint",
    )

    # ----------------------------------------------------------- logging
    log = parser.add_argument_group("logging")
    log.add_argument(
        "--wandb-project",
        default=None,
        help="WandB project name (omit to disable WandB)",
    )
    log.add_argument("--wandb-run-name", default=None)
    log.add_argument("--debug", action="store_true")

    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ data
    data_module = UtteranceDataModule(
        dataset_paths=args.dataset_paths,
        validation_split=args.validation_split,
        num_test_examples=args.num_test_examples,
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        # Encoder encodes spectrograms → latents on-the-fly in the collate fn
        encoder_path=args.encoder_path,
    )

    # ----------------------------------------------------------------- model
    model = SupertonicModel(
        vocab_size=args.vocab_size,
        latent_dim=args.latent_dim,
        compressed_dim=args.compressed_dim,
        ttl_stl_enc_hidden_dim=args.ttl_stl_enc_hidden_dim,
        ttl_stl_enc_interm_dim=args.ttl_stl_enc_interm_dim,
        ttl_stl_n_style=args.ttl_stl_n_style,
        ttl_stl_enc_dim=args.ttl_stl_enc_dim,
        ttl_stl_enc_cn_layers=args.ttl_stl_enc_cn_layers,
        ttl_txt_enc_hidden_dim=args.ttl_txt_enc_hidden_dim,
        ttl_txt_enc_interm_dim=args.ttl_txt_enc_interm_dim,
        ttl_txt_enc_cn_layers=args.ttl_txt_enc_cn_layers,
        ttl_txt_enc_attn_layers=args.ttl_txt_enc_attn_layers,
        ttl_txt_enc_attn_heads=args.ttl_txt_enc_attn_heads,
        ttl_txt_enc_window_size=args.ttl_txt_enc_window_size,
        ttl_vf_est_hidden_dim=args.ttl_vf_est_hidden_dim,
        ttl_vf_est_interm_dim=args.ttl_vf_est_interm_dim,
        ttl_vf_est_blocks=args.ttl_vf_est_blocks,
        ttl_vf_est_cn_layers=args.ttl_vf_est_cn_layers,
        ttl_vf_est_time_emb_dim=args.ttl_vf_est_time_emb_dim,
        dur_prd_hidden_dim=args.dur_prd_hidden_dim,
        dur_prd_interm_dim=args.dur_prd_interm_dim,
        dur_prd_stl_n_style=args.dur_prd_stl_n_style,
        dur_prd_stl_enc_dim=args.dur_prd_stl_enc_dim,
        dur_prd_stl_cn_layers=args.dur_prd_stl_cn_layers,
        dur_prd_attn_layers=args.dur_prd_attn_layers,
        dur_prd_attn_heads=args.dur_prd_attn_heads,
        dur_prd_window_size=args.dur_prd_window_size,
        dur_prd_cn_layers=args.dur_prd_cn_layers,
        dur_prd_stl_emb_dim=args.dur_prd_stl_emb_dim,
        dur_prd_utt_enc_hidden_dim=args.dur_prd_utt_enc_hidden_dim,
        dur_prd_out_hidden_dim=args.dur_prd_out_hidden_dim,
        dec_sample_rate=args.dec_sample_rate,
        dec_base_chunk_size=args.dec_base_chunk_size,
        lat_ref_min_sec=args.lat_ref_min_sec,
        lat_ref_max_sec=args.lat_ref_max_sec,
        lat_ref_max_ratio=args.lat_ref_max_ratio,
        lat_batch_exp_factor=args.lat_batch_exp_factor,
        lat_prob_both_uncond=args.lat_prob_both_uncond,
        lat_prob_text_uncond=args.lat_prob_text_uncond,
        lat_sigma_min=args.lat_sigma_min,
        learning_rate=args.learning_rate,
        lr_decay=args.lr_decay,
        training_mode=args.training_mode,
        sample_rate=args.sample_rate,
    )
    model.set_example_decoder(args.decoder_path)

    # --------------------------------------------------------------- callbacks
    monitor = "loss_matching" if args.training_mode == "ttl" else "loss_duration"
    checkpoint_callback = ModelCheckpoint(
        dirpath=args.output_dir / "checkpoints",
        filename=f"supertonic-{args.training_mode}-{{epoch:04d}}-{{{monitor}:.4f}}",
        monitor=monitor,
        mode="min",
        save_top_k=3,
        save_last=True,
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    callbacks = [checkpoint_callback, lr_monitor]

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

    # --------------------------------------------------------------- trainer
    accelerator = "gpu" if args.gpus > 0 else "cpu"
    devices = args.gpus if args.gpus > 0 else 1

    trainer = lightning.Trainer(
        max_epochs=args.max_epochs,
        max_steps=args.max_steps,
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
    _LOGGER.info("Starting Supertonic training — output dir: %s", args.output_dir)
    trainer.fit(
        model,
        datamodule=data_module,
        ckpt_path=str(args.resume_from) if args.resume_from else None,
    )

    # ---------------------------------------------------------------- export
    from open_supertonic_tts.export import export_checkpoint

    ckpt = checkpoint_callback.best_model_path or checkpoint_callback.last_model_path
    if ckpt:
        for p in export_checkpoint(ckpt, args.output_dir / "export"):
            _LOGGER.info("Exported %s", p)


if __name__ == "__main__":
    main()
