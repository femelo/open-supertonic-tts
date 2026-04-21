"""Reconstruct validation audio through encoder → decoder and save by language.

Usage
-----
python scripts/reconstruct_validation.py \\
    --checkpoint runs/autoencoder/last.ckpt \\
    --val-dataset data/val.jsonl \\
    --output-dir /tmp/reconstructed
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import torchaudio

from supertonic_tts.data.dataset import UtteranceDataset, UtteranceCollate, Batch
from supertonic_tts.lightning import SpeechAutoencoderModel
from torch.utils.data import DataLoader


logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
_LOG = logging.getLogger(__name__)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Reconstruct validation audio through encoder → decoder",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--checkpoint", required=True, metavar="PATH",
                   help="Lightning .ckpt file (contains both encoder and decoder)")
    p.add_argument("--val-dataset", dest="val_dataset_paths", nargs="+",
                   required=True, metavar="PATH",
                   help="Validation dataset .jsonl file(s)")
    p.add_argument("--output-dir", required=True, metavar="PATH",
                   help="Root output folder; audio saved in <output-dir>/<lang>/")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--segment-size", type=int, default=8192,
                   help="Minimum audio segment length passed to collate (should match training)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)

    # ------------------------------------------------------------------ model
    _LOG.info("Loading checkpoint: %s", args.checkpoint)
    model = SpeechAutoencoderModel.load_from_checkpoint(
        args.checkpoint, map_location=device
    )
    model.eval()
    model.to(device)

    sample_rate: int = model._hp.sample_rate

    # ------------------------------------------------------------------ data
    dataset = UtteranceDataset(args.val_dataset_paths)
    collate_fn = UtteranceCollate(segment_size=args.segment_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2,
        drop_last=False,
    )

    # Track per-language file counters for unique naming
    lang_counters: dict[str, int] = {}

    # -------------------------------------------------------- reconstruction
    total = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            assert isinstance(batch, Batch)
            x_spect = batch.spect_sequence.to(device)     # (B, n_mels, T_spect)
            x_audio = batch.audio_sequence                 # (B, 1, T_audio) — reference
            langs = batch.langs or ["unk"] * x_spect.size(0)

            x_lat = model.encoder(x_spect)                 # (B, 24, T_spect)
            x_lat, _ = model.temporal_compressor.compress(x_lat)  # (B, 144, T_lat)
            x_hat = model.decoder(x_lat).unsqueeze(1)      # (B, 1, T_audio_hat)

            # Trim to the shorter of reference / reconstructed
            T = min(x_hat.size(-1), x_audio.size(-1))
            x_hat = x_hat[..., :T].float().cpu()

            for i, lang in enumerate(langs):
                lang_dir = output_dir / lang
                lang_dir.mkdir(parents=True, exist_ok=True)

                counter = lang_counters.get(lang, 0)
                lang_counters[lang] = counter + 1

                out_path = lang_dir / f"{counter:05d}.wav"
                torchaudio.save(str(out_path), x_hat[i], sample_rate)

            total += len(langs)
            if (batch_idx + 1) % 10 == 0:
                _LOG.info("  processed %d utterances …", total)

    _LOG.info("Done — %d files written to %s", total, output_dir)


if __name__ == "__main__":
    main()
