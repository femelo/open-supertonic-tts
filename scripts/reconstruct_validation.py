"""Reconstruct the p% worst validation clips (by mel_loss × MCD) per language.

Pass 1 — score every clip in the validation set without saving audio.
Pass 2 — re-encode/decode only the selected worst clips and write WAVs.

Output structure: <output-dir>/<lang>/<rank>_score<value>.wav
  rank 00000 = worst clip for that language.

Usage
-----
python scripts/reconstruct_validation.py \\
    --checkpoint runs/autoencoder/last.ckpt \\
    --val-dataset data/val_en.jsonl data/val_fr.jsonl \\
    --output-dir /tmp/worst_clips
"""
from __future__ import annotations

import argparse
import logging
import math
from collections import defaultdict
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
        description="Save the p%% worst reconstructed validation clips per language",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--checkpoint", required=True, metavar="PATH",
                   help="Lightning .ckpt file (contains encoder and decoder)")
    p.add_argument("--val-dataset", dest="val_dataset_paths", nargs="+",
                   required=True, metavar="PATH",
                   help="Validation dataset .jsonl file(s)")
    p.add_argument("--output-dir", required=True, metavar="PATH",
                   help="Root output folder; clips saved in <output-dir>/<lang>/")
    p.add_argument("--top-p", type=float, default=1.0, metavar="P",
                   help="Percentage of worst clips to save per language (default: 1%%)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--segment-size", type=int, default=8192,
                   help="Minimum audio segment length passed to collate (match training value)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def score_batch(
    model: SpeechAutoencoderModel,
    batch: Batch,
    device: torch.device,
) -> tuple[list[str], list[float], torch.Tensor]:
    """Returns (langs, per-sample scores, reconstructed audio (B,1,T)) for one batch."""
    x_spect = batch.spect_sequence.to(device)
    x_audio = batch.audio_sequence.to(device)
    lengths = batch.audio_seq_length          # (B,) actual audio lengths before padding
    langs = batch.langs or ["unk"] * x_spect.size(0)

    with torch.no_grad():
        x_lat = model.encoder(x_spect)
        x_lat, _ = model.temporal_compressor.compress(x_lat)
        x_hat = model.decoder(x_lat).unsqueeze(1)   # (B, 1, T_hat)

    scores: list[float] = []
    B = x_spect.size(0)
    for i in range(B):
        L = min(int(lengths[i]), x_hat.size(-1), x_audio.size(-1))
        ref_i = x_audio[i:i+1, :, :L].float()
        hat_i = x_hat[i:i+1, :, :L].float()
        mel = model.stft_loss(ref_i.squeeze(1), hat_i.squeeze(1)).item()
        mcd = model.mcd(ref_i, hat_i).item()
        scores.append(mel * mcd)

    return langs, scores, x_hat.float().cpu()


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

    # ----------------------------------------------------------- pass 1: score
    _LOG.info("Pass 1 — scoring %d clips …", len(dataset))
    # all_scores[i] = (lang, score, dataset_idx)
    all_scores: list[tuple[str, float, int]] = []
    global_idx = 0

    for batch_idx, batch in enumerate(loader):
        assert isinstance(batch, Batch)
        langs, scores, _ = score_batch(model, batch, device)
        for lang, score in zip(langs, scores):
            all_scores.append((lang, score, global_idx))
            global_idx += 1
        if (batch_idx + 1) % 50 == 0:
            _LOG.info("  scored %d / %d …", global_idx, len(dataset))

    # ------------------------------------------- select worst p% per language
    by_lang: dict[str, list[tuple[str, float, int]]] = defaultdict(list)
    for entry in all_scores:
        by_lang[entry[0]].append(entry)

    # dataset_idx → (lang, rank_within_lang)
    selected: dict[int, tuple[str, int]] = {}
    for lang, entries in sorted(by_lang.items()):
        n = max(1, math.ceil(len(entries) * args.top_p / 100.0))
        worst = sorted(entries, key=lambda x: x[1], reverse=True)[:n]
        _LOG.info("  %s: %d clips total → selecting %d worst", lang, len(entries), n)
        for rank, (_, score, idx) in enumerate(worst):
            selected[idx] = (lang, rank)

    # ------------------------------------------ pass 2: re-encode and save
    _LOG.info("Pass 2 — saving %d clips …", len(selected))
    saved = 0

    # Iterate dataset in order and save only selected indices
    for idx in sorted(selected):
        lang, rank = selected[idx]
        utt = dataset[idx]

        spect = utt.spectrogram.unsqueeze(0).to(device)   # (1, n_mels, T)

        with torch.no_grad():
            x_lat = model.encoder(spect)
            x_lat, _ = model.temporal_compressor.compress(x_lat)
            x_hat = model.decoder(x_lat)[0].float().cpu()  # (T_audio,)

        lang_dir = output_dir / lang
        lang_dir.mkdir(parents=True, exist_ok=True)

        # Score from pass 1 for the filename
        _, score, _ = all_scores[idx]
        out_path = lang_dir / f"{rank:05d}_score{score:.4f}.wav"
        torchaudio.save(str(out_path), x_hat.unsqueeze(0), sample_rate)
        saved += 1

    _LOG.info("Done — %d files written to %s", saved, output_dir)


if __name__ == "__main__":
    main()
