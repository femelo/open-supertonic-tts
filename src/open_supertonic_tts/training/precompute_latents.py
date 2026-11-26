"""Pre-compute compressed latents from a preprocessed speech dataset.

Reads the dataset.jsonl produced by preprocess.py, runs each spectrogram
through the frozen SpeechEncoder + TemporalLatentCompressor, saves the
compressed latent as a .pt file, and writes a new manifest
(latents_dataset.jsonl) with latent_path and duration fields added.

Short utterances (latent length < --min-lat-frames) are skipped with a
warning since they are too short to provide a full crop for the TTL encoder.

Usage
-----
python -m open_supertonic_tts.training.precompute_latents \\
    --dataset     /data/train/dataset.jsonl \\
    --encoder     pt/speech-encoder.pt \\
    --output-dir  /data/train/latents/ \\
    --manifest    /data/train/latents_dataset.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechEncoder
from open_supertonic_tts.models.modules.text_to_latent_encoding.temporal_compressor import (
    TemporalLatentCompressor,
)

_LOGGER = logging.getLogger("precompute_latents")


def _load_encoder(path: str) -> SpeechEncoder:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, SpeechEncoder):
        return obj
    if hasattr(obj, "_orig_mod") and isinstance(obj._orig_mod, SpeechEncoder):
        return obj._orig_mod
    if isinstance(obj, dict):
        from open_supertonic_tts.lightning import SpeechAutoencoderModel
        model = SpeechAutoencoderModel.load_from_checkpoint(path, map_location="cpu")
        return model.encoder
    raise ValueError(f"Cannot load SpeechEncoder from {path!r}: unexpected type {type(obj).__name__}")


class _SpecDataset(Dataset):
    """Loads spectrograms and audio tensors from disk for parallel I/O prefetching."""

    def __init__(self, items: list[dict]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        try:
            spect = torch.load(item["entry"]["spect_path"], weights_only=True)  # (n_mels, T)
            audio = torch.load(item["entry"]["audio_path"], weights_only=True)  # (1, T) or (T,)
        except Exception:
            return None, 0, idx
        return spect, int(audio.numel()), idx


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-compute compressed latents from a preprocessed speech dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset",    type=Path, required=True,
                        help="Input dataset.jsonl from preprocess.py")
    parser.add_argument("--encoder",    type=str,  required=True,
                        help="SpeechEncoder .pt or Lightning .ckpt file")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Directory to write compressed latent .pt files")
    parser.add_argument("--manifest",   type=Path, required=True,
                        help="Output latents_dataset.jsonl path")
    parser.add_argument("--lat-channels",    type=int, default=24,
                        help="Uncompressed latent channels from SpeechEncoder")
    parser.add_argument("--lat-n-codebooks", type=int, default=6,
                        help="Temporal compression factor (compressed_dim = channels × codebooks)")
    parser.add_argument("--sample-rate",     type=int, default=44100)
    parser.add_argument("--min-lat-frames",  type=int, default=50,
                        help="Minimum compressed-latent frames; shorter utterances are skipped "
                             "(must be >= crop_len used in training)")
    parser.add_argument("--device", default=None,
                        help="Compute device (default: cuda if available, else cpu)")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="DataLoader workers for parallel spectrogram/audio loading")
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute latents even if the output .pt file already exists")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(name)s: %(message)s",
    )

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    _LOGGER.info("Using device: %s", device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ models
    _LOGGER.info("Loading encoder from %s", args.encoder)
    encoder = _load_encoder(args.encoder).to(device)
    encoder.eval()
    encoder.requires_grad_(False)

    compressed_dim = args.lat_channels * args.lat_n_codebooks
    compressor = TemporalLatentCompressor(
        input_dim=args.lat_channels,
        output_dim=compressed_dim,
    ).to(device)

    # ------------------------------------------------------------------ entries
    entries: list[dict] = []
    with open(args.dataset, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    _LOGGER.info("Loaded %d entries from %s", len(entries), args.dataset)

    # -------------------------------------------------------------- pre-scan
    # Validate cached latents and separate them from items that need computing.
    out_entries: list[dict] = []
    to_compute: list[dict] = []   # each: {"entry": ..., "lat_path": Path}
    n_skipped_short = 0

    _LOGGER.info("Scanning for cached latents...")
    for entry in entries:
        spect_path = Path(entry["spect_path"])
        lat_path = args.output_dir / (spect_path.stem + ".lat.pt")

        if lat_path.exists() and not args.overwrite:
            lat = torch.load(lat_path, weights_only=True)
            if lat.size(-1) < args.min_lat_frames:
                n_skipped_short += 1
                continue
            audio = torch.load(Path(entry["audio_path"]), weights_only=True)
            duration = float(audio.numel()) / args.sample_rate
            out_entry = dict(entry)
            out_entry["latent_path"] = str(lat_path)
            out_entry["duration"] = duration
            out_entries.append(out_entry)
        else:
            to_compute.append({"entry": entry, "lat_path": lat_path})

    n_cached = len(out_entries)
    _LOGGER.info(
        "Cached: %d  |  To compute: %d  |  Skipped short (cached): %d",
        n_cached, len(to_compute), n_skipped_short,
    )

    # -------------------------------------------------------------- processing
    if to_compute:
        dataset = _SpecDataset(to_compute)
        loader = DataLoader(
            dataset,
            batch_size=1,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            prefetch_factor=2 if args.num_workers > 0 else None,
            collate_fn=lambda batch: batch[0],  # items have variable T — skip default collation
        )

        with torch.no_grad():
            for spect, n_audio_samples, orig_idx in tqdm(
                loader,
                desc="Computing latents",
                unit="utt",
                dynamic_ncols=True,
            ):
                item = to_compute[orig_idx]
                lat_path: Path = item["lat_path"]
                entry: dict = item["entry"]

                if spect is None:
                    _LOGGER.warning("Skipping corrupt file: %s", entry.get("audio_path", "?"))
                    continue

                spect = spect.unsqueeze(0).to(device)         # (1, n_mels, T)
                latent = encoder(spect)                        # (1, lat_ch, T)
                compressed, _ = compressor.compress(latent)   # (1, comp_dim, T_lat)
                compressed = compressed.squeeze(0).cpu()      # (comp_dim, T_lat)

                if compressed.size(-1) < args.min_lat_frames:
                    n_skipped_short += 1
                    if args.debug:
                        _LOGGER.debug(
                            "Skipping %s: T_lat=%d < min_lat_frames=%d",
                            Path(entry["spect_path"]).name,
                            compressed.size(-1), args.min_lat_frames,
                        )
                    continue

                torch.save(compressed, lat_path)

                duration = float(n_audio_samples) / args.sample_rate
                out_entry = dict(entry)
                out_entry["latent_path"] = str(lat_path)
                out_entry["duration"] = duration
                out_entries.append(out_entry)

    # ---------------------------------------------------------------- manifest
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, "w", encoding="utf-8") as f:
        for entry in out_entries:
            print(json.dumps(entry), file=f)

    n_computed = len(out_entries) - n_cached
    _LOGGER.info(
        "Done. Wrote %d entries to %s  (cached=%d  computed=%d  skipped_short=%d)",
        len(out_entries), args.manifest, n_cached, n_computed, n_skipped_short,
    )


if __name__ == "__main__":
    main()
