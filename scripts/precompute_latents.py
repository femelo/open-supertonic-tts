"""Pre-compute compressed latents from a preprocessed speech dataset.

Reads the dataset.jsonl produced by preprocess.py, runs each spectrogram
through the frozen SpeechEncoder + TemporalLatentCompressor, saves the
compressed latent as a .pt file, and writes a new manifest
(latents_dataset.jsonl) with latent_path and duration fields added.

Short utterances (latent length < --min-lat-frames) are skipped with a
warning since they are too short to provide a full crop for the TTL encoder.

Usage
-----
python scripts/precompute_latents.py \\
    --dataset     /data/train/dataset.jsonl \\
    --encoder     assets/pt/speech-encoder.pt \\
    --output-dir  /data/train/latents/ \\
    --manifest    /data/train/latents_dataset.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechEncoder
from supertonic_tts.models.modules.text_to_latent_encoding.temporal_compressor import (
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
        from supertonic_tts.lightning import SpeechAutoencoderModel
        model = SpeechAutoencoderModel.load_from_checkpoint(path, map_location="cpu")
        return model.encoder
    raise ValueError(f"Cannot load SpeechEncoder from {path!r}: unexpected type {type(obj).__name__}")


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
                             "(must be >= crop_len used in training, default 50)")
    parser.add_argument("--device", default=None,
                        help="Compute device (default: cuda if available, else cpu)")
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

    # -------------------------------------------------------------- processing
    out_entries: list[dict] = []
    n_skipped_short = 0
    n_cached = 0

    with torch.no_grad():
        for i, entry in enumerate(entries):
            spect_path = Path(entry["spect_path"])
            audio_path = Path(entry["audio_path"])

            lat_path = args.output_dir / (spect_path.stem + ".lat.pt")

            if lat_path.exists() and not args.overwrite:
                # Latent already computed — still need to validate min_lat_frames.
                # Load latent just to check shape (cheap: it's a small tensor).
                lat = torch.load(lat_path, weights_only=True)
                if lat.size(-1) < args.min_lat_frames:
                    n_skipped_short += 1
                    continue
                audio_tensor = torch.load(audio_path, weights_only=True)
                duration = float(audio_tensor.size(-1)) / args.sample_rate
                out_entry = dict(entry)
                out_entry["latent_path"] = str(lat_path)
                out_entry["duration"] = duration
                out_entries.append(out_entry)
                n_cached += 1
                continue

            # Load spectrogram (n_mels, T_spect) → (1, n_mels, T_spect)
            spect = torch.load(spect_path, weights_only=True).unsqueeze(0).to(device)

            latent = encoder(spect)                          # (1, lat_ch, T_spect)
            compressed, _ = compressor.compress(latent)     # (1, compressed_dim, T_lat)
            compressed = compressed.squeeze(0).cpu()        # (compressed_dim, T_lat)

            if compressed.size(-1) < args.min_lat_frames:
                n_skipped_short += 1
                if args.debug:
                    _LOGGER.debug(
                        "Skipping %s: T_lat=%d < min_lat_frames=%d",
                        spect_path.name, compressed.size(-1), args.min_lat_frames,
                    )
                continue

            torch.save(compressed, lat_path)

            audio_tensor = torch.load(audio_path, weights_only=True)
            duration = float(audio_tensor.size(-1)) / args.sample_rate

            out_entry = dict(entry)
            out_entry["latent_path"] = str(lat_path)
            out_entry["duration"] = duration
            out_entries.append(out_entry)

            if (i + 1) % 500 == 0 or (i + 1) == len(entries):
                _LOGGER.info(
                    "  %d / %d  written=%d  cached=%d  skipped_short=%d",
                    i + 1, len(entries), len(out_entries) - n_cached, n_cached, n_skipped_short,
                )

    # ---------------------------------------------------------------- manifest
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, "w", encoding="utf-8") as f:
        for entry in out_entries:
            print(json.dumps(entry), file=f)

    _LOGGER.info(
        "Done. Wrote %d entries to %s  (skipped %d short utterances)",
        len(out_entries), args.manifest, n_skipped_short,
    )


if __name__ == "__main__":
    main()
