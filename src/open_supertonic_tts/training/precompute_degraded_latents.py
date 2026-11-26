#!/usr/bin/env python3
"""Pre-compute latents of channel-degraded copies of each utterance.

For every entry of a latent manifest (output of precompute_latents.py), the
cached normalized audio is passed through a random chain of degradations
(open_supertonic_tts.audio.degrade: EQ, room, band limit, noise, codec,
clipping), turned into a spectrogram exactly as in preprocessing, and
encoded with the frozen speech encoder.  Degradations preserve length, so
each degraded latent has the same number of frames as the clean one.

Style-encoder training reads a reference from a degraded latent (with some
probability) while the flow-matching target stays clean.

The chain is seeded from the audio path and --seed, so reruns reproduce the
same files; existing files are skipped (resume).  Output manifest = input
entries plus ``degraded_latent_paths`` and ``degraded_desc`` (lists, one per
copy).

Usage
-----
python -m open_supertonic_tts.training.precompute_degraded_latents \\
    --manifest   tts_datasets/style_train/latents.jsonl \\
    --encoder    pt/speech-encoder.pt \\
    --output-dir tts_datasets/style_train/degraded \\
    --out-manifest tts_datasets/style_train/style_train.jsonl --copies 1 --num-workers 20
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import zlib
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

_LOG = logging.getLogger("precompute_degraded_latents")


class _DegradeDataset(Dataset):
    def __init__(self, jobs: list[dict], seed: int) -> None:
        self.jobs = jobs
        self.seed = seed
        self.pre = None

    def __len__(self) -> int:
        return len(self.jobs)

    def __getitem__(self, i: int):
        from open_supertonic_tts.audio.degrade import degrade
        from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import (
            SpeechPreprocessor,
        )
        if self.pre is None:
            torch.set_num_threads(1)
            # Same parameters as preprocessing (open_supertonic_tts.audio.cache_norm_audio)
            self.pre = SpeechPreprocessor(n_fft=2048, win_length=2048, hop_length=512, sample_rate=44100)
        job = self.jobs[i]
        try:
            audio = torch.load(job["audio_path"], weights_only=True).float().reshape(1, -1)
            rng = random.Random(zlib.crc32(f"{self.seed}:{job['k']}:{job['audio_path']}".encode()))
            audio, desc = degrade(audio, rng)
            mel = self.pre(audio).squeeze(0)
            return i, mel, desc, None
        except Exception as exc:  # corrupt cache file, ffmpeg crash, …
            return i, None, None, f"{type(exc).__name__}: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--out-manifest", type=Path, required=True)
    ap.add_argument("--copies", type=int, default=1, help="Degraded copies per utterance")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from open_supertonic_tts.models.modules.text_to_latent_encoding.temporal_compressor import (
        TemporalLatentCompressor,
    )
    from open_supertonic_tts.training.train_style_encoders import _load_speech_encoder

    entries = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "degraded_log.jsonl"   # path → desc, survives restarts
    done: dict[str, str] = {}
    if log_path.exists():
        for l in open(log_path, encoding="utf-8"):
            r = json.loads(l)
            done[r["path"]] = r["desc"]

    jobs = []
    for idx, e in enumerate(entries):
        for k in range(args.copies):
            out = args.output_dir / f"{Path(e['latent_path']).name.removesuffix('.lat.pt')}.deg{k}.lat.pt"
            if str(out) not in done or not out.exists():
                jobs.append({"idx": idx, "k": k, "audio_path": e["audio_path"], "out": str(out),
                             "latent_path": e["latent_path"]})
    _LOG.info("%d entries × %d copies: %d done, %d to compute",
              len(entries), args.copies, len(entries) * args.copies - len(jobs), len(jobs))

    if jobs:
        enc = _load_speech_encoder(args.encoder).to(args.device).eval().requires_grad_(False)
        comp = TemporalLatentCompressor(input_dim=24, output_dim=144)
        loader = DataLoader(_DegradeDataset(jobs, args.seed), batch_size=1, num_workers=args.num_workers,
                            collate_fn=lambda b: b[0], prefetch_factor=4 if args.num_workers else None)
        n_fail = n_len = 0
        with open(log_path, "a", encoding="utf-8") as log, torch.no_grad():
            for i, mel, desc, err in tqdm(loader, total=len(jobs), unit="utt", dynamic_ncols=True):
                job = jobs[i]
                if err is not None:
                    n_fail += 1
                    _LOG.warning("skip %s: %s", job["audio_path"], err)
                    continue
                lat, _ = comp.compress(enc(mel[None].to(args.device)))
                lat = lat[0].cpu()
                clean_T = torch.load(job["latent_path"], weights_only=True).size(-1)
                if lat.size(-1) != clean_T:   # should not happen: effects preserve length
                    n_len += 1
                    lat = lat[:, :clean_T] if lat.size(-1) > clean_T else torch.nn.functional.pad(
                        lat, (0, clean_T - lat.size(-1)))
                torch.save(lat, job["out"])
                log.write(json.dumps({"path": job["out"], "desc": desc}, ensure_ascii=False) + "\n")
                done[job["out"]] = desc
        _LOG.info("computed %d (failed %d, length fixed %d)", len(jobs) - n_fail, n_fail, n_len)

    n_out = 0
    with open(args.out_manifest, "w", encoding="utf-8") as f:
        for e in entries:
            stem = Path(e["latent_path"]).name.removesuffix(".lat.pt")
            paths = [str(args.output_dir / f"{stem}.deg{k}.lat.pt") for k in range(args.copies)]
            paths = [p for p in paths if p in done]
            out = dict(e)
            if paths:
                out["degraded_latent_paths"] = paths
                out["degraded_desc"] = [done[p] for p in paths]
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            n_out += bool(paths)
    _LOG.info("wrote %s: %d/%d entries with degraded latents", args.out_manifest, n_out, len(entries))


if __name__ == "__main__":
    main()
