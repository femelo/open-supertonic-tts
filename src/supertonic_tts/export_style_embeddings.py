"""Export per-utterance style embeddings from a trained checkpoint.

Loads only the embedding table(s) from the checkpoint (no WavLM, no TTS model).
Uses the training manifest to establish item_id ordering.

TTL embeddings are always exported when present (``style_ttl_emb.weight``).
DP  embeddings are exported when present  (``style_dp_emb.weight``), i.e. when
the checkpoint was trained with ``--style-mode dp`` or ``--style-mode both``.

Each table is saved as a single combined tensor file so loading at inference time
is a single ``torch.load`` + index lookup rather than one file per utterance:

    ttl_all = torch.load(entry["style_ttl_path"])          # (N, S_ttl, D_ttl)
    stl_ttl = ttl_all[entry["style_ttl_index"]].unsqueeze(0)  # (1, S_ttl, D_ttl)

    dp_all  = torch.load(entry["style_dp_path"])           # (N, S_dp,  D_dp)
    stl_dp  = dp_all[entry["style_dp_index"]].unsqueeze(0)   # (1, S_dp,  D_dp)

Usage
-----
python -m supertonic_tts.export_style_embeddings \\
    --checkpoint runs/golden_style/checkpoints/best-epoch=0029-val_loss_total=0.0034-v2.ckpt \\
    --manifest   runs/golden_style/golden_real_data/golden_dataset_real_data.jsonl \\
    --output-dir runs/golden_style/golden_real_data/all

Options:
  --half   Save as float16 (halves disk usage, ~1.25 GB for 51k TTL items).
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
from pathlib import Path

import torch
from rich.logging import RichHandler
from tqdm import tqdm

_LOGGER = logging.getLogger("supertonic_tts.export_style_embeddings")


def _iter_manifest(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def export(
    checkpoint: Path,
    manifest: Path,
    output_dir: Path,
    half: bool = False,
    debug_item_ids: list[int] | None = None,
) -> None:
    torch.serialization.add_safe_globals([pathlib.PosixPath])

    _LOGGER.info("Loading checkpoint: %s", checkpoint)
    ckpt = torch.load(str(checkpoint), map_location="cpu", weights_only=False)

    state_dict = ckpt["state_dict"]
    hparams    = ckpt.get("hyper_parameters", {})

    # ── TTL embedding table (required) ───────────────────────────────────────
    ttl_weight = state_dict.get("style_ttl_emb.weight")
    if ttl_weight is None:
        raise KeyError("style_ttl_emb.weight not found in checkpoint state_dict")

    n_style_ttl = int(hparams.get("n_style_ttl",  50))
    stl_dim_ttl = int(hparams.get("stl_dim_ttl", 256))
    n_items, flat_ttl = ttl_weight.shape

    _LOGGER.info(
        "TTL embedding table: %d items × %d flat  (n_style_ttl=%d, stl_dim_ttl=%d)",
        n_items, flat_ttl, n_style_ttl, stl_dim_ttl,
    )
    if flat_ttl != n_style_ttl * stl_dim_ttl:
        raise ValueError(
            f"flat_ttl mismatch: weight has {flat_ttl} cols but "
            f"n_style_ttl({n_style_ttl}) × stl_dim_ttl({stl_dim_ttl}) = "
            f"{n_style_ttl * stl_dim_ttl}"
        )

    ttl_table = ttl_weight.view(n_items, n_style_ttl, stl_dim_ttl)

    # ── DP embedding table (optional) ────────────────────────────────────────
    dp_weight = state_dict.get("style_dp_emb.weight")
    if dp_weight is not None:
        n_style_dp = int(hparams.get("n_style_dp",  8))
        stl_dim_dp = int(hparams.get("stl_dim_dp", 16))
        n_items_dp, flat_dp = dp_weight.shape
        _LOGGER.info(
            "DP  embedding table: %d items × %d flat  (n_style_dp=%d, stl_dim_dp=%d)",
            n_items_dp, flat_dp, n_style_dp, stl_dim_dp,
        )
        if flat_dp != n_style_dp * stl_dim_dp:
            raise ValueError(
                f"flat_dp mismatch: weight has {flat_dp} cols but "
                f"n_style_dp({n_style_dp}) × stl_dim_dp({stl_dim_dp}) = "
                f"{n_style_dp * stl_dim_dp}"
            )
        if n_items_dp != n_items:
            raise ValueError(
                f"TTL and DP tables have different row counts "
                f"({n_items} vs {n_items_dp}) — corrupt checkpoint?"
            )
        dp_table = dp_weight.view(n_items, n_style_dp, stl_dim_dp)
    else:
        dp_table = None
        _LOGGER.info(
            "No style_dp_emb.weight in checkpoint — DP embeddings will not be exported "
            "(train with --style-mode dp or --style-mode both to include them)"
        )

    if half:
        ttl_table = ttl_table.half()
        if dp_table is not None:
            dp_table = dp_table.half()
        _LOGGER.info("Casting to float16")

    # ── Manifest → item_id mapping ────────────────────────────────────────────
    # Reproduces the StyleOptimDataset filter exactly:
    # keep entries that have text + latent_path + audio_path.
    # Items without speaker_id are assigned synthetic negative IDs during training
    # and must NOT be excluded here — filtering by speaker_id is not None would
    # shift all subsequent item indices and misalign the embedding lookup.
    #
    # When --debug-item-ids was used at training time, the checkpoint embedding
    # table has only len(debug_item_ids) rows.  Local embedding index 0 corresponds
    # to full-dataset position debug_item_ids[0], local 1 to debug_item_ids[1], …
    # We reproduce that remapping here so the JSONL index fields stay correct.
    _LOGGER.info("Reading manifest: %s", manifest)

    # Build full-position → local-embedding-index map for debug subsets
    debug_local: dict[int, int] | None = (
        {full_pos: local for local, full_pos in enumerate(debug_item_ids)}
        if debug_item_ids else None
    )
    if debug_local is not None:
        _LOGGER.info(
            "Debug subset: %d items — full-dataset positions %s",
            len(debug_item_ids), debug_item_ids,
        )

    lat_to_item: dict[str, int] = {}
    full_pos = 0
    for e in _iter_manifest(manifest):
        if e.get("text") and e.get("latent_path") and e.get("audio_path"):
            if debug_local is None:
                lat_to_item[e["latent_path"]] = full_pos
            elif full_pos in debug_local:
                lat_to_item[e["latent_path"]] = debug_local[full_pos]
            full_pos += 1

    _LOGGER.info(
        "Mapped %d items from manifest (embedding table has %d rows)",
        len(lat_to_item), n_items,
    )
    if len(lat_to_item) != n_items:
        _LOGGER.warning(
            "Item count mismatch (%d vs %d) — make sure --manifest and "
            "--debug-item-ids match the values used during training",
            len(lat_to_item), n_items,
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Save combined tensor(s) ───────────────────────────────────────────────
    ttl_combined_path = output_dir / "style_ttl_all.pt"
    _LOGGER.info(
        "Saving TTL tensor %s → %s  (%.1f MB)",
        tuple(ttl_table.shape), ttl_combined_path, ttl_table.nbytes / 1e6,
    )
    torch.save(ttl_table, ttl_combined_path)

    dp_combined_path: Path | None = None
    if dp_table is not None:
        dp_combined_path = output_dir / "style_dp_all.pt"
        _LOGGER.info(
            "Saving DP  tensor %s → %s  (%.1f MB)",
            tuple(dp_table.shape), dp_combined_path, dp_table.nbytes / 1e6,
        )
        torch.save(dp_table, dp_combined_path)

    _LOGGER.info("Tensor(s) saved.")

    # ── Write output JSONL ────────────────────────────────────────────────────
    out_jsonl = output_dir / "golden_dataset_real_data.jsonl"
    n_total = sum(1 for _ in _iter_manifest(manifest))
    written = skipped = 0
    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for e in tqdm(_iter_manifest(manifest), total=n_total, desc="Writing JSONL", unit="utt"):
            lat_path = e.get("latent_path", "")
            iid = lat_to_item.get(lat_path)
            if iid is None:
                skipped += 1
                continue
            entry = {
                "audio_path":      e.get("audio_path", ""),
                "spect_path":      e.get("spect_path", ""),
                "latent_path":     lat_path,
                "style_ttl_path":  str(ttl_combined_path),
                "style_ttl_index": iid,
                "lang":            e.get("lang", "unk"),
                "text":            e.get("text", ""),
                "speaker_id":      e.get("speaker_id"),
                "speaker":         e.get("speaker", ""),
            }
            if dp_combined_path is not None:
                entry["style_dp_path"]  = str(dp_combined_path)
                entry["style_dp_index"] = iid
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
            written += 1

    if skipped:
        _LOGGER.warning("%d entries skipped (missing text/latent_path/audio_path)", skipped)
    _LOGGER.info("Done — %d entries written to %s", written, out_jsonl)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(name)s: %(message)s",
        handlers=[RichHandler(rich_tracebacks=True, show_time=False)],
    )

    parser = argparse.ArgumentParser(
        description="Export per-utterance style embeddings (TTL and/or DP) from a trained checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Path to the .ckpt file")
    parser.add_argument("--manifest",   type=Path, required=True,
                        help="Training manifest (latent_dataset JSONL used during training)")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Directory for the combined tensor(s) and output JSONL")
    parser.add_argument("--half",       action="store_true", default=False,
                        help="Save as float16 to halve disk usage")
    parser.add_argument("--debug-item-ids", nargs="+", type=int, default=None, metavar="IDX",
                        help="Full-dataset item positions that were passed to "
                             "--debug-item-ids at training time. Required when exporting "
                             "a debug checkpoint so local embedding indices are remapped "
                             "to the correct manifest entries.")
    args = parser.parse_args()

    export(
        checkpoint=args.checkpoint,
        manifest=args.manifest,
        output_dir=args.output_dir,
        half=args.half,
        debug_item_ids=args.debug_item_ids,
    )


if __name__ == "__main__":
    main()
