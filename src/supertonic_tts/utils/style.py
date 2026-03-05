from __future__ import annotations
import torch
import json
from pathlib import Path
from dataclasses import dataclass


@dataclass
class Style:
    ttl_enc: torch.Tensor
    dur_prd: torch.Tensor

    @staticmethod
    def load(style_path: str | Path) -> Style:
        if isinstance(style_path, str):
            style_path = Path(style_path)

        if not style_path.exists():
            raise ValueError(f"Invalid style path: {style_path}.")

        with style_path.open("r") as f:
            style_dict = json.load(f)

        if "style_ttl_enc" not in style_dict:
            raise ValueError("Invalid style: key 'style_ttl_enc' not found.")

        if "style_dur_prd" not in style_dict:
            raise ValueError("Invalid style: key 'style_dur_prd' not found.")

        ttl_enc_size = style_dict["style_ttl_enc"]["size"]
        dur_prd_size = style_dict["style_dur_prd"]["size"]

        ttl_enc_data = torch.tensor(
            style_dict["style_ttl_enc"]["data"],
            dtype=torch.float32,
        ).flatten()
        dur_prd_data = torch.tensor(
            style_dict["style_dur_prd"]["data"],
            dtype=torch.float32,
        ).flatten()
        return Style(
            ttl_enc=ttl_enc_data.reshape(*ttl_enc_size),
            dur_prd=dur_prd_data.reshape(*dur_prd_size),
        )

    @staticmethod
    def load_batch(style_paths: list[str | Path]) -> Style:
        styles = [Style.load(path) for path in style_paths]
        ttl_enc_batch = torch.cat([s.ttl_enc for s in styles], dim=0)
        dur_prd_batch = torch.cat([s.dur_prd for s in styles], dim=0)
        return Style(ttl_enc=ttl_enc_batch, dur_prd=dur_prd_batch)
