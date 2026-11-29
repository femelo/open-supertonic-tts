"""Reference-segment handling for the style encoders.

Training (paper §4.2): the TTL style encoder sees a random crop of the
compressed latent whose duration is drawn uniformly from 0.2 s to 9 s and
never exceeds half of the utterance.  The crop's frames are excluded from the
flow-matching loss.  Lengths differ per item, so crops are returned padded
together with a mask that the style encoder uses to ignore the padding.

Inference: the whole reference is encoded in one pass when it fits in the
maximum training length; longer references are split into near-equal chunks
of at most that length and the chunk embeddings are averaged.
"""
from __future__ import annotations

import math
from typing import Callable

import torch


def seconds_to_latent_frames(
    seconds: float,
    sample_rate: int = 44100,
    hop_length: int = 512,
    compression_factor: int = 6,
) -> int:
    """Convert a duration to compressed-latent frames (≈14.36 frames/s by default)."""
    return max(1, round(seconds * sample_rate / (hop_length * compression_factor)))


def sample_reference_crops(
    latent: torch.Tensor,
    lat_msk: torch.Tensor,
    min_frames: int,
    max_frames: int,
    max_ratio: float = 0.5,
    reverse_prob: float = 0.0,
    source: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample one contiguous reference segment per item.

    The length is uniform in ``[min_frames, min(max_frames, ⌊max_ratio·L⌋)]``
    where ``L`` is the item's valid length.  Items too short to honour both
    bounds get ``min(min_frames, L)`` frames.

    Parameters
    ----------
    latent:  ``(B, C, T)`` compressed latent, channels-first.
    lat_msk: ``(B, 1, T)`` valid-frame mask.
    reverse_prob: probability of time-reversing each item's crop.
    source:  optional ``(B, C, T)`` tensor frame-aligned with ``latent``
             (e.g. a channel-degraded copy) that the crop content is cut
             from; positions are still chosen from ``lat_msk``.

    Returns
    -------
    crop:     ``(B, C, T_ref)`` segments, right-padded with zeros.
    crop_msk: ``(B, 1, T_ref)`` valid-frame mask of ``crop``.
    seg_msk:  ``(B, 1, T)`` 1 where the segment was taken from ``latent``.
    """
    B, C, T = latent.shape
    lengths = lat_msk.reshape(B, -1).sum(-1).round().long().clamp(1, T).tolist()

    starts: list[int] = []
    sizes: list[int] = []
    for length in lengths:
        lo = min(min_frames, length)
        hi = max(lo, min(max_frames, int(length * max_ratio)))
        size = int(torch.randint(lo, hi + 1, ()).item())
        starts.append(int(torch.randint(0, length - size + 1, ()).item()))
        sizes.append(size)

    crop = latent.new_zeros(B, C, max(sizes))
    crop_msk = lat_msk.new_zeros(B, 1, max(sizes))
    seg_msk = lat_msk.new_zeros(B, 1, T)
    src = latent if source is None else source
    for i, (start, size) in enumerate(zip(starts, sizes)):
        segment = src[i, :, start : start + size]
        if reverse_prob > 0.0 and torch.rand(()).item() < reverse_prob:
            segment = segment.flip(-1)
        crop[i, :, :size] = segment
        crop_msk[i, :, :size] = 1
        seg_msk[i, :, start : start + size] = 1
    return crop, crop_msk, seg_msk


def encode_reference(
    style_encoder: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
    compressed: torch.Tensor,
    lat_msk: torch.Tensor | None,
    max_frames: int,
    single_crop: bool = False,
) -> torch.Tensor:
    """Style embedding of a whole reference (inference).

    ``style_encoder(x, msk)`` maps ``(B, C, T)`` and an optional
    ``(B, 1, T)`` mask to ``(B, n_style, stl_dim)``.  References up to
    ``max_frames`` long are encoded in one pass.  Longer ones are split into
    near-equal chunks of at most ``max_frames``; each item averages the chunks
    that contain any of its valid frames.  ``single_crop`` keeps only the
    first ``max_frames`` frames.
    """
    T = compressed.size(-1)
    if single_crop or T <= max_frames:
        end = min(T, max_frames)
        msk = lat_msk[:, :, :end] if lat_msk is not None else None
        return style_encoder(compressed[:, :, :end], msk)

    n_chunks = math.ceil(T / max_frames)
    bounds = torch.linspace(0, T, n_chunks + 1).round().long().tolist()
    total: torch.Tensor | None = None
    weight: torch.Tensor | None = None
    for a, b in zip(bounds[:-1], bounds[1:]):
        msk = lat_msk[:, :, a:b] if lat_msk is not None else None
        out = style_encoder(compressed[:, :, a:b], msk)
        w = (
            (msk.sum(dim=(1, 2)) > 0).to(out.dtype).view(-1, 1, 1)
            if msk is not None
            else out.new_ones(out.size(0), 1, 1)
        )
        total = out * w if total is None else total + out * w
        weight = w if weight is None else weight + w
    assert total is not None and weight is not None
    return total / weight.clamp(min=1.0)
