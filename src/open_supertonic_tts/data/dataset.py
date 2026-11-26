from __future__ import annotations
import json
import math
import logging
import random
import lightning
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence


import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, RandomSampler, random_split

from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import (
    SpeechEncoder,
)
from open_supertonic_tts.models.modules.text_vectorizer import TextVectorizer
from open_supertonic_tts.models.modules.helpers import length_to_mask
from open_supertonic_tts.data.speakers import speaker_key

_LATENT_FPS = 44100 / (512 * 6)   # compressed-latent frames per second


_LOGGER = logging.getLogger("open_supertonic_tts.dataset")
_VECTORIZER: TextVectorizer | None = None


def _get_vectorizer() -> TextVectorizer:
    global _VECTORIZER
    if _VECTORIZER is None:
        _VECTORIZER = TextVectorizer()
    return _VECTORIZER


@dataclass
class Utterance:
    audio_path: Path
    spect_path: Path
    token_sequence: list[int] | None = None
    text: str | None = None
    speaker_id: int | None = None
    lang: str = "unk"


@dataclass
class TensorfiedUtterance:
    spectrogram: Tensor
    audio_norm: Tensor
    token_sequence: Tensor | None = None
    text: str | None = None
    speaker_id: Tensor | None = None
    lang: str = "unk"
    target_latent: Tensor | None = None  # (144, T_lat) — golden distillation target
    style_ttl: Tensor | None = None      # sampled TTL style embedding
    style_dp: Tensor | None = None       # sampled duration-predictor style embedding

    @property
    def spect_length(self) -> int:
        return self.spectrogram.size(1)


@dataclass
class Batch:
    spect_sequence: Tensor
    spect_seq_length: Tensor
    audio_sequence: Tensor
    audio_seq_length: Tensor
    token_sequence: Tensor | None = None
    token_seq_length: Tensor | None = None
    token_seq_mask: Tensor | None = None
    latent_sequence: Tensor | None = None
    latent_seq_length: Tensor | None = None
    langs: list[str] | None = None
    target_latent: Tensor | None = None  # (B, 144, T_lat) — golden distillation targets
    style_ttl: Tensor | None = None      # (B, ...) sampled TTL style embeddings
    style_dp: Tensor | None = None       # (B, ...) sampled duration-predictor style embeddings


class ResumableSampler(torch.utils.data.Sampler):
    """Random sampler that can save and restore its position within an epoch.

    Saves the full shuffled index permutation and the current position so that
    resuming from a checkpoint replays exactly the same order from the same
    batch, rather than restarting the epoch from the beginning.
    """

    def __init__(self, dataset: Dataset, generator: torch.Generator | None = None) -> None:
        self._len = len(dataset)  # type: ignore[arg-type]
        self._generator = generator or torch.Generator()
        self._perm: Tensor | None = None   # shuffled indices for current epoch
        self._pos: int = 0                 # next index into _perm to yield

    def _new_perm(self) -> Tensor:
        return torch.randperm(self._len, generator=self._generator)

    def __len__(self) -> int:
        return self._len

    def __iter__(self) -> Iterator[int]:
        if self._perm is None:
            self._perm = self._new_perm()
        while self._pos < self._len:
            yield int(self._perm[self._pos])
            self._pos += 1
        # Epoch done — reset for the next one
        self._perm = None
        self._pos = 0

    def state_dict(self) -> dict:
        return {
            "generator_state": self._generator.get_state(),
            "perm": self._perm,
            "pos": self._pos,
        }

    def load_state_dict(self, state: dict) -> None:
        self._generator.set_state(state["generator_state"])
        self._perm = state["perm"]
        self._pos = state["pos"]


class UtteranceDataset(Dataset):
    def __init__(
        self: UtteranceDataset,
        dataset_paths: list[str | Path],
        max_seq_length: int | None = None,
    ):
        self.utterances: list[Utterance] = []

        for dataset_path in dataset_paths:
            dataset_path = Path(dataset_path)
            _LOGGER.debug("Loading dataset: %s", dataset_path)
            self.utterances.extend(
                UtteranceDataset.load_dataset(
                    dataset_path, max_seq_length=max_seq_length
                )
            )

    def __len__(self: UtteranceDataset) -> int:
        return len(self.utterances)

    def __getitem__(self: UtteranceDataset, idx: int) -> TensorfiedUtterance:
        utt: Utterance = self.utterances[idx]
        return TensorfiedUtterance(
            spectrogram=torch.load(utt.spect_path, weights_only=True),
            audio_norm=torch.load(utt.audio_path, weights_only=True),
            token_sequence=Tensor(utt.token_sequence).to(torch.int64)
            if utt.token_sequence is not None
            else None,
            text=utt.text,
            speaker_id=Tensor([utt.speaker_id]).to(torch.int64)
            if utt.speaker_id is not None
            else None,
            lang=utt.lang,
        )

    def __iter__(self: UtteranceDataset) -> Iterator[TensorfiedUtterance]:
        for i in range(len(self)):
            yield self[i]

    @staticmethod
    def load_dataset(
        dataset_path: Path,
        max_seq_length: int | None = None,
    ) -> Iterator[Utterance]:
        num_skipped = 0

        with open(dataset_path, "r", encoding="utf-8") as dataset_file:
            for line_idx, line in enumerate(dataset_file):
                line = line.strip()
                if not line:
                    continue

                try:
                    utt = UtteranceDataset.load_utterance(line)
                    if (max_seq_length is None) or (
                        utt.token_sequence is None
                        or len(utt.token_sequence) <= max_seq_length
                    ):
                        yield utt
                    else:
                        num_skipped += 1
                except Exception:
                    _LOGGER.exception(
                        "Error on line %s of %s: %s",
                        line_idx + 1,
                        dataset_path,
                        line,
                    )

        if num_skipped > 0:
            _LOGGER.warning("Skipped %s utterance(s)", num_skipped)

    @staticmethod
    def load_utterance(line: str) -> Utterance:
        utt_dict: dict[str, Any] = json.loads(line)
        text: str | None = utt_dict.get("text")
        lang: str = utt_dict.get("lang", "en")
        token_sequence: list[int] | None = (
            _get_vectorizer().tokenize_str(text, lang=lang, return_tensor=False)  # type: ignore
            if text is not None
            else None
        )
        return Utterance(
            audio_path=Path(utt_dict["audio_path"]),
            spect_path=Path(utt_dict["spect_path"]),
            token_sequence=token_sequence,
            text=text,
            speaker_id=utt_dict.get("speaker_id"),
            lang=lang,
        )


class UtteranceCollate:
    def __init__(
        self: UtteranceCollate,
        segment_size: int,
        encoder_path: str | None = None,
        max_spect_length: int | None = None,
    ) -> None:
        self.segment_size: int = segment_size
        self.max_spect_length: int | None = max_spect_length
        self.encoder: SpeechEncoder | None = (
            SpeechEncoder.load(encoder_path) if encoder_path else None
        )

    def __call__(
        self: UtteranceCollate, utterances: Sequence[TensorfiedUtterance]
    ) -> Batch:
        n_utterances = len(utterances)
        if n_utterances <= 0:
            raise ValueError("The sequence 'utterances' must not be empty.")

        # Random crop spectrogram + audio to max_spect_length frames
        if self.max_spect_length is not None:
            cropped: list[TensorfiedUtterance] = []
            for utt in utterances:
                spect_len = utt.spectrogram.size(1)
                if spect_len > self.max_spect_length:
                    start = torch.randint(0, spect_len - self.max_spect_length + 1, (1,)).item()
                    hop = utt.audio_norm.size(1) // spect_len
                    audio_start = start * hop
                    audio_end = audio_start + self.max_spect_length * hop
                    cropped.append(TensorfiedUtterance(
                        spectrogram=utt.spectrogram[:, start : start + self.max_spect_length],
                        audio_norm=utt.audio_norm[:, audio_start:audio_end],
                        token_sequence=utt.token_sequence,
                        text=utt.text,
                        speaker_id=utt.speaker_id,
                    ))
                else:
                    cropped.append(utt)
            utterances = cropped

        max_spect_length = 0
        max_audio_length = 0
        num_mels = 0
        has_text = all(utt.token_sequence is not None for utt in utterances)
        max_token_length = 0

        # Determine lengths
        for utt in utterances:
            if utt.spectrogram is None:
                raise ValueError(f"Utterance spectrogram must not be None: {utt}")
            if utt.audio_norm is None:
                raise ValueError(f"Utterance audio must not be None: {utt}")

            spect_length = utt.spectrogram.size(1)
            audio_length = utt.audio_norm.size(1)

            if has_text and utt.token_sequence is not None:
                max_token_length = max(max_token_length, utt.token_sequence.size(0))
            max_spect_length = max(max_spect_length, spect_length)
            max_audio_length = max(max_audio_length, audio_length)
            num_mels = utt.spectrogram.size(0)

        # Audio cannot be smaller than segment size (8192)
        max_audio_length = max(max_audio_length, self.segment_size)

        # Create padded tensors
        spect_seq_padded = torch.zeros(n_utterances, num_mels, max_spect_length)
        audio_padded = torch.zeros(n_utterances, 1, max_audio_length)
        spect_seq_length = torch.zeros(n_utterances, dtype=torch.int32)
        audio_length = torch.zeros(n_utterances, dtype=torch.int32)

        token_seq_padded: Tensor | None = None
        token_seq_length: Tensor | None = None
        token_seq_mask: Tensor | None = None
        if has_text:
            token_seq_padded = torch.zeros(
                n_utterances, max_token_length, dtype=torch.int64
            )
            token_seq_length = torch.zeros(n_utterances, dtype=torch.int32)

        # Sort by decreasing spectrogram length
        sorted_utterances = sorted(
            utterances, key=lambda u: u.spectrogram.size(1), reverse=True
        )
        langs = [utt.lang for utt in sorted_utterances]

        for utt_idx, utt in enumerate(sorted_utterances):
            spect_len = utt.spectrogram.size(1)
            audio_len = utt.audio_norm.size(1)

            if has_text and token_seq_padded is not None and token_seq_length is not None and utt.token_sequence is not None:
                token_seq_len = utt.token_sequence.size(0)
                token_seq_padded[utt_idx, :token_seq_len] = utt.token_sequence
                token_seq_length[utt_idx] = token_seq_len

            spect_seq_padded[utt_idx, :, :spect_len] = utt.spectrogram
            spect_seq_length[utt_idx] = spect_len

            audio_padded[utt_idx, :, :audio_len] = utt.audio_norm
            audio_length[utt_idx] = audio_len

        # Generate token sequence mask (B, T) — only when text is present
        if has_text and token_seq_length is not None:
            token_seq_mask = length_to_mask(token_seq_length, max_len=max_token_length)

        latent_sequence: Tensor | None = None
        latent_seq_length: Tensor | None = None
        if self.encoder is not None:
            latent_sequence = self.encoder.encode(spect_seq_padded)
            latent_seq_length = spect_seq_length

        # Stack golden distillation targets if present — pad along the time axis
        target_latent: Tensor | None = None
        if any(utt.target_latent is not None for utt in sorted_utterances):
            max_lat_len = max(
                utt.target_latent.size(-1) for utt in sorted_utterances
                if utt.target_latent is not None
            )
            lat_channels = next(
                utt.target_latent.size(0) for utt in sorted_utterances
                if utt.target_latent is not None
            )
            target_latent = torch.zeros(n_utterances, lat_channels, max_lat_len)
            for i, utt in enumerate(sorted_utterances):
                if utt.target_latent is not None:
                    T = utt.target_latent.size(-1)
                    target_latent[i, :, :T] = utt.target_latent

        # Stack style embeddings if present (fixed size — no padding needed)
        style_ttl: Tensor | None = None
        style_dp: Tensor | None = None
        if any(utt.style_ttl is not None for utt in sorted_utterances):
            style_ttl = torch.stack([
                utt.style_ttl for utt in sorted_utterances if utt.style_ttl is not None
            ])
        if any(utt.style_dp is not None for utt in sorted_utterances):
            style_dp = torch.stack([
                utt.style_dp for utt in sorted_utterances if utt.style_dp is not None
            ])

        return Batch(
            spect_sequence=spect_seq_padded,
            spect_seq_length=spect_seq_length,
            audio_sequence=audio_padded,
            audio_seq_length=audio_length,
            token_sequence=token_seq_padded,
            token_seq_length=token_seq_length,
            token_seq_mask=token_seq_mask,
            latent_sequence=latent_sequence,
            latent_seq_length=latent_seq_length,
            langs=langs,
            target_latent=target_latent,
            style_ttl=style_ttl,
            style_dp=style_dp,
        )


class GoldenUtteranceDataset(Dataset):
    """Dataset that loads pre-generated golden (audio, spectrogram, latent) triples.

    Each entry in the manifest JSONL must have fields:
        ``audio_path``, ``spect_path``, ``latent_path``, ``lang`` (optional ``text``).
    """

    def __init__(self: GoldenUtteranceDataset, manifest_path: str | Path) -> None:
        self.entries: list[dict] = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.entries.append(json.loads(line))
        _LOGGER.info("GoldenUtteranceDataset: loaded %d entries from %s", len(self.entries), manifest_path)

    def __len__(self: GoldenUtteranceDataset) -> int:
        return len(self.entries)

    def __getitem__(self: GoldenUtteranceDataset, idx: int) -> TensorfiedUtterance:
        e = self.entries[idx]
        return TensorfiedUtterance(
            spectrogram=torch.load(e["spect_path"], weights_only=True),
            audio_norm=torch.load(e["audio_path"], weights_only=True),
            lang=e.get("lang", "unk"),
            text=e.get("text"),
            target_latent=torch.load(e["latent_path"], weights_only=True),
            style_ttl=torch.load(e["style_ttl_path"], weights_only=True) if "style_ttl_path" in e else None,
            style_dp=torch.load(e["style_dp_path"], weights_only=True) if "style_dp_path" in e else None,
        )


@dataclass
class LatentBatch:
    latent: Tensor               # (B, compressed_dim, T_lat) padded
    lat_len: Tensor              # (B,) int32 — unpadded frame counts
    lat_msk: Tensor              # (B, 1, T_lat) float
    duration: Tensor             # (B,) float32 — ground truth durations in seconds
    txt_ids: Tensor | None       # (B, T_txt) int64 — None when dataset has no text
    txt_msk: Tensor | None       # (B, 1, T_txt) float — None when dataset has no text
    langs: list[str]
    style_latent: Tensor | None = None      # (B, compressed_dim, T_style) — cross-utterance ref
    style_lat_msk: Tensor | None = None     # (B, 1, T_style)
    style_same: Tensor | None = None        # (B,) bool — True: crop the reference from the
                                            # item itself (style_latent is then unused)
    self_ref_latent: Tensor | None = None   # (B, compressed_dim, T_lat) — what same-utterance
                                            # crops are cut from (degraded or clean copy)


class LatentDataset(Dataset):
    """Loads pre-computed compressed latents produced by precompute_latents.py.

    Each entry in the manifest must have ``latent_path`` and ``duration``
    fields.  When ``require_text=True`` (default), entries without a ``text``
    field are skipped — this is required for CFM-mode training where the frozen
    VectorFieldEstimator needs real text embeddings.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        min_lat_frames: int = 6,
        require_text: bool = True,
        cross_utterance: bool = False,
        same_utterance_prob: float = 0.0,
        exclude_speakers: set[str] | None = None,
        ref_degrade_prob: float = 0.0,
    ) -> None:
        """``cross_utterance``: each item also gets a reference from another
        utterance of the same speaker (global "<corpus>/<speaker>" key).  With
        probability ``same_utterance_prob``, or when the speaker has no other
        utterance, the item is flagged ``style_same`` and the reference is
        cropped from the item itself instead.

        ``exclude_speakers``: "<corpus>/<speaker>" keys left out entirely
        (held-out evaluation speakers).

        ``ref_degrade_prob``: probability that a reference is read from a
        channel-degraded copy (``degraded_latent_paths``, written by
        open_supertonic_tts.training.precompute_degraded_latents) instead of the clean latent.
        The target latent is always clean.  For same-utterance references
        the degraded copy of the item itself is returned as
        ``self_ref_latent`` (frame-aligned with ``latent``).

        ``min_lat_frames``: items shorter than this many compressed-latent
        frames (≈14.36 per second) are dropped.
        """
        self.ref_degrade_prob = ref_degrade_prob
        self.entries: list[dict] = []
        self.cross_utterance = cross_utterance
        self.same_utterance_prob = same_utterance_prob
        n_missing_fields = 0
        n_missing_text = 0
        n_excluded = 0
        n_short = 0
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                e = json.loads(line)
                if "latent_path" not in e or "duration" not in e:
                    n_missing_fields += 1
                    continue
                if require_text and not e.get("text"):
                    n_missing_text += 1
                    continue
                if exclude_speakers and speaker_key(e) in exclude_speakers:
                    n_excluded += 1
                    continue
                if math.ceil(e["duration"] * _LATENT_FPS) < min_lat_frames:
                    n_short += 1
                    continue
                self.entries.append(e)
        if n_missing_fields:
            _LOGGER.warning(
                "LatentDataset: skipped %d entries missing latent_path/duration", n_missing_fields
            )
        if n_short:
            _LOGGER.info("LatentDataset: skipped %d entries shorter than %d latent frames",
                         n_short, min_lat_frames)
        if n_excluded:
            _LOGGER.info(
                "LatentDataset: excluded %d entries of %d held-out speakers",
                n_excluded, len(exclude_speakers or ()),
            )
        if n_missing_text:
            _LOGGER.warning(
                "LatentDataset: skipped %d entries missing text (require_text=True)", n_missing_text
            )
        _LOGGER.info("LatentDataset: %d entries from %s", len(self.entries), manifest_path)

        # Build speaker → indices index for cross-utterance sampling.
        # Keyed on "<corpus>/<speaker>": bare speaker_id integers from older
        # manifests are per-corpus and name different people.
        self._speaker_index: dict[str, list[int]] = {}
        self._entry_speaker: list[str | None] = []
        if cross_utterance:
            for i, e in enumerate(self.entries):
                key = speaker_key(e)
                self._entry_speaker.append(key)
                if key is not None:
                    self._speaker_index.setdefault(key, []).append(i)
            n_paired = sum(len(v) for v in self._speaker_index.values() if len(v) > 1)
            _LOGGER.info(
                "LatentDataset cross-utterance: %d speakers; %d/%d items have another "
                "utterance of their speaker (the rest use same-utterance crops)",
                len(self._speaker_index), n_paired, len(self.entries),
            )

    def __len__(self) -> int:
        return len(self.entries)

    def _ref_latent(self, e: dict) -> tuple[Tensor, bool]:
        """Latent to read a reference from: a degraded copy with probability
        ``ref_degrade_prob`` (when the entry has one), else the clean latent."""
        paths = e.get("degraded_latent_paths")
        if paths and random.random() < self.ref_degrade_prob:
            return torch.load(random.choice(paths), weights_only=True), True
        return torch.load(e["latent_path"], weights_only=True), False

    def __getitem__(self, idx: int) -> dict:
        e = self.entries[idx]
        item: dict = {
            "latent":   torch.load(e["latent_path"], weights_only=True),  # (compressed_dim, T_lat)
            "duration": torch.tensor(e["duration"], dtype=torch.float32),
            "lang":     e.get("lang", "unk"),
        }
        text = e.get("text")
        if text is not None:
            item["text"] = text
            tokens = _get_vectorizer().tokenize_str(text, lang=item["lang"], return_tensor=False)
            item["token_sequence"] = torch.tensor(tokens, dtype=torch.int64)

        same = True
        if self.cross_utterance:
            key = self._entry_speaker[idx]
            others = [c for c in self._speaker_index.get(key, []) if c != idx] if key else []
            if others and random.random() >= self.same_utterance_prob:
                ref_e = self.entries[random.choice(others)]
                item["style_latent"], _ = self._ref_latent(ref_e)
                item["style_same"] = same = False
            else:
                # No other utterance of this speaker (or same-utterance draw):
                # never borrow another speaker's voice — crop from the item itself.
                item["style_latent"] = item["latent"]
                item["style_same"] = True
        if same and self.ref_degrade_prob > 0.0:
            ref, degraded = self._ref_latent(e)
            if degraded and ref.shape == item["latent"].shape:
                item["self_ref_latent"] = ref   # frame-aligned degraded copy of the item

        return item


class LatentCollate:
    """Collates LatentDataset items into a LatentBatch.

    Pads latents along the time axis and computes masks.  Text tokens are
    always collated; a ``ValueError`` is raised if any item in the batch is
    missing a ``token_sequence`` (use ``LatentDataset(require_text=True)`` to
    filter them out at load time).
    """

    def __call__(self, items: list[dict]) -> LatentBatch:
        items = sorted(items, key=lambda x: x["latent"].size(-1), reverse=True)

        B = len(items)
        compressed_dim = items[0]["latent"].size(0)
        max_lat_len = items[0]["latent"].size(-1)  # sorted descending

        latents  = torch.zeros(B, compressed_dim, max_lat_len)
        lat_len  = torch.zeros(B, dtype=torch.int32)
        duration = torch.stack([item["duration"] for item in items])
        langs    = [item["lang"] for item in items]

        for i, item in enumerate(items):
            T = item["latent"].size(-1)
            latents[i, :, :T] = item["latent"]
            lat_len[i] = T

        lat_msk = length_to_mask(lat_len, max_len=max_lat_len)  # (B, 1, T_lat)

        if any("token_sequence" not in item for item in items):
            raise ValueError(
                "LatentCollate: all items must have a token_sequence. "
                "Use LatentDataset(require_text=True) to filter items without text."
            )

        max_txt = max(item["token_sequence"].size(0) for item in items)
        txt_ids = torch.zeros(B, max_txt, dtype=torch.int64)
        txt_len = torch.zeros(B, dtype=torch.int32)
        for i, item in enumerate(items):
            tl = item["token_sequence"].size(0)
            txt_ids[i, :tl] = item["token_sequence"]
            txt_len[i] = tl
        txt_msk = length_to_mask(txt_len, max_len=max_txt)

        style_latents: Tensor | None = None
        style_lat_msk: Tensor | None = None
        # Degraded copies of the items themselves (same-utterance references);
        # items without one use their clean latent
        self_ref: Tensor | None = None
        if any("self_ref_latent" in item for item in items):
            self_ref = latents.clone()
            for i, item in enumerate(items):
                if "self_ref_latent" in item:
                    T = item["self_ref_latent"].size(-1)
                    self_ref[i, :, :T] = item["self_ref_latent"]

        style_same: Tensor | None = None
        if "style_latent" in items[0]:
            style_same = torch.tensor([bool(item.get("style_same", False)) for item in items])
            style_lens = [item["style_latent"].size(-1) for item in items]
            max_style_len = max(style_lens)
            sl_tensors = torch.zeros(B, compressed_dim, max_style_len)
            sl_len = torch.zeros(B, dtype=torch.int32)
            for i, item in enumerate(items):
                T = item["style_latent"].size(-1)
                sl_tensors[i, :, :T] = item["style_latent"]
                sl_len[i] = T
            style_latents = sl_tensors
            style_lat_msk = length_to_mask(sl_len, max_len=max_style_len)

        return LatentBatch(
            latent=latents,
            lat_len=lat_len,
            lat_msk=lat_msk,
            duration=duration,
            txt_ids=txt_ids,
            txt_msk=txt_msk,
            langs=langs,
            style_latent=style_latents,
            style_lat_msk=style_lat_msk,
            style_same=style_same,
            self_ref_latent=self_ref,
        )


class InterleavedLoader:
    """Wraps a main DataLoader and injects batches from a golden DataLoader every N steps.

    On golden steps (``step % golden_every == 0``) the batch yielded is drawn
    from the golden loader (cycling). On all other steps the main loader batch
    is used. The golden batch has ``Batch.target_latent`` set; regular batches
    have it as ``None``.
    """

    def __init__(
        self: InterleavedLoader,
        main_loader: DataLoader,
        golden_loader: DataLoader,
        golden_every: int = 10,
    ) -> None:
        self._main = main_loader
        self._golden = golden_loader
        self._golden_every = golden_every

    def __len__(self: InterleavedLoader) -> int:
        return len(self._main)

    def __iter__(self: InterleavedLoader):
        from itertools import cycle
        golden_cycle = cycle(self._golden)
        for step, batch in enumerate(self._main):
            if step % self._golden_every == 0:
                yield next(golden_cycle)
            else:
                yield batch


class UtteranceDataModule(lightning.LightningDataModule):
    def __init__(
        self: UtteranceDataModule,
        dataset_paths: list[str | Path],
        validation_split: float,
        num_test_examples: int,
        max_seq_length: int,
        batch_size: int = 8,
        num_workers: int = 2,
        encoder_path: str | None = None,
        max_spect_length: int | None = None,
        val_dataset_paths: list[str | Path] | None = None,
        min_audio_length: int = 65536,
        golden_dataset_path: str | Path | None = None,
        golden_every: int = 10,
    ):
        super().__init__()
        self.dataset_paths = dataset_paths
        self.val_dataset_paths = val_dataset_paths
        self.validation_split = validation_split
        self.num_test_examples = num_test_examples
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.golden_dataset_path = golden_dataset_path
        self.golden_every = golden_every

        # Dataset splits
        self._datasets: dict[str, Dataset] = {}

        # Collate class — segment_size sets the minimum padded audio length so that
        # short utterances are always long enough for the discriminator segment crop.
        self.collate_fn = UtteranceCollate(
            segment_size=min_audio_length,
            encoder_path=encoder_path,
            max_spect_length=max_spect_length,
        )

        # Stateful sampler — created in setup(), saved/loaded with checkpoints
        self._train_sampler: ResumableSampler | None = None

    def setup(
        self: UtteranceDataModule,
        stage: str | None = None,  # noqa: ARG002
    ) -> None:
        if not self.dataset_paths:
            _LOGGER.debug("No dataset to load")
            return

        if self.val_dataset_paths:
            # Pre-split mode: training and validation come from separate files.
            # A small test set is carved out of the validation data so that the
            # test_dataloader always has something to return.
            train_ds = UtteranceDataset(
                self.dataset_paths, max_seq_length=self.max_seq_length
            )
            full_val = UtteranceDataset(
                self.val_dataset_paths, max_seq_length=self.max_seq_length
            )
            n_test = min(self.num_test_examples, len(full_val))
            n_val  = len(full_val) - n_test
            valid_ds, test_ds = random_split(full_val, [n_val, n_test])
            self._datasets["training"]  = train_ds
            self._datasets["validation"] = valid_ds
            self._datasets["testing"]    = test_ds
        else:
            # Legacy mode: carve validation and test out of the single dataset.
            full_dataset = UtteranceDataset(
                self.dataset_paths, max_seq_length=self.max_seq_length
            )
            valid_set_size = int(len(full_dataset) * self.validation_split)
            train_set_size = len(full_dataset) - valid_set_size - self.num_test_examples

            train_ds, test_ds, valid_ds = random_split(
                full_dataset, [train_set_size, self.num_test_examples, valid_set_size]
            )
            self._datasets["training"]  = train_ds
            self._datasets["testing"]   = test_ds
            self._datasets["validation"] = valid_ds

        self._train_sampler = ResumableSampler(self._datasets["training"])

    def state_dict(self) -> dict:
        if self._train_sampler is None:
            return {}
        return {"train_sampler": self._train_sampler.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        if self._train_sampler is not None and "train_sampler" in state:
            self._train_sampler.load_state_dict(state["train_sampler"])

    def train_dataloader(self: UtteranceDataModule) -> DataLoader:
        return DataLoader(
            self._datasets["training"],
            batch_size=self.batch_size,
            sampler=self._train_sampler,
            collate_fn=self.collate_fn,
            num_workers=self.num_workers,
        )

    def build_golden_loader(self: UtteranceDataModule) -> DataLoader | None:
        """Build and return a DataLoader for the golden dataset, or None if not configured."""
        if self.golden_dataset_path is None:
            return None
        golden_ds = GoldenUtteranceDataset(self.golden_dataset_path)
        golden_collate = UtteranceCollate(segment_size=self.collate_fn.segment_size)
        return DataLoader(
            golden_ds,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=golden_collate,
            num_workers=min(self.num_workers, 2),
            drop_last=False,
        )

    def val_dataloader(self: UtteranceDataModule) -> DataLoader:
        return DataLoader(
            self._datasets["validation"],
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.collate_fn,
            num_workers=self.num_workers,
        )

    def test_dataloader(self: UtteranceDataModule) -> DataLoader:
        return DataLoader(
            self._datasets["testing"],
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.collate_fn,
            num_workers=self.num_workers,
        )
