from __future__ import annotations
import json
import logging
import lightning
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence


import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, RandomSampler, random_split

from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import (
    SpeechEncoder,
)
from supertonic_tts.models.modules.text_vectorizer import TextVectorizer
from supertonic_tts.models.modules.helpers import length_to_mask


_LOGGER = logging.getLogger("supertonic_tts.dataset")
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
        )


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
        min_audio_length: int = 33280,
    ):
        super().__init__()
        self.dataset_paths = dataset_paths
        self.val_dataset_paths = val_dataset_paths
        self.validation_split = validation_split
        self.num_test_examples = num_test_examples
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.num_workers = num_workers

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
