#!/usr/bin/env python3
from __future__ import annotations
import argparse
import csv
import dataclasses
import itertools
import json
import logging
import os
from collections import Counter
from dataclasses import dataclass
from multiprocessing import JoinableQueue, Process, Queue
from pathlib import Path
from typing import Any, Callable, Iterable, Generator


from open_supertonic_tts.audio.vad import SileroVoiceActivityDetector
from open_supertonic_tts.audio import cache_norm_audio
from open_supertonic_tts.__version__ import __version__ as _version


_LOGGER = logging.getLogger("open_supertonic_tts.training.preprocess")


@dataclass
class DatasetItem:
    input_wave_path: Path
    lang: str = "en"
    text: str | None = None
    speaker: str | None = None
    speaker_id: int | None = None
    audio_path: Path | None = None
    spect_path: Path | None = None


class PathEncoder(json.JSONEncoder):
    def default(self: PathEncoder, o: Any) -> Any:
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


class TextCasing:
    def __init__(self: TextCasing, casing: str) -> None:
        if casing == "lower":
            self.casing: Callable = str.lower
        elif casing == "upper":
            self.casing: Callable = str.upper
        elif casing == "casefold":
            self.casing: Callable = str.casefold
        else:
            self.casing: Callable = lambda s: s

    def __call__(self: TextCasing, s: str) -> str:
        return self.casing(s)


# Helper to process batch
def process_batch(args: argparse.Namespace, queue_in: JoinableQueue, queue_out: Queue):
    try:
        import torch
        torch.set_num_threads(1)
        casing = TextCasing(args.text_casing)
        silence_detector = SileroVoiceActivityDetector.load()

        while True:
            item_batch = queue_in.get()
            if item_batch is None:
                break

            for item in item_batch:
                try:
                    if item.text is not None:
                        item.text = casing(item.text)
                    if not args.skip_audio:
                        item.audio_path, item.spect_path = cache_norm_audio(
                            item.input_wave_path,
                            args.cache_dir,
                            silence_detector,
                            args.sample_rate,
                        )
                    queue_out.put(item)
                except TimeoutError:
                    _LOGGER.error("Skipping dataset item due to timeout: %s", item)
                    queue_out.put(None)
                except Exception:
                    _LOGGER.exception("Failed to process dataset item: %s", item)
                    queue_out.put(None)

            queue_in.task_done()
    except Exception:
        _LOGGER.exception("process_batch")


# Helpers for loading dataset items
def ljspeech_dataset(args: argparse.Namespace) -> Iterable[DatasetItem]:
    dataset_dir = args.input_dir
    lang = args.language
    is_single_speaker = args.single_speaker
    speaker_id = args.speaker_id
    skip_audio = args.skip_audio

    # filename|speaker|text
    # speaker is optional
    metadata_path = dataset_dir / "metadata.csv"
    assert metadata_path.exists(), f"Missing {metadata_path}"

    wav_dir = dataset_dir / "wav"
    if not wav_dir.is_dir():
        wav_dir = dataset_dir / "wavs"

    if not wav_dir.is_dir():
        wav_dir = dataset_dir / "flac"

    if not wav_dir.is_dir():
        wav_dir = dataset_dir / "flacs"

    with open(metadata_path, "r", encoding="utf-8") as csv_file:
        reader = csv.reader(csv_file, delimiter="|")
        for row in reader:
            assert len(row) >= 2, "Not enough columns"

            speaker: str | None = None
            if is_single_speaker or (len(row) == 2):
                filename, text = row[0], row[-1]
            else:
                filename, speaker, text = row[0], row[1], row[-1]

            # Try file name relative to metadata
            wav_path = metadata_path.parent / filename

            if not wav_path.exists():
                # Try with .wav
                wav_path = metadata_path.parent / f"{filename}.wav"

            if not wav_path.exists():
                # Try with .flac
                wav_path = metadata_path.parent / f"{filename}.flac"

            if not wav_path.exists():
                # Try wav/ or wavs/
                wav_path = wav_dir / filename

            if not wav_path.exists():
                # Try with .wav
                wav_path = wav_dir / f"{filename}.wav"

            if not wav_path.exists():
                # Try with .flac
                wav_path = wav_dir / f"{filename}.flac"

            if not skip_audio:
                if not wav_path.exists():
                    _LOGGER.warning("Missing %s", filename)
                    continue

                if wav_path.stat().st_size == 0:
                    _LOGGER.warning("Empty file: %s", wav_path)
                    continue

            yield DatasetItem(
                text=text,
                input_wave_path=wav_path,
                lang=lang,
                speaker=speaker,
                speaker_id=speaker_id,
            )


def mycroft_dataset(args: argparse.Namespace) -> Iterable[DatasetItem]:
    dataset_dir = args.input_dir
    lang = args.language
    is_single_speaker = args.single_speaker
    skip_audio = args.skip_audio

    speaker_id = 0
    for metadata_path in dataset_dir.glob("**/*-metadata.txt"):
        speaker = metadata_path.parent.name if not is_single_speaker else None
        with open(metadata_path, "r", encoding="utf-8") as csv_file:
            # filename|text|length
            reader = csv.reader(csv_file, delimiter="|")
            for row in reader:
                filename, text = row[0], row[1]
                wav_path = metadata_path.parent / filename
                if skip_audio or (wav_path.exists() and (wav_path.stat().st_size > 0)):
                    yield DatasetItem(
                        text=text,
                        input_wave_path=wav_path,
                        lang=lang,
                        speaker=speaker,
                        speaker_id=speaker_id if not is_single_speaker else None,
                    )
        speaker_id += 1


_AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg"}


def audio_only_dataset(args: argparse.Namespace) -> Iterable[DatasetItem]:
    """Dataset helper for audio-only collections with no aligned text.

    Directory layout:
    - Single-speaker (``--single-speaker``): audio files anywhere under
      ``--input-dir``.
    - Multi-speaker: each immediate sub-directory of ``--input-dir`` is
      treated as one speaker; audio files are discovered recursively within it.
    """
    dataset_dir = args.input_dir
    lang = args.language
    is_single_speaker = args.single_speaker
    skip_audio = args.skip_audio

    def _is_valid(p: Path) -> bool:
        return p.suffix.lower() in _AUDIO_EXTENSIONS and (
            skip_audio or (p.exists() and p.stat().st_size > 0)
        )

    if is_single_speaker:
        for audio_path in sorted(dataset_dir.rglob("*")):
            if _is_valid(audio_path):
                yield DatasetItem(input_wave_path=audio_path, lang=lang)
    else:
        speaker_dirs = sorted(p for p in dataset_dir.iterdir() if p.is_dir())
        if not speaker_dirs:
            # Flat directory with no sub-dirs — fall back to single-speaker
            for audio_path in sorted(dataset_dir.rglob("*")):
                if _is_valid(audio_path):
                    yield DatasetItem(input_wave_path=audio_path, lang=lang)
        else:
            for speaker_id, speaker_dir in enumerate(speaker_dirs):
                speaker = speaker_dir.name
                for audio_path in sorted(speaker_dir.rglob("*")):
                    if _is_valid(audio_path):
                        yield DatasetItem(
                            input_wave_path=audio_path,
                            lang=lang,
                            speaker=speaker,
                            speaker_id=speaker_id,
                        )


# Helper to slice an iterable
def batched(iterable: Iterable, n: int) -> Generator[list]:
    "Batch data into lists of length n. The last batch may be shorter."
    # batched('ABCDEFG', 3) --> ABC DEF G
    if n < 1:
        raise ValueError("n must be at least one")
    it = iter(iterable)
    batch = list(itertools.islice(it, n))
    while batch:
        yield batch
        batch = list(itertools.islice(it, n))


# Main entry point
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir", required=True, help="Directory with audio dataset"
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write output files for training",
    )
    parser.add_argument("--language", required=True, help="Language")
    parser.add_argument(
        "--sample-rate",
        type=int,
        required=True,
        help="Target sample rate for voice (hertz)",
    )
    parser.add_argument(
        "--dataset-format", choices=("ljspeech", "mycroft", "audio"), required=True
    )
    parser.add_argument("--cache-dir", help="Directory to cache processed audio files")
    parser.add_argument("--max-workers", type=int)
    parser.add_argument(
        "--single-speaker", action="store_true", help="Force single speaker dataset"
    )
    parser.add_argument(
        "--speaker-id", type=int, help="Add speaker id to single speaker dataset"
    )
    parser.add_argument(
        "--speaker-name",
        help="Speaker name written to every item (for a single speaker processed on its "
             "own, e.g. one LibriTTS speaker directory); otherwise it is lost",
    )
    parser.add_argument(
        "--text-casing",
        choices=("ignore", "lower", "upper", "casefold"),
        default="ignore",
        help="Casing applied to dataset item text",
    )

    parser.add_argument(
        "--dataset-name",
        help="Name of dataset to put in config (default: name of <ouput_dir>/../)",
    )
    parser.add_argument(
        "--audio-quality",
        help="Audio quality to put in config (default: name of <output_dir>)",
    )
    parser.add_argument(
        "--skip-audio", action="store_true", help="Don't preprocess audio"
    )
    parser.add_argument(
        "--debug", action="store_true", help="Print DEBUG messages to the console"
    )
    args = parser.parse_args()

    if args.single_speaker and (args.speaker_id is not None):
        _LOGGER.fatal("--single-speaker and --speaker-id cannot both be provided")
        return

    level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(level=level)
    logging.getLogger().setLevel(level)

    # Prevent log spam
    logging.getLogger("numba").setLevel(logging.WARNING)

    # Convert to paths and create output directories
    args.input_dir = Path(args.input_dir)
    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    args.cache_dir = (
        Path(args.cache_dir)
        if args.cache_dir
        else args.output_dir / "cache" / str(args.sample_rate)
    )
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset_format == "mycroft":
        make_dataset = mycroft_dataset
    elif args.dataset_format == "audio":
        make_dataset = audio_only_dataset
    else:
        make_dataset = ljspeech_dataset

    # Collect dataset items (single pass — reused below for processing)
    _LOGGER.debug("Counting number of speakers/items in the dataset")
    all_items = list(make_dataset(args))
    if args.speaker_name:
        for item in all_items:
            item.speaker = args.speaker_name
    num_items = len(all_items)
    assert num_items > 0, "No items found"

    speaker_counts: Counter[str] = Counter()
    for item in all_items:
        speaker_counts[item.speaker or ""] += 1

    is_multispeaker = len(speaker_counts) > 1
    speaker_ids: dict[str, int] = {}

    if is_multispeaker:
        _LOGGER.info("%s speakers detected", len(speaker_counts))

        # Assign speaker ids by most number of items first
        for speaker_id, (speaker, _) in enumerate(
            speaker_counts.most_common()
        ):
            speaker_ids[speaker] = speaker_id
    else:
        _LOGGER.info("Single speaker dataset")

    # Write config
    audio_quality = args.audio_quality or args.output_dir.name
    dataset_name = args.dataset_name or args.output_dir.parent.name

    with open(args.output_dir / "config.json", "w", encoding="utf-8") as config_file:
        json.dump(
            {
                "dataset": dataset_name,
                "audio": {
                    "sample_rate": args.sample_rate,
                    "quality": audio_quality,
                },
                "language": {
                    "code": args.language,
                },
                "inference": {"n_steps": 10},
                "num_speakers": len(speaker_counts),
                "speaker_id_map": speaker_ids,
                "model_version": _version,
            },
            config_file,
            ensure_ascii=False,
            indent=4,
        )
    _LOGGER.info("Wrote dataset config")

    if (args.max_workers is None) or (args.max_workers < 1):
        args.max_workers = os.cpu_count()

    assert args.max_workers is not None

    batch_size = max(1, num_items // (args.max_workers * 2))
    queue_in: Queue[Iterable[DatasetItem] | None] = JoinableQueue()
    queue_out: Queue[DatasetItem | None] = Queue()

    processes = [
        Process(target=process_batch, args=(args, queue_in, queue_out))
        for _ in range(args.max_workers)
    ]
    for proc in processes:
        proc.start()

    _LOGGER.info(
        "Processing %s dataset items(s) with %s worker(s)", num_items, args.max_workers
    )
    with open(args.output_dir / "dataset.jsonl", "w", encoding="utf-8") as dataset_file:
        for item_batch in batched(all_items, batch_size):
            queue_in.put(item_batch)

        _LOGGER.debug("Waiting for jobs to finish")
        for _ in range(num_items):
            item = queue_out.get()
            if item is not None:
                # Per-run ids: only unique within this run.  Merged manifests
                # get global ids from open_supertonic_tts.data.speakers.
                if item.speaker is not None:
                    item.speaker_id = speaker_ids.get(item.speaker, item.speaker_id)

                item_dict = dataclasses.asdict(item)

                # JSONL
                json.dump(
                    item_dict,
                    dataset_file,
                    ensure_ascii=False,
                    cls=PathEncoder,
                )
                print("", file=dataset_file)

    # Signal workers to stop
    for proc in processes:
        queue_in.put(None)

    # Wait for workers to stop
    for proc in processes:
        proc.join()


if __name__ == "__main__":
    main()
