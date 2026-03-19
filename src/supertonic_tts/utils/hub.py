"""Utilities for downloading Supertonic models from the Hugging Face Hub."""
from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

REPO_ID = "Supertone/supertonic-2"
VOICE_STYLES_DIR = "voice_styles"

# ONNX filenames expected by each load_from_onnx method
ONNX_FILES = [
    "duration_predictor.onnx",
    "text_encoder.onnx",
    "vector_estimator.onnx",
    "vocoder.onnx",
]


def download_onnx_models(
    repo_id: str = REPO_ID,
    revision: str | None = None,
    token: str | None = None,
) -> Path:
    """Download ONNX inference models from the Hub and return the local directory.

    Files are stored in the standard Hugging Face cache
    (``$HF_HOME/hub`` or ``~/.cache/huggingface/hub``) so repeated calls are
    instant — the hub client skips files that are already cached.

    Parameters
    ----------
    repo_id:
        Hugging Face repository ID (default: ``Supertone/supertonic-2``).
    revision:
        Git revision (branch, tag, or commit SHA).  ``None`` uses the default
        branch (usually ``main``).
    token:
        Hugging Face access token.  Only needed for private repositories.

    Returns
    -------
    Path
        Local path to the directory containing the downloaded ONNX files.
        Pass this as ``onnx_dir`` to ``SpeechGenerator.load_from_onnx``.
    """
    local_dir = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        token=token,
        allow_patterns=["*.onnx"],
    )
    return Path(local_dir)


def download_voice_styles(
    repo_id: str = REPO_ID,
    revision: str | None = None,
    token: str | None = None,
) -> Path:
    """Download all voice style files from the Hub and return the local directory.

    Voice styles are stored under ``voice_styles/`` in the repository and are
    JSON files loadable by ``Style.load``.  Files already in the cache are not
    re-downloaded.

    Parameters
    ----------
    repo_id:
        Hugging Face repository ID (default: ``Supertone/supertonic-2``).
    revision:
        Git revision.  ``None`` uses the default branch.
    token:
        Hugging Face access token for private repositories.

    Returns
    -------
    Path
        Local path to the ``voice_styles/`` directory inside the cached
        snapshot.  Pass individual ``.json`` files inside it to
        ``Style.load`` or ``SpeechGenerator.load_style``.
    """
    local_dir = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        token=token,
        allow_patterns=[f"{VOICE_STYLES_DIR}/*.json"],
    )
    return Path(local_dir) / VOICE_STYLES_DIR


def download_voice_style(
    style_name: str,
    repo_id: str = REPO_ID,
    revision: str | None = None,
    token: str | None = None,
) -> Path:
    """Download a single voice style file and return its local path.

    Parameters
    ----------
    style_name:
        Filename of the style (with or without the ``.json`` extension),
        e.g. ``"en_female_1"`` or ``"en_female_1.json"``.
    repo_id:
        Hugging Face repository ID.
    revision:
        Git revision.  ``None`` uses the default branch.
    token:
        Hugging Face access token for private repositories.

    Returns
    -------
    Path
        Local path to the cached style JSON file.  Pass directly to
        ``Style.load`` or ``SpeechGenerator.load_style``.
    """
    if not style_name.endswith(".json"):
        style_name = f"{style_name}.json"
    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=f"{VOICE_STYLES_DIR}/{style_name}",
        revision=revision,
        token=token,
    )
    return Path(local_path)


def load_generator_from_hub(
    repo_id: str = REPO_ID,
    revision: str | None = None,
    token: str | None = None,
    training: bool = False,
) -> "SpeechGenerator":  # noqa: F821  (avoid circular import at module level); # type: ignore
    """Download ONNX models and return a ready-to-use ``SpeechGenerator``.

    Parameters
    ----------
    repo_id:
        Hugging Face repository ID.
    revision:
        Git revision.  ``None`` uses the default branch.
    token:
        Hugging Face access token for private repositories.
    training:
        If ``True``, keep sub-modules in training mode after loading.

    Returns
    -------
    SpeechGenerator
        Model with weights loaded from the cached ONNX files.
    """
    from supertonic_tts.models.speech_generator import SpeechGenerator

    onnx_dir = download_onnx_models(repo_id=repo_id, revision=revision, token=token)
    generator = SpeechGenerator()
    generator.load_from_onnx(str(onnx_dir), training=training)
    return generator
