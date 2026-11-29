"""Download Supertonic 2 weights and assets from the Hugging Face Hub.

Two repositories are used:

* ``Supertone/supertonic-2`` — the official release: ONNX graphs of the text
  encoder, vector field estimator, duration predictor and vocoder, the ten
  preset voices and the character table (``onnx/unicode_indexer.json``).
* ``fdemelo/open-supertonic2-pytorch`` — the same modules as PyTorch files,
  plus the speech encoder and the TTL / DP style encoders needed to clone
  voices (``pt/*.pt``).

Files are cached in the standard Hugging Face cache, so repeated calls are
instant.  For the high-level API see :class:`open_supertonic_tts.OpenSupertonicTTS`.
"""
from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

SUPERTONE_REPO = "Supertone/supertonic-2"
PT_REPO = "fdemelo/open-supertonic2-pytorch"
VOICE_STYLES_DIR = "voice_styles"
REPO_ID = SUPERTONE_REPO  # backwards compatibility

# Files expected by the ``load_from_onnx`` / ``load_from_pt`` methods
ONNX_FILES = [
    "duration_predictor.onnx",
    "text_encoder.onnx",
    "vector_estimator.onnx",
    "vocoder.onnx",
]
PT_FILES = [
    "duration_predictor.pt",
    "text_encoder.pt",
    "vector_estimator.pt",
    "vocoder.pt",
]
VOICE_CLONING_PT_FILES = [
    "speech-encoder.pt",
    "ttl-style-encoder.pt",
    "dp-style-encoder.pt",
]


def detect_backend(
    repo_id: str,
    revision: str | None = None,
    token: str | None = None,
) -> str | None:
    """``"pt"`` or ``"onnx"`` depending on the weight files in a Hub repository.

    Returns ``None`` when the repository cannot be listed (e.g. offline).
    """
    from huggingface_hub import HfApi

    try:
        files = set(HfApi().list_repo_files(repo_id, revision=revision, token=token))
    except Exception:
        return None
    if all(f"pt/{f}" in files or f in files for f in PT_FILES):
        return "pt"
    if all(f"onnx/{f}" in files or f in files for f in ONNX_FILES):
        return "onnx"
    raise ValueError(f"{repo_id} holds neither the PyTorch (.pt) nor the ONNX Supertonic weights")


def download_repo(
    repo_id: str,
    backend: str = "pt",
    voice_cloning: bool = True,
    revision: str | None = None,
    token: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
) -> Path:
    """Download what inference needs from a Hub repository; returns the local snapshot root.

    The weights for ``backend`` (in ``pt/`` / ``onnx/`` or at the top level),
    the voice-cloning modules when present and requested, the preset voices
    and the character table.  The snapshot has the layout
    :meth:`OpenSupertonicTTS.from_dir` reads.
    """
    weights = PT_FILES if backend == "pt" else ONNX_FILES
    if backend == "pt" and voice_cloning:
        weights = weights + VOICE_CLONING_PT_FILES
    patterns = [p for f in weights for p in (f"{backend}/{f}", f)]
    patterns += [f"{VOICE_STYLES_DIR}/*.json", "unicode_indexer.json", "onnx/unicode_indexer.json",
                 "tts.json", f"{backend}/tts.json"]
    return Path(snapshot_download(repo_id=repo_id, revision=revision, token=token, cache_dir=cache_dir,
                                  local_files_only=local_files_only, allow_patterns=patterns))


def download_onnx_models(
    repo_id: str = SUPERTONE_REPO,
    revision: str | None = None,
    token: str | None = None,
) -> Path:
    """Download the official ONNX models; returns the directory holding the ``.onnx`` files.

    Pass it as ``onnx_dir`` to ``SpeechGenerator.load_from_onnx`` (and
    ``<dir>/vocoder.onnx`` to ``SpeechDecoder.load_from_onnx``).
    """
    root = Path(snapshot_download(repo_id=repo_id, revision=revision, token=token,
                                  allow_patterns=["onnx/*"]))
    return root / "onnx"


def download_pt_models(
    repo_id: str = PT_REPO,
    revision: str | None = None,
    token: str | None = None,
    voice_cloning: bool = True,
) -> Path:
    """Download the PyTorch modules; returns the directory holding the ``.pt`` files.

    Pass it as ``pt_dir`` to ``SpeechGenerator.load_from_pt``.  With
    ``voice_cloning=False`` only the four inference modules are fetched.
    """
    files = PT_FILES + (VOICE_CLONING_PT_FILES if voice_cloning else [])
    root = Path(snapshot_download(repo_id=repo_id, revision=revision, token=token,
                                  allow_patterns=[f"pt/{f}" for f in files]))
    return root / "pt"


def download_voice_cloning_models(
    repo_id: str = PT_REPO,
    revision: str | None = None,
    token: str | None = None,
) -> Path:
    """Download only the speech encoder and style encoders; returns their directory."""
    root = Path(snapshot_download(repo_id=repo_id, revision=revision, token=token,
                                  allow_patterns=[f"pt/{f}" for f in VOICE_CLONING_PT_FILES]))
    return root / "pt"


def download_unicode_indexer(
    repo_id: str = SUPERTONE_REPO,
    revision: str | None = None,
    token: str | None = None,
) -> Path:
    """Download Supertone's character table (``unicode_indexer.json``)."""
    return Path(hf_hub_download(repo_id=repo_id, filename="onnx/unicode_indexer.json",
                                revision=revision, token=token))


def download_voice_styles(
    repo_id: str = SUPERTONE_REPO,
    revision: str | None = None,
    token: str | None = None,
) -> Path:
    """Download the preset voices (``F1``–``F5``, ``M1``–``M5``); returns their directory."""
    root = Path(snapshot_download(repo_id=repo_id, revision=revision, token=token,
                                  allow_patterns=[f"{VOICE_STYLES_DIR}/*.json"]))
    return root / VOICE_STYLES_DIR


def download_voice_style(
    style_name: str,
    repo_id: str = SUPERTONE_REPO,
    revision: str | None = None,
    token: str | None = None,
) -> Path:
    """Download one preset voice (``"F1"`` or ``"F1.json"``) and return its local path."""
    if not style_name.endswith(".json"):
        style_name = f"{style_name}.json"
    return Path(hf_hub_download(repo_id=repo_id, filename=f"{VOICE_STYLES_DIR}/{style_name}",
                                revision=revision, token=token))


def load_generator_from_hub(
    repo_id: str | None = None,
    revision: str | None = None,
    token: str | None = None,
    training: bool = False,
    backend: str = "onnx",
) -> "SpeechGenerator":  # noqa: F821
    """Return a ``SpeechGenerator`` (text encoder, flow model, duration predictor).

    ``backend="onnx"`` reads the official ONNX graphs (default repo
    ``Supertone/supertonic-2``); ``backend="pt"`` reads the PyTorch files
    (default repo ``fdemelo/open-supertonic2-pytorch``), including the style
    encoders.  The vocoder is not part of ``SpeechGenerator``: use
    :meth:`open_supertonic_tts.OpenSupertonicTTS.from_pretrained` for a complete pipeline.
    """
    from open_supertonic_tts.models.speech_generator import SpeechGenerator

    generator = SpeechGenerator()
    if backend == "onnx":
        generator.load_from_onnx(str(download_onnx_models(repo_id or SUPERTONE_REPO, revision, token)),
                                 training=training)
    elif backend == "pt":
        generator.load_from_pt(str(download_pt_models(repo_id or PT_REPO, revision, token)),
                               training=training)
    else:
        raise ValueError(f"backend must be 'onnx' or 'pt', got {backend!r}")
    return generator
