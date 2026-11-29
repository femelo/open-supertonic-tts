"""High-level text-to-speech and voice-cloning pipeline.

    from open_supertonic_tts import OpenSupertonicTTS

    tts = OpenSupertonicTTS.from_pretrained()                 # PyTorch weights from the Hub
    wav = tts.synthesize("Hello there!", voice="F1")      # (T,) float tensor, 44.1 kHz
    voice = tts.clone_voice("speaker.wav")                # Style from a reference recording
    tts.save_wav(tts.synthesize("Now in your voice.", voice=voice), "out.wav")

Weights can come from the PyTorch release (``backend="pt"``) or from the
official ONNX graphs (``backend="onnx"``, loaded into the same PyTorch
modules).  Voice cloning needs the speech encoder and style encoders, which
exist only in the PyTorch release; with ``backend="onnx"`` they are fetched
from it unless ``voice_cloning=False``.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn

from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import (
    SpeechDecoder,
    SpeechEncoder,
)
from open_supertonic_tts.models.modules.text_vectorizer import TextVectorizer
from open_supertonic_tts.models.speech_generator import SpeechGenerator
from open_supertonic_tts.utils import hub
from open_supertonic_tts.utils.style import Style

SAMPLE_RATE = 44100


def _load_module(path: Path, device: str | torch.device = "cpu") -> nn.Module:
    m = torch.load(str(path), weights_only=False, map_location=device)
    return getattr(m, "_orig_mod", m).eval()  # unwrap torch.compile


def _first_existing(*paths: Path) -> Path | None:
    return next((p for p in paths if p.exists()), None)


def _local_backend(root: Path) -> str:
    """``"pt"`` if a local directory holds the PyTorch weights, else ``"onnx"``."""
    return "pt" if any((d / "vocoder.pt").exists() for d in (root / "pt", root)) else "onnx"


class OpenSupertonicTTS(nn.Module):
    """Text encoder + flow-matching text-to-latent + duration predictor + vocoder,
    optionally with the speech encoder and style encoders for voice cloning."""

    sample_rate: int = SAMPLE_RATE

    def __init__(
        self,
        generator: SpeechGenerator,
        vocoder: SpeechDecoder,
        speech_encoder: SpeechEncoder | None = None,
        voices_dir: str | Path | None = None,
        indexer_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.generator = generator.eval()
        self.vocoder = vocoder.eval()
        self.speech_encoder = speech_encoder.eval() if speech_encoder is not None else None
        self.voices_dir = Path(voices_dir) if voices_dir is not None else None
        self.vectorizer = TextVectorizer(indexer_path)

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_pretrained(
        cls,
        repo_id: str | os.PathLike | None = None,
        backend: str | None = None,
        voice_cloning: bool = True,
        device: str | torch.device = "cpu",
        revision: str | None = None,
        token: str | None = None,
        cache_dir: str | os.PathLike | None = None,
        local_files_only: bool = False,
    ) -> OpenSupertonicTTS:
        """Load from a Hugging Face Hub repository or a local directory.

        ``OpenSupertonicTTS.from_pretrained("fdemelo/open-supertonic2-pytorch")``
        downloads the repository with ``huggingface_hub`` (cached in the usual
        Hugging Face cache, so later calls work offline) and builds the pipeline.

        Parameters
        ----------
        repo_id:
            Hub repository id (``"user/name"``) or local directory.  Defaults to
            ``fdemelo/open-supertonic2-pytorch``, or ``Supertone/supertonic-2`` for
            ``backend="onnx"``.  Files may sit at the top level or in ``pt/`` /
            ``onnx/``, with ``voice_styles/`` and ``unicode_indexer.json`` alongside.
        backend:
            ``"pt"`` — pickled PyTorch modules; ``"onnx"`` — official ONNX graphs,
            whose weights are loaded into the PyTorch modules.  ``None`` picks
            whichever weights the repository holds (PyTorch first).
        voice_cloning:
            Also load the speech encoder and the TTL / DP style encoders.  They
            exist only as PyTorch files; for an ONNX repository they are fetched
            from ``fdemelo/open-supertonic2-pytorch``.
        device:
            Device to move the modules to.
        revision, token, cache_dir, local_files_only:
            Passed to ``huggingface_hub.snapshot_download``.
        """
        if backend not in (None, "pt", "onnx"):
            raise ValueError(f"backend must be 'pt', 'onnx' or None, got {backend!r}")
        if repo_id is not None and Path(repo_id).is_dir():
            return cls.from_dir(repo_id, backend=backend or _local_backend(Path(repo_id)),
                                voice_cloning=voice_cloning, device=device)

        repo = str(repo_id or (hub.SUPERTONE_REPO if backend == "onnx" else hub.PT_REPO))
        if backend is None:
            backend = (None if local_files_only else hub.detect_backend(repo, revision, token)) or "pt"
        root = hub.download_repo(repo, backend, voice_cloning, revision=revision, token=token,
                                 cache_dir=cache_dir, local_files_only=local_files_only)
        tts = cls.from_dir(root, backend=backend, voice_cloning=voice_cloning, device=device)
        if tts.voices_dir is None:  # repository without preset voices: use Supertone's
            tts.voices_dir = hub.download_voice_styles()
        return tts

    @classmethod
    def from_dir(
        cls,
        path: str | os.PathLike,
        backend: str = "pt",
        voice_cloning: bool = True,
        device: str | torch.device = "cpu",
        cloning_dir: str | os.PathLike | None = None,
    ) -> OpenSupertonicTTS:
        """Load from a local directory (see :meth:`from_pretrained` for the layout).

        ``cloning_dir`` points to the voice-cloning ``.pt`` files when they are
        not next to the weights (e.g. ONNX weights in one folder).
        """
        root = Path(path)
        sub = root / backend
        weights = sub if sub.is_dir() else root
        if voice_cloning:
            cdir = Path(cloning_dir) if cloning_dir else _first_existing(
                *(d for d in (weights, root / "pt", root) if (d / "speech-encoder.pt").exists()))
            if cdir is None:
                cdir = hub.download_voice_cloning_models()
        else:
            cdir = None
        voices = _first_existing(root / "voice_styles", weights / "voice_styles")
        indexer = _first_existing(root / "unicode_indexer.json", weights / "unicode_indexer.json")
        return cls._build(backend, weights, cdir, voices_dir=voices, indexer_path=indexer, device=device)

    @classmethod
    def _build(cls, backend, weights: Path, cloning_dir: Path | None, voices_dir, indexer_path, device):
        generator = SpeechGenerator()
        if backend == "pt":
            generator.load_from_pt(str(weights))        # also picks up style encoders if present
            vocoder = SpeechDecoder.load(str(weights / "vocoder.pt"))
        else:
            generator.load_from_onnx(str(weights))
            vocoder = SpeechDecoder.load_from_onnx(str(weights / "vocoder.onnx"))
        speech_encoder = None
        if cloning_dir is not None:
            generator.load_style_encoders(str(cloning_dir / "ttl-style-encoder.pt"),
                                          str(cloning_dir / "dp-style-encoder.pt"))
            speech_encoder = _load_module(cloning_dir / "speech-encoder.pt")
        tts = cls(generator, vocoder, speech_encoder, voices_dir, indexer_path)
        return tts.to(device)

    # ------------------------------------------------------------------- voices
    @property
    def device(self) -> torch.device:
        return next(self.vocoder.parameters()).device

    @property
    def voices(self) -> list[str]:
        """Names of the preset voices available locally."""
        if self.voices_dir is None:
            return []
        return sorted(p.stem for p in self.voices_dir.glob("*.json"))

    def load_voice(self, voice: str | os.PathLike | Style) -> Style:
        """A preset name (``"F1"``), a voice-style JSON path, or a :class:`Style`."""
        if isinstance(voice, Style):
            return voice
        p = Path(voice)
        if p.suffix != ".json" and self.voices_dir is not None:
            p = self.voices_dir / f"{voice}.json"
        if not p.exists():
            raise FileNotFoundError(f"voice {voice!r} not found (presets: {', '.join(self.voices)})")
        return Style.load(p)

    def _load_reference(self, audio, sample_rate: int | None) -> torch.Tensor:
        """A path or waveform tensor → mono float waveform (T,) at 44.1 kHz."""
        import torchaudio

        if isinstance(audio, (str, os.PathLike)):
            audio, sample_rate = torchaudio.load(str(audio))
        elif sample_rate is None:
            raise ValueError("sample_rate is required when audio is a tensor")
        audio = audio.float()
        if audio.dim() == 2:
            audio = audio.mean(dim=0)
        if sample_rate != self.sample_rate:
            audio = torchaudio.functional.resample(audio, sample_rate, self.sample_rate)
        return audio

    def clone_voice(
        self,
        audio: str | os.PathLike | torch.Tensor,
        sample_rate: int | None = None,
        single_crop: bool = False,
        refine_steps: int = 0,
        lang: str = "en",
        verbose: bool = False,
        refine_method: str = "guided",
    ) -> Style:
        """Compute a voice style from a reference recording.

        ``audio`` is a file path (any format torchaudio reads) or a waveform
        tensor ``(T,)`` / ``(channels, T)`` at ``sample_rate``.  A few seconds of
        clean speech work best; references longer than 9 s are split into
        chunks whose TTL styles are averaged (``single_crop=True`` uses only the
        first 9 s).  Save the result with ``style.save(path)``.

        The style encoders alone give the style in one pass, but often only near
        the speaker.  ``refine_steps > 0`` (150 is a good value; about 45 s on a
        GPU) then fits the style to the reference with :meth:`refine_voice`
        (``refine_method``: ``"guided"``, the default, or ``"tokens"``).  ``lang`` is the language of the sentences
        used for that refinement (the reference's language is best).
        """
        if self.speech_encoder is None:
            raise RuntimeError("voice cloning modules not loaded (voice_cloning=False)")
        audio = self._load_reference(audio, sample_rate)
        with torch.no_grad():
            style = self.generator.encode_voice_style(
                audio[None].to(self.device), speech_encoder=self.speech_encoder,
                sample_rate=self.sample_rate, ttl_single_crop=single_crop,
            )
        style = Style(ttl_enc=style.ttl_enc.cpu(), dur_prd=style.dur_prd.cpu())
        if refine_steps > 0:
            style = self.refine_voice(style, audio, self.sample_rate, steps=refine_steps, lang=lang,
                                      method=refine_method, verbose=verbose)
        return style

    def refine_voice(
        self,
        voice: str | os.PathLike | Style,
        audio: str | os.PathLike | torch.Tensor,
        sample_rate: int | None = None,
        steps: int = 150,
        lang: str = "en",
        method: str = "guided",
        **kwargs,
    ) -> Style:
        """Fit a voice style to a reference recording by gradient descent.

        Starts from ``voice`` (usually the output of :meth:`clone_voice`) so that
        speech synthesized with it matches the reference's speaker features
        (x-vector, WavLM timbre and texture, pitch), while a content term keeps
        the words intelligible.  ``method="guided"`` (default) moves the style
        only within the span of the preset voices plus a shift shared by all
        tokens, keeping the starting style's per-token detail; ``"tokens"``
        optimizes all style tokens freely.
        Further options are passed to :meth:`open_supertonic_tts.refine.VoiceRefiner.refine`.
        """
        from open_supertonic_tts.refine import VoiceRefiner

        if getattr(self, "_refiner", None) is None:
            self.__dict__["_refiner"] = VoiceRefiner(self)   # not a registered submodule
        audio = self._load_reference(audio, sample_rate)
        with torch.enable_grad():
            return self._refiner.refine(self.load_voice(voice), audio, self.sample_rate,
                                        steps=steps, lang=lang, method=method, **kwargs)

    # --------------------------------------------------------------- synthesis
    @torch.no_grad()
    def synthesize(
        self,
        text: str,
        voice: str | os.PathLike | Style = "F1",
        lang: str = "en",
        n_steps: int = 10,
        speed: float = 1.0,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Synthesize ``text`` (language ``en``, ``ko``, ``es``, ``pt`` or ``fr``).

        Returns a mono waveform ``(T,)`` at 44.1 kHz on the CPU.  ``n_steps`` is
        the number of flow-matching steps (2 is fast, 10 is higher quality);
        ``speed`` > 1 speaks faster.
        """
        style = self.load_voice(voice)
        dev = self.device
        txt_ids, txt_msk = self.vectorizer.tokenize([text], lang_seq=lang)
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        audio, _ = self.generator.predict(
            txt_ids=txt_ids.to(dev), txt_msk=txt_msk.to(dev),
            ttl_enc_stl_emb=style.ttl_enc.to(dev), dur_prd_stl_emb=style.dur_prd.to(dev),
            n_steps=n_steps, speed=speed, speech_decoder=self.vocoder, noise_generator=gen,
        )
        return audio.reshape(-1).float().clamp(-1.0, 1.0).cpu()

    def save_wav(self, audio: torch.Tensor, path: str | os.PathLike) -> None:
        """Write a waveform returned by :meth:`synthesize` to ``path``."""
        import torchaudio

        torchaudio.save(str(path), audio.reshape(1, -1).cpu(), self.sample_rate)
