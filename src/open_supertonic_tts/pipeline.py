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
        backend: str = "pt",
        voice_cloning: bool = True,
        device: str | torch.device = "cpu",
        revision: str | None = None,
        token: str | None = None,
    ) -> OpenSupertonicTTS:
        """Load from the Hugging Face Hub or a local directory.

        Parameters
        ----------
        repo_id:
            Hub repository or local directory.  Defaults to
            ``fdemelo/open-supertonic2-pytorch`` for ``backend="pt"`` and
            ``Supertone/supertonic-2`` for ``backend="onnx"``.  A local directory
            may hold the files directly or in ``pt/`` / ``onnx/`` sub-folders,
            with ``voice_styles/`` and ``unicode_indexer.json`` alongside.
        backend:
            ``"pt"`` — pickled PyTorch modules; ``"onnx"`` — official ONNX graphs,
            whose weights are loaded into the PyTorch modules.
        voice_cloning:
            Also load the speech encoder and the TTL / DP style encoders
            (always from the PyTorch release; there is no ONNX version).
        device:
            Device to move the modules to.
        """
        if backend not in ("pt", "onnx"):
            raise ValueError(f"backend must be 'pt' or 'onnx', got {backend!r}")
        if repo_id is not None and Path(repo_id).is_dir():
            return cls.from_dir(repo_id, backend=backend, voice_cloning=voice_cloning, device=device)

        if backend == "pt":
            repo = str(repo_id or hub.PT_REPO)
            weights = hub.download_pt_models(repo, revision, token, voice_cloning=voice_cloning)
            cloning_dir = weights if voice_cloning else None
        else:
            repo = str(repo_id or hub.SUPERTONE_REPO)
            weights = hub.download_onnx_models(repo, revision, token)
            cloning_dir = hub.download_voice_cloning_models() if voice_cloning else None
        return cls._build(
            backend, weights, cloning_dir,
            voices_dir=hub.download_voice_styles(),
            indexer_path=hub.download_unicode_indexer(),
            device=device,
        )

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

    @torch.no_grad()
    def clone_voice(
        self,
        audio: str | os.PathLike | torch.Tensor,
        sample_rate: int | None = None,
        single_crop: bool = False,
    ) -> Style:
        """Compute a voice style from a reference recording.

        ``audio`` is a file path (any format torchaudio reads) or a waveform
        tensor ``(T,)`` / ``(channels, T)`` at ``sample_rate``.  A few seconds of
        clean speech work best; references longer than 9 s are split into
        chunks whose TTL styles are averaged (``single_crop=True`` uses only the
        first 9 s).  Save the result with ``style.save(path)``.
        """
        if self.speech_encoder is None:
            raise RuntimeError("voice cloning modules not loaded (voice_cloning=False)")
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
        style = self.generator.encode_voice_style(
            audio[None].to(self.device), speech_encoder=self.speech_encoder,
            sample_rate=self.sample_rate, ttl_single_crop=single_crop,
        )
        return Style(ttl_enc=style.ttl_enc.cpu(), dur_prd=style.dur_prd.cpu())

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
