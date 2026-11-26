from hashlib import sha256
from pathlib import Path

import librosa
import torch

from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechPreprocessor

from open_supertonic_tts.audio.trim import trim_silence
from open_supertonic_tts.audio.vad import SileroVoiceActivityDetector


def cache_norm_audio(
    audio_path: str | Path,
    cache_dir: str | Path,
    detector: SileroVoiceActivityDetector,
    sample_rate: int = 44100,
    silence_threshold: float = 0.2,
    silence_samples_per_chunk: int = 480,
    silence_keep_chunks_before: int = 2,
    silence_keep_chunks_after: int = 2,
    n_fft: int = 2048,
    win_length: int = 2048,
    hop_length: int = 512,
    ignore_cache: bool = False,
) -> tuple[Path, Path]:
    audio_path = Path(audio_path).absolute()
    cache_dir = Path(cache_dir)

    # Cache id is the SHA256 of the full audio path
    audio_cache_id = sha256(str(audio_path).encode()).hexdigest()

    audio_norm_path = cache_dir / f"{audio_cache_id}.pt"
    audio_spec_path = cache_dir / f"{audio_cache_id}.spec.pt"

    # Normalize audio
    audio_norm_tensor: torch.Tensor | None = None
    if ignore_cache or (not audio_norm_path.exists()):
        # Trim silence first.
        #
        # The VAD model works on 16khz, so we determine the portion of audio
        # to keep and then just load that with librosa.
        vad_sample_rate = 16000
        audio_16khz, _sr = librosa.load(path=audio_path, sr=vad_sample_rate)

        offset_sec, duration_sec = trim_silence(
            audio_16khz,
            detector,
            threshold=silence_threshold,
            samples_per_chunk=silence_samples_per_chunk,
            sample_rate=vad_sample_rate,
            keep_chunks_before=silence_keep_chunks_before,
            keep_chunks_after=silence_keep_chunks_after,
        )

        # NOTE: audio is already in [-1, 1] coming from librosa
        audio_norm_array, _sr = librosa.load(
            path=audio_path,
            sr=sample_rate,
            offset=offset_sec,
            duration=duration_sec,
        )

        # RMS-normalize to -20 dBFS (linear RMS ≈ 0.1) so that low-volume
        # recordings contribute equally to training rather than being swamped
        # by louder samples. Clamp to [-1, 1] after scaling to prevent clipping
        # on already-loud utterances that are slightly above the target RMS.
        audio_norm_tensor = torch.Tensor(audio_norm_array).unsqueeze(0)
        rms = audio_norm_tensor.pow(2).mean().sqrt()
        if rms > 1e-8:
            audio_norm_tensor = (audio_norm_tensor * (0.1 / rms)).clamp(-1.0, 1.0)

        # Save to cache directory
        torch.save(audio_norm_tensor, audio_norm_path)

    # Compute spectrogram
    if ignore_cache or (not audio_spec_path.exists()):
        if audio_norm_tensor is None:
            # Load pre-cached normalized audio
            audio_norm_tensor = torch.load(audio_norm_path)

        preprocessor = SpeechPreprocessor(
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            sample_rate=sample_rate,
        )
        audio_spec_tensor = preprocessor(audio_norm_tensor).squeeze(0)
        torch.save(audio_spec_tensor, audio_spec_path)

    return audio_norm_path, audio_spec_path
