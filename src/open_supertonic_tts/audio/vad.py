from __future__ import annotations
import typing
from pathlib import Path

import numpy as np
import onnxruntime


_DIR = Path(__file__).parent
_DEFAULT_VAD_ONNX = _DIR / "model" / "silero_vad.onnx"


class SileroVoiceActivityDetector:
    """Detects speech/silence using Silero VAD.

    https://github.com/snakers4/silero-vad
    """

    def __init__(self: SileroVoiceActivityDetector, onnx_path: typing.Union[str, Path]) -> None:
        onnx_path = str(onnx_path)

        sess_options = onnxruntime.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(onnx_path, sess_options=sess_options)

        self._h = np.zeros((2, 1, 64)).astype("float32")
        self._c = np.zeros((2, 1, 64)).astype("float32")

    @staticmethod
    def load(onnx_path: typing.Union[str, Path] = _DEFAULT_VAD_ONNX) -> SileroVoiceActivityDetector:
        """Reload the ONNX model from disk."""
        return SileroVoiceActivityDetector(onnx_path)

    def __call__(self: SileroVoiceActivityDetector, audio_array: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """Return probability of speech in audio [0-1].

        Audio must be 16Khz 16-bit mono PCM.
        """
        if len(audio_array.shape) == 1:
            # Add batch dimension
            audio_array = np.expand_dims(audio_array, 0)

        if len(audio_array.shape) > 2:
            raise ValueError(
                f"Too many dimensions for input audio chunk {audio_array.shape}"
            )

        if len(audio_array.shape) > 0 and audio_array.shape[0] > 1:
            raise ValueError("Onnx model does not support batching")

        if sample_rate != 16000:
            raise ValueError("Only 16Khz audio is supported")

        ort_inputs = {
            "input": audio_array.astype(np.float32),
            "h0": self._h,
            "c0": self._c,
        }
        ort_outs = self.session.run(None, ort_inputs)
        out, self._h, self._c = ort_outs

        # Ensure 'out' is a numpy array before calling squeeze
        out = np.array(out)
        out = out.squeeze(2)[:, 1]  # make output type match JIT analog

        return out
