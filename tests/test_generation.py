#!/usr/bin/env python3
import sys
import os
import torchaudio

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_BASE_DIR, "src"))

from supertonic_tts.models.modules.text_vectorizer import TextVectorizer  # noqa
from supertonic_tts.models.speech_generator import SpeechGenerator  # noqa
from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import (  # noqa
    SpeechDecoder,
)


generator = SpeechGenerator()
generator.load_from_onnx(f"{_BASE_DIR}/assets/onnx/")
generator.load_style(f"{_BASE_DIR}/assets/voice_styles_translated/F1.json")

vectorizer = TextVectorizer()

decoder = SpeechDecoder.load_from_onnx(f"{_BASE_DIR}/assets/onnx/vocoder.onnx")

txt_ids, txt_msk = vectorizer.process(["Hello my friend, how are you?"])

audio, duration = generator.predict(
    txt_ids,
    txt_msk=txt_msk,
    n_steps=5,
    speed=1.05,
    speech_decoder=decoder,
)

# Save to file
torchaudio.save("test.wav", audio, sample_rate=44100)
