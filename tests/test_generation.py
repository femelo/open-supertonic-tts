#!/usr/bin/env python3
import sys
import os

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_BASE_DIR, "src"))

from supertonic_tts.models.modules.text_vectorizer import TextVectorizer
from supertonic_tts.models.speech_generator import SpeechGenerator
from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechDecoder
import torchaudio

generator = SpeechGenerator.from_config(f"{_BASE_DIR}/assets/onnx/tts.json")
generator.load_from_onnx(f"{_BASE_DIR}/assets/onnx/")
generator.load_style(f"{_BASE_DIR}/assets/voice_styles_translated/F1.json")

vectorizer = TextVectorizer()

decoder = SpeechDecoder()
decoder.load_from_onnx(f"{_BASE_DIR}/assets/onnx/")

txt, txt_mask = vectorizer.process(["Hello my friend, how are you?"])

audio, duration = generator.predict(
    txt,
    txt_mask=txt_mask,
    n_steps=10,
    speed=1.05,
    speech_decoder=decoder,
)

# Save to file
torchaudio.save("test.wav", audio, sample_rate=44100)
