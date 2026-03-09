#!/usr/bin/env python3
from supertonic_tts.models.modules.text_vectorizer import TextVectorizer
from supertonic_tts.models.speech_generator import SpeechGenerator
from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechDecoder
import torchaudio

generator = SpeechGenerator.from_config("../assets/onnx/tts.json")
generator.load_from_onnx("../assets/onnx/")
generator.load_style("../assets/voice_styles_translated/F1.json")

vectorizer = TextVectorizer()

decoder = SpeechDecoder()
decoder.load_from_onnx("../assets/onnx/")

txt, txt_mask = vectorizer.process(["Hello my friend"])

audio, duration = generator.predict(
    txt,
    txt_mask=txt_mask,
    n_steps=10,
    speed=1.05,
    speech_decoder=decoder,
)

# Save to file
torchaudio.save("test.wav", audio, sample_rate=44100)
