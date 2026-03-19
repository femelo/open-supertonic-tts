# supertonic-tts

Unofficial PyTorch implementation of **SupertonicTTS** — a lightning-fast, multilingual text-to-speech system with on-device ONNX inference and a full training pipeline.

<p align="center">
  <a href="https://huggingface.co/Supertone/supertonic-2"><img src="https://img.shields.io/badge/🤗_Model-Supertone%2Fsupertonic--2-yellow?style=flat-square" alt="Model"></a>
  <a href="https://huggingface.co/spaces/Supertone/supertonic-2"><img src="https://img.shields.io/badge/🤗_Demo-Hugging_Face-orange?style=flat-square" alt="Demo"></a>
  <img src="https://img.shields.io/badge/Python-3.11+-blue?style=flat-square&logo=python" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/License-Apache_2.0-green?style=flat-square" alt="Apache 2.0">
</p>

---

## Highlights

- **167× faster than real-time** on RTX 4090 (2-step inference, 44 100 Hz output)
- **66 M parameters** — runs on CPU, GPU, and WebGPU via ONNX Runtime
- **Multilingual** — English, Korean, Spanish, Portuguese, French (extensible)
- **Voice cloning** — swap speaker style from a single reference utterance
- **Flow-matching latent diffusion** with classifier-free guidance
- **Full training pipeline** — preprocess → train autoencoder → train generator

---

## Architecture overview

```
Text  ──► TextEncoder ──────────────────────────────┐
                                                     ▼
Audio ──► SpeechEncoder ──► TemporalLatentCompressor ──► VectorFieldEstimator ──► Latent
                  │                                                                   │
                  └──► StyleEncoder ──► DurationPredictor                             │
                                                                                      ▼
                                                                             SpeechDecoder ──► Waveform
```

| Component | Role |
|---|---|
| `SpeechEncoder` | Mel spectrogram → compressed latent `(B, 24, T)` |
| `TemporalLatentCompressor` | `(B, 24, T)` → `(B, 144, T/6)` |
| `TTLStyleEncoder` / `DPStyleEncoder` | Latent → fixed-size style token sequence |
| `TTLTextEncoder` | Tokenized text → contextual text embeddings |
| `DurationPredictor` | Predicts per-phoneme durations conditioned on style |
| `VectorFieldEstimator` | Flow-matching velocity field (text + style → latent) |
| `SpeechDecoder` | Compressed latent → 44 100 Hz waveform (frozen ONNX in inference) |

---

## Installation

```bash
git clone https://github.com/your-org/supertonic-tts
cd supertonic-tts
pip install -e .
```

**Requirements:** Python ≥ 3.11, PyTorch, ONNX Runtime, `huggingface_hub`, `lightning ≥ 2.4`.

---

## Inference

### Quick start — download models and synthesize speech

```python
from supertonic_tts.utils.hub import load_generator_from_hub, download_voice_style

# Download ONNX weights from Hugging Face (cached after first run)
generator = load_generator_from_hub()          # SpeechGenerator with ONNX sub-modules
generator.eval()

# Load a bundled voice style (F1–F5, M1–M5)
style_path = download_voice_style("F1")        # downloads from HF Hub if needed
generator.load_style(style_path)

# Synthesise
from supertonic_tts.models.modules.text_vectorizer import TextVectorizer
import torch

vectorizer = TextVectorizer()
txt_ids = vectorizer.tokenize_str("Hello, world!", lang="en").unsqueeze(0)  # (1, T)

audio, duration = generator.predict(txt_ids, n_steps=2)   # (1, 1, N_samples)
```

### Adjusting speed and quality

```python
# Slower speech
audio, duration = generator.predict(txt_ids, speed=0.8, n_steps=2)

# Higher quality (more flow-matching steps, slightly slower)
audio, duration = generator.predict(txt_ids, n_steps=10)
```

### Saving audio

```python
import torchaudio
torchaudio.save("output.wav", audio.squeeze(0).cpu(), sample_rate=44100)
```

### Custom voice style from a reference recording

```python
import torchaudio
from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechEncoder

# Load a reference clip at 44100 Hz
wav, sr = torchaudio.load("reference.wav")
if sr != 44100:
    wav = torchaudio.functional.resample(wav, sr, 44100)

# Encode to latent (requires a trained / ONNX encoder)
encoder = SpeechEncoder.load("encoder.pt")
with torch.no_grad():
    latent = encoder.encode(wav.unsqueeze(0))          # (1, 24, T)

# Extract and save the voice style
generator.export_voice_style(latent, "my_voice.json", source_file="reference.wav")

# Use it
generator.load_style("my_voice.json")
audio, _ = generator.predict(txt_ids)
```

### Hub utilities

```python
from supertonic_tts.utils.hub import (
    download_onnx_models,     # all *.onnx → returns local directory Path
    download_voice_styles,    # all voice_styles/*.json → returns directory Path
    download_voice_style,     # single style by name → returns file Path
    load_generator_from_hub,  # download + instantiate SpeechGenerator in one call
)

# Private or custom repo
generator = load_generator_from_hub(
    repo_id="my-org/my-supertonic-fork",
    token="hf_...",
)
```

---

## Training

The training pipeline has two stages:

1. **Autoencoder** — train `SpeechEncoder` + `SpeechDecoder` end-to-end (or fine-tune the encoder against a frozen decoder)
2. **Generator** — train `TextToLatentWrapper` + `DurationPredictor` with the autoencoder frozen

### Stage 1 — Preprocess audio datasets

```bash
# Single dataset (LJSpeech layout)
supertonic-preprocess \
    --input-dir  /data/ljspeech \
    --output-dir /data/processed/ljspeech/44100 \
    --language   en \
    --sample-rate 44100 \
    --dataset-format ljspeech \
    --max-workers 8

# Audio-only multi-speaker dataset
supertonic-preprocess \
    --input-dir  /data/vctk/wav48 \
    --output-dir /data/processed/vctk/44100 \
    --language   en \
    --sample-rate 44100 \
    --dataset-format audio \
    --max-workers 8
```

The preprocessor outputs `dataset.jsonl` — one JSON object per utterance with cached normalised audio (`.pt`) and mel spectrogram (`.spec.pt`) paths.

#### Bulk download and preprocess 34 public multilingual datasets

```bash
python scripts/prepare_encoder_data.py \
    --data-dir  ~/data/encoder \
    --max-workers 16

# Process a subset only
python scripts/prepare_encoder_data.py \
    --data-dir ~/data/encoder \
    --datasets libriTTS vctk slr83 slr86 slr65
```

The script downloads AISHELL-3, Att-HACK, DAPS, EARS, Hi-Fi TTS, JSUT, LibriTTS, PTDB-TUG, RAVDESS, VCTK, and 24 OpenSLR multilingual corpora, then produces a single merged `dataset.jsonl` ready for training.

### Stage 2 — Train the autoencoder

```bash
supertonic-train-autoencoder \
    --dataset        /data/processed/libriTTS/44100/dataset.jsonl \
    --output-dir     ./runs/autoencoder \
    --batch-size     16 \
    --max-epochs     500 \
    --gpus           1 \
    --precision      bf16-mixed \
    --c-mel          45.0 \
    --c-gen          1.0 \
    --c-dsc          1.0 \
    --c-slm          1.0
```

#### Fine-tune the encoder against a frozen ONNX decoder

Useful when you have a pre-trained decoder and want to train only the encoder (e.g. to add a new language or speaker domain):

```bash
supertonic-train-autoencoder \
    --dataset        ~/data/encoder/dataset.jsonl \
    --output-dir     ./runs/encoder_finetune \
    --decoder-onnx   /path/to/vocoder.onnx \
    --freeze-decoder \
    --c-slm          0.0 \
    --batch-size     16 \
    --max-epochs     300 \
    --precision      bf16-mixed \
    --wandb-project  supertonic-encoder
```

#### Key training arguments

| Argument | Default | Description |
|---|---|---|
| `--batch-size` | 8 | Utterances per GPU step |
| `--max-spect-length` | — | Crop spectrograms to T frames (saves VRAM) |
| `--segment-size` | 8192 | Minimum audio segment in samples |
| `--decoder-onnx` | — | Load decoder weights from ONNX |
| `--freeze-decoder` | off | Freeze decoder, train encoder only |
| `--c-mel` | 45.0 | Mel spectrogram reconstruction loss weight |
| `--c-gen` | 1.0 | Generator adversarial loss weight |
| `--c-dsc` | 1.0 | Discriminator loss weight |
| `--c-slm` | 1.0 | WavLM perceptual loss weight (set 0 to disable) |
| `--precision` | 16-mixed | `32`, `16-mixed`, or `bf16-mixed` |
| `--wandb-project` | — | Enable Weights & Biases logging |

### Stage 3 — Train the generator (TTS)

```bash
python -m supertonic_tts.train_supertonic \
    --dataset   /data/processed/my_tts_dataset/44100/dataset.jsonl \
    --output-dir ./runs/generator
```

---

## Project layout

```
src/supertonic_tts/
├── models/
│   ├── speech_generator.py          # Top-level inference + training model
│   └── modules/
│       ├── speech_autoencoding/     # SpeechEncoder, SpeechDecoder
│       ├── text_to_latent_encoding/ # VectorFieldEstimator, BatchExpander, …
│       ├── duration/                # DurationPredictor
│       └── components.py            # Shared attention / ConvNeXt blocks
├── audio/                           # VAD, silence trimming, spectrogram cache
├── data/dataset.py                  # UtteranceDataset, collation
├── utils/
│   ├── hub.py                       # HuggingFace Hub download helpers
│   └── style.py                     # Voice style load / save
├── preprocess.py                    # supertonic-preprocess CLI
├── train_autoencoder.py             # supertonic-train-autoencoder CLI
└── train_supertonic.py              # Generator training CLI

assets/voice_styles/                 # Bundled voice styles (F1–F5, M1–M5)
scripts/
└── prepare_encoder_data.py          # Bulk dataset download + preprocess
```

---

## Voice styles

Ten bundled styles are included under `assets/voice_styles/` and mirrored on the [Hugging Face repo](https://huggingface.co/Supertone/supertonic-2/tree/main/voice_styles):

| ID | Gender |
|---|---|
| F1 – F5 | Female |
| M1 – M5 | Male |

Style files are plain JSON containing style token embeddings for both the latent encoder and the duration predictor. You can create your own with `SpeechGenerator.export_voice_style()`.

---

## Performance

Evaluated at 2-step inference, 44 100 Hz output:

| System | Short (59 chars) | Mid (152 chars) | Long (266 chars) |
|---|---|---|---|
| **Supertonic** (RTX 4090) | 2615 chars/s | 6548 chars/s | 12164 chars/s |
| **Supertonic** (M4 Pro CPU) | 912 chars/s | 1048 chars/s | 1263 chars/s |
| **Supertonic** (M4 Pro WebGPU) | 996 chars/s | 1801 chars/s | 2509 chars/s |
| ElevenLabs Flash v2.5 (API) | 144 | 209 | 287 |
| OpenAI TTS-1 (API) | 37 | 55 | 82 |
| Kokoro (open) | 104 | 107 | 117 |

<details>
<summary>Real-time factor (lower is better)</summary>

| System | Short | Mid | Long |
|---|---|---|---|
| **Supertonic** (RTX 4090) | 0.005 | 0.002 | 0.001 |
| **Supertonic** (M4 Pro CPU) | 0.015 | 0.013 | 0.012 |
| ElevenLabs Flash v2.5 | 0.133 | 0.077 | 0.057 |
| OpenAI TTS-1 | 0.471 | 0.302 | 0.201 |
| Kokoro | 0.144 | 0.124 | 0.126 |

</details>

---

## License

This project is released under the **Apache 2.0 License** — see [LICENSE](LICENSE) for details.

The pretrained ONNX weights hosted on Hugging Face (`Supertone/supertonic-2`) are released under the **OpenRAIL-M License**.
