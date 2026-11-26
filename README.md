# Open Supertonic TTS

An open PyTorch reimplementation of **SupertonicTTS** ([Supertone's Supertonic 2](https://huggingface.co/Supertone/supertonic-2)):
fast multilingual text-to-speech with **inference** from either the official ONNX weights or PyTorch weights, the full
**training pipeline**, and **zero-shot voice cloning**.

<p align="center">
  <a href="https://huggingface.co/fdemelo/open-supertonic2-pytorch"><img src="https://img.shields.io/badge/🤗_Weights-open--supertonic2--pytorch-yellow?style=flat-square" alt="Weights"></a>
  <a href="https://arxiv.org/abs/2503.23108"><img src="https://img.shields.io/badge/arXiv-2503.23108-b31b1b?style=flat-square" alt="Paper"></a>
  <img src="https://img.shields.io/badge/Python-3.11+-blue?style=flat-square&logo=python" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Code-Apache_2.0-green?style=flat-square" alt="Apache 2.0">
</p>

> **Unofficial.** Not affiliated with or endorsed by Supertone Inc.
> Supertone released Supertonic 2 only as ONNX graphs, without training code. This code is an independent
> reimplementation based on my reading of the SupertonicTTS paper
> ([Kim et al., arXiv:2503.23108](https://arxiv.org/abs/2503.23108)) and on the structure of the released graphs, so
> **it may not be exactly the same model or training procedure as Supertone's.**
>
> - **Inference:** the released weights load into these modules and reproduce the official ONNX outputs.
> - **Training:** losses, schedules and data handling follow my understanding of the paper and are not guaranteed to
>   reproduce Supertone's results.

## About this code

1. **Authorship.** I wrote this code almost entirely by hand, following my own interpretation of the SupertonicTTS paper
   ([Kim et al., arXiv:2503.23108](https://arxiv.org/abs/2503.23108)). Claude Code agents were used for debugging,
   for documentation, and for mapping the public Supertonic weights onto the model as written here.
2. **Training data and fidelity.** The modules Supertone did not publish (the speech encoder and the two style
   encoders) were trained on two kinds of data:
   - the public datasets the paper lists for training the speech autoencoder (Table 9, p. 22);
   - synthetic data from the public Supertonic model, generated with its published voice styles (M1–M5, F1–F5).

   The models produced by this repository's recipes are therefore only approximations of Supertone's actual model.
3. **Training strategy.** I devised the training strategy and the order of the stages by hand. Claude Code agents were used
   to align the speech latents with the latent space the official model expects, and to devise a robust method for
   training the style encoders.

[TRAINING.md](TRAINING.md#training-procedure-of-the-released-modules) describes the training procedure of the released modules step by step.

## Contents

- [About this code](#about-this-code) · [Highlights](#highlights) · [Installation](#installation) · [Quick start](#quick-start)
- [Inference](#inference): [PyTorch or ONNX weights](#pytorch-or-onnx-weights), [options](#synthesis-options), [lower-level API](#lower-level-api)
- [Voice cloning](#voice-cloning)
- [Architecture](#architecture)
- [Training](#training) (details in [TRAINING.md](TRAINING.md))
- [Repository layout](#repository-layout) · [License](#license) · [Citation](#citation)

## Highlights

- **Fast:** about 66 M parameters. The duration is predicted for the whole utterance, followed by a few flow-matching
  steps in a compressed latent space and a convolutional vocoder at 44.1 kHz.
- **Multilingual:** English, Korean, Spanish, Portuguese and French, from raw characters (no G2P).
- **Two weight sources:** the official ONNX graphs, or the [PyTorch release](https://huggingface.co/fdemelo/open-supertonic2-pytorch).
  Both load into the same PyTorch modules and give identical audio.
- **Voice cloning:** a speech encoder plus TTL and DP style encoders compute a voice style from a few seconds
  of any speaker. The official release ships only ten preset voices. The style JSON files work with the official
  ONNX runtime too.
- **Full training code:** speech autoencoder, text-to-latent model, duration predictor, and the voice-cloning encoders.

## Installation

```bash
git clone https://github.com/femelo/open-supertonic-tts
cd open-supertonic-tts
pip install -e .            # add ".[eval]" for the evaluation tools (jiwer)
```

Requires Python ≥ 3.11 and PyTorch with torchaudio. Weights are downloaded from the Hugging Face Hub on first use and
cached (`~/.cache/huggingface`).

## Quick start

```python
from open_supertonic_tts import OpenSupertonicTTS

# Downloads fdemelo/open-supertonic2-pytorch from the Hugging Face Hub on first use, then loads from the cache
tts = OpenSupertonicTTS.from_pretrained("fdemelo/open-supertonic2-pytorch", device="cuda")   # or "cpu"
wav = tts.synthesize("Hello! This is Supertonic, running in PyTorch.", voice="F1")
tts.save_wav(wav, "hello.wav")

voice = tts.clone_voice("speaker.wav")                      # a few seconds of clean speech
tts.save_wav(tts.synthesize("And now in your voice.", voice=voice), "cloned.wav")
voice.save("speaker.json")                                  # reuse later: voice="speaker.json"
```

From the command line:

```bash
supertonic-tts synthesize "Hello there!" --voice F1 -o hello.wav
supertonic-tts clone speaker.wav -o speaker.json
supertonic-tts synthesize "Bonjour à tous !" --lang fr --voice speaker.json -o bonjour.wav
supertonic-tts synthesize "Hello there!" --reference speaker.wav -o cloned.wav   # clone on the fly
supertonic-tts voices                                                            # F1 … M5
```

## Inference

### PyTorch or ONNX weights

`from_pretrained` takes a Hugging Face repository id or a local directory. A repository is downloaded with
`huggingface_hub` and cached, and the weight format is detected from its files:

```python
tts = OpenSupertonicTTS.from_pretrained("fdemelo/open-supertonic2-pytorch")  # PyTorch weights (also the default)
tts = OpenSupertonicTTS.from_pretrained("Supertone/supertonic-2")            # official ONNX, loaded into PyTorch
tts = OpenSupertonicTTS.from_pretrained(backend="onnx")                     # same as the line above
tts = OpenSupertonicTTS.from_pretrained("path/to/dir")    # local directory, Hub layout (pt/ or onnx/, voice_styles/)
tts = OpenSupertonicTTS.from_pretrained(voice_cloning=False)  # skip the speech and style encoders

# Options passed to huggingface_hub: a revision, a token for private repositories, the cache location, offline use
tts = OpenSupertonicTTS.from_pretrained("fdemelo/open-supertonic2-pytorch", revision="main",
                                        cache_dir="models", local_files_only=True)
```

| | `backend="pt"` | `backend="onnx"` |
|---|---|---|
| Default repository | [`fdemelo/open-supertonic2-pytorch`](https://huggingface.co/fdemelo/open-supertonic2-pytorch) | [`Supertone/supertonic-2`](https://huggingface.co/Supertone/supertonic-2) |
| Text encoder, flow model, duration predictor, vocoder | `pt/*.pt` (pickled modules) | `onnx/*.onnx`, weights copied into PyTorch modules (needs `onnx`) |
| Speech encoder and style encoders (voice cloning) | `pt/*.pt` | fetched from the PyTorch repository |

Both backends produce bit-identical audio for the same seed. The `.pt` files are pickled `nn.Module`s and are loaded
with `torch.load(..., weights_only=False)`, so only load them from sources you trust. The ONNX backend reads only
tensors. Files pickled under the package's former name, `supertonic_tts`, still load once `open_supertonic_tts` is
imported.

### Synthesis options

```python
wav = tts.synthesize(
    "¿Qué tal? Esto es una prueba.",
    voice="M3",        # preset name, path to a voice-style JSON, or a Style object
    lang="es",         # en, ko, es, pt, fr
    n_steps=10,        # flow-matching steps: 2 = fastest, 10 = higher quality
    speed=1.1,         # > 1 speaks faster
    seed=0,            # reproducible sampling
)                      # → mono float tensor (T,), 44.1 kHz
```

### Lower-level API

`OpenSupertonicTTS` wraps the following modules:

```python
from open_supertonic_tts.models.speech_generator import SpeechGenerator
from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechDecoder
from open_supertonic_tts.models.modules.text_vectorizer import TextVectorizer
from open_supertonic_tts.utils.style import Style
from open_supertonic_tts.utils import hub

onnx_dir = hub.download_onnx_models()                  # or: pt_dir = hub.download_pt_models()
gen = SpeechGenerator(); gen.load_from_onnx(str(onnx_dir)); gen.eval()   # gen.load_from_pt(str(pt_dir))
vocoder = SpeechDecoder.load_from_onnx(str(onnx_dir / "vocoder.onnx"))  # SpeechDecoder.load(pt_dir / "vocoder.pt")
style = Style.load(hub.download_voice_style("F2"))

ids, msk = TextVectorizer().tokenize(["Lower-level API."], lang_seq="en")
audio, duration = gen.predict(txt_ids=ids, txt_msk=msk, ttl_enc_stl_emb=style.ttl_enc,
                              dur_prd_stl_emb=style.dur_prd, n_steps=10, speech_decoder=vocoder)
```

## Voice cloning

Supertone did not release the components that turn a recording into a voice style. They were trained here:

```
reference audio ─► log-mel ─► speech encoder ─► latents ─┬─► TTL style encoder ─► style_ttl (50×256) ─► text-to-latent
 (RMS-normalized,             (24 ch/frame)  (144 ch,    │
  44.1 kHz)                                   ~14 Hz)    └─► DP style encoder ──► style_dp  (8×16)  ─► duration predictor
```

```python
voice = tts.clone_voice("speaker.wav")        # file (any format/rate) or tensor + sample_rate
voice = tts.clone_voice(wave, sample_rate=16000)
voice.save("speaker.json")                    # same format as the presets in voice_styles/
```

- **References:** about 3–10 s of clean speech from one speaker works best. Longer references are split into chunks of
  at most 9 s, and the TTL styles of the chunks are averaged (`single_crop=True` uses only the first 9 s). The DP style
  (speaking rate) uses the whole reference.
- **Robustness:** the encoders were trained with references degraded by reverb, EQ, band limits, noise, codecs and
  clipping. Old archival recordings remain a weak spot.
- **Quality:** on held-out speakers, speaker similarity is higher than the best preset voice, with about 1 % WER. See
  the [model card](https://huggingface.co/fdemelo/open-supertonic2-pytorch) for results and limitations.
- **Consent:** clone a voice only with the consent of its owner. The model license forbids impersonation and
  undisclosed synthetic speech.

### Voice-cloning examples

Both examples use the released model as published, seed 0 and default settings. In each, the encoders hear one
recording (the reference), and the model reads a different sentence, shown next to the speaker's real recording of it.
Speaker similarity is measured with WavLM-SV against that real recording.

#### VCTK speaker p251 (held out)

Speaker p251 from the [VCTK corpus](https://doi.org/10.7488/ds/2645) (CC BY 4.0) was held out of the style-encoder
training. The sentence is from VCTK's "Please call Stella" passage.

| Reference given to the encoders (real) | Original recording of the sentence (real) | Generated by the released model (synthetic) |
|:---:|:---:|:---:|
| [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/vctk_p251_reference.wav) | [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/vctk_p251_original.wav) | [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/vctk_p251_cloned.wav) |

*"Six spoons of fresh snow peas, five thick slabs of blue cheese, and maybe a snack for her brother Bob."*

- **Similarity:** 0.81 for the generated clip, against 0.63 for the nearest preset voice and 0.95 between two real
  recordings of the speaker. Seeds 0–3 score 0.80–0.83, and all transcribe exactly (Whisper).
- **Chosen as a good case:** p251 is one of the held-out speakers where cloning helps most.

#### LJSpeech (out of domain)

[LJSpeech](https://keithito.com/LJ-Speech-Dataset/) (public domain) is the best-known open TTS voice, and it was not in
this project's training data. The reference is the dataset's first clip, LJ001-0001, chosen without trying others.

| Reference given to the encoders (real) | Original recording of the sentence (real) | Generated by the released model (synthetic) |
|:---:|:---:|:---:|
| [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/ljspeech_reference.wav) | [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/ljspeech_original.wav) | [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/ljspeech_cloned.wav) |

*"For although the Chinese took impressions from wood blocks engraved in relief for centuries before the woodcutters of the Netherlands, by a similar process"*

- **Similarity:** 0.79 for the generated clip, and 0.99 between two real recordings. Seeds 0–3 score 0.79–0.84, and
  all transcribe correctly ("woodblocks" spelled as one word is the only difference).
- **A preset is closer here:** the nearest preset voice, F5, scores 0.91, so for this voice a preset is the better
  choice; see the [model card](https://huggingface.co/fdemelo/open-supertonic2-pytorch#limitations).

```python
tts = OpenSupertonicTTS.from_pretrained("fdemelo/open-supertonic2-pytorch")
voice = tts.clone_voice("samples/vctk_p251_reference.wav")      # or samples/ljspeech_reference.wav
wav = tts.synthesize("Six spoons of fresh snow peas, five thick slabs of blue cheese, "
                     "and maybe a snack for her brother Bob.", voice=voice, lang="en", seed=0)
```

Sources: Yamagishi, Veaux and MacDonald, *CSTR VCTK Corpus (version 0.92)*, University of Edinburgh,
[doi:10.7488/ds/2645](https://doi.org/10.7488/ds/2645), CC BY 4.0 (resampled to 44.1 kHz and loudness-normalized).
Ito and Johnson, *The LJ Speech Dataset* (2017), public domain (clips unchanged, 22.05 kHz).

## Architecture

```
text ─► TextVectorizer ─► TTLTextEncoder ─────────────────┐
                    └──► DurationPredictor ◄─ style_dp     │
                              │ duration                   ▼
                              └────► noise ─► VectorFieldEstimator (flow matching, n steps) ◄─ style_ttl
                                                           │ latents (144 ch, ~14 Hz)
                                                           ▼
                                                  SpeechDecoder (vocoder) ─► 44.1 kHz waveform
```

| Module | File in the PyTorch release | Params | Role |
|---|---|---|---|
| `TTLTextEncoder` | `text_encoder.pt` | 6.8 M | characters + language → text embeddings |
| `VectorFieldEstimator` | `vector_estimator.pt` | 33.1 M | flow-matching velocity field over latents |
| `DurationPredictor` | `duration_predictor.pt` | 0.34 M | utterance duration from text + `style_dp` |
| `SpeechDecoder` | `vocoder.pt` | 25.3 M | latents → waveform |
| `SpeechEncoder` | `speech-encoder.pt` | 21.9 M | log-mel → latents (voice cloning, training) |
| `TTLStyleEncoder` | `ttl-style-encoder.pt` | 3.7 M | latents → `style_ttl` |
| `DPStyleEncoder` | `dp-style-encoder.pt` | 0.17 M | latents → `style_dp` |

**Latent space.**
- **Audio:** RMS-normalized to −20 dBFS, then a 228-bin log-mel with n_fft 2048 and hop 512.
- **Speech encoder:** emits 24 channels per mel frame. `TemporalLatentCompressor` stacks 6 frames into 144-channel
  latents.
- **Normalization:** the text-to-latent model works on latents normalized per channel (μ ≈ 0, σ ≈ 0.25). The
  released speech encoder emits them already normalized, and the vocoder undoes the normalization
  (`x / 0.25 · std + mean`, Supertone's constants) before decoding.

## Training

Training is documented in **[TRAINING.md](TRAINING.md)**: the step-by-step procedure that produced the released
voice-cloning encoders, and the commands for every stage.

| Stage | Trains | Commands |
|---|---|---|
| 0. Data | – | `prepare_encoder_data`, `supertonic-preprocess`, `split_dataset` |
| 1. Speech autoencoder | speech encoder + vocoder (or encoder only) | `supertonic-train-autoencoder` |
| 2. Text-to-speech | text-to-latent model, duration predictor | `supertonic-train-tts --training-mode ttl` / `dp` |
| 3. Voice-cloning encoders | speech encoder alignment, TTL and DP style encoders | `supertonic-generate-golden`, `supertonic-train-encoder-distill`, `supertonic-train-style`, `supertonic-train-style-sampling`, plus the latent and style-set tools |
| 4. Evaluation | – | `supertonic-eval-style`, `eval_dp_style` |

All training code is in the `open_supertonic_tts.training` package. Tools without a `supertonic-*` command run as
`python -m open_supertonic_tts.training.<module>`. Trainer checkpoints become release files with
`supertonic-export CHECKPOINT OUTPUT_DIR`.

## Repository layout

```
src/open_supertonic_tts/
├── pipeline.py                     # OpenSupertonicTTS: from_pretrained, synthesize, clone_voice
├── cli.py                          # supertonic-tts synthesize | clone | voices
├── export.py                       # checkpoint → release .pt files
├── models/
│   ├── speech_generator.py         # SpeechGenerator: text-to-latent + duration predictor, style encoding
│   └── modules/
│       ├── speech_autoencoding/    # SpeechPreprocessor, SpeechEncoder, SpeechDecoder (vocoder)
│       ├── text_to_latent_encoding/# TTLTextEncoder, TTLStyleEncoder, VectorFieldEstimator, BatchExpander, …
│       ├── duration/               # DurationPredictor, DPStyleEncoder
│       ├── text_vectorizer.py      # text normalization + character table
│       ├── losses.py, discriminators.py, speaker_losses.py
│       └── components.py           # ConvNeXt / attention blocks
├── audio/                          # caching, VAD trimming (Silero), channel degradations
├── data/                           # datasets, collation, speaker labels
├── utils/                          # Hub downloads, voice-style JSON
├── lightning.py                    # Lightning modules: autoencoder, TTS
└── training/                       # all training code (see TRAINING.md)
    ├── preprocess.py               # supertonic-preprocess
    ├── prepare_encoder_data.py, split_dataset.py               # stage 0
    ├── train_autoencoder.py        # stage 1
    ├── train_supertonic.py         # stage 2
    ├── generate_golden_dataset.py  # stage 3a
    ├── train_encoder_distill.py    # stage 3b
    ├── precompute_latents.py, precompute_degraded_latents.py,
    │   build_style_eval_set.py, build_style_train_set.py      # stage 3c
    ├── train_style_encoders.py     # stage 3d (distill / ttl / dp)
    ├── train_style_encoder_sampling.py  # stage 3d (released TTL method)
    ├── eval_style.py, eval_dp_style.py, reencode_eval_set.py  # stage 4
    └── reconstruct_validation.py   # autoencoder listening check
scripts/                            # ONNX ⇄ PyTorch conversions
samples/                            # voice-cloning examples (VCTK p251, LJSpeech)
tests/                              # pytest
TRAINING.md                         # training procedure and commands
```

## License

- **Code:** Apache 2.0 ([LICENSE](LICENSE)). `text_vectorizer.py` adapts Supertone's MIT-licensed sample code, and
  the Silero VAD model is MIT-licensed; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Weights:** none are included in this repository.
  - The Supertonic 2 weights ([ONNX](https://huggingface.co/Supertone/supertonic-2),
    [PyTorch](https://huggingface.co/fdemelo/open-supertonic2-pytorch)) and the voice-cloning encoders derived from
    them are under the **BigScience OpenRAIL-M** license. Its use-based restrictions include no impersonation without
    consent and disclosure of machine-generated speech.
  - Some training corpora are non-commercial; see the model card.

## Citation

This is a reimplementation of the SupertonicTTS paper. Please cite it:

```bibtex
@article{kim2025supertonictts,
  title   = {SupertonicTTS: Towards Highly Efficient and Streamlined Text-to-Speech System},
  author  = {Kim, Hyeongju and Yang, Jinhyeok and Yu, Yechan and others},
  journal = {arXiv preprint arXiv:2503.23108},
  year    = {2025}
}
```
