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
   encoders) were trained on three kinds of data:
   - the public datasets the paper lists for training the speech autoencoder (Table 9, p. 22);
   - synthetic data from the public Supertonic model, generated with its published voice styles (M1–M5, F1–F5) and
     with new styles sampled from the region of style space in which the model still speaks clearly;
   - recordings of about 1,200 English speakers from those datasets, each paired with a voice style found for that
     speaker by a search through the frozen model.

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
supertonic-tts clone speaker.wav -o speaker.json                                 # add --refine-steps 150 for a closer voice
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
voice = tts.clone_voice("speaker.wav", refine_steps=150)   # + guided refinement: closer voice, ~45 s on a GPU
voice.save("speaker.json")                    # same format as the presets in voice_styles/
```

```bash
supertonic-tts clone speaker.wav --refine-steps 150 -o speaker.json   # --refine-method tokens: free token fit
```

#### Refinement

The style encoders compute a style in one pass. On 20 VCTK speakers from their training data they average 0.872
speaker similarity to the speaker's real recordings, against 0.761 for the best of the ten preset voices picked for
each speaker. On 229 speakers held out of training the average is 0.875, against 0.794 for the previous release of the
encoders (see the [model card](https://huggingface.co/fdemelo/open-supertonic2-pytorch#evaluation)).

`refine_steps` (or `tts.refine_voice(style, audio)`) starts from the encoders' style and fits it to the reference
([`refine.py`](src/open_supertonic_tts/refine.py)). A few sentences are synthesized differentiably through the frozen
model, and their x-vector (`unispeech-sat-base-plus-sv`), WavLM timbre and texture statistics and pitch
autocorrelation are pulled towards the reference's. None of these needs a transcript of the reference. A content term
keeps the upper WavLM layers close to speech made with the starting style, so the words stay intelligible. Two
methods are available:

- **`refine_method="guided"` (default): guided search.** Only the style's position in the span of the ten preset
  voices (9 numbers) and a shift shared by all 50 tokens (128 numbers) move. The encoders' per-token detail is kept.
  This is the search used to find training styles for real speakers
  ([TRAINING.md](TRAINING.md#v2)), which keeps the voice in the region where the model speaks clearly. Every 25 steps
  a held-out sentence is synthesized. Checkpoints whose content drifts too far are rejected, and the remaining one
  most similar to the reference by WavLM-SV (`wavlm-base-plus-sv`) is returned if it beats the starting style by at
  least 0.01.
- **`refine_method="tokens"`: free token fit.** All 50 × 256 tokens move, with penalties that keep them near the
  presets' manifold and the starting style. Checkpoints are chosen by the x-vector and timbre score.

| 60 held-out speakers (not in any training) | Speaker similarity | WER (Whisper) | Speakers with WER > 10 % | UTMOS | Worse / better than encoders only |
|---|---|---|---|---|---|
| Encoders only | 0.880 | 0.8 % | 0 | 4.42 | – |
| **Encoders + guided refinement, 150 steps** | **0.906** | **0.8 %** (worst 8 %) | **0** | 4.32 | **2 / 27** |
| Encoders + token refinement, 150 steps | 0.909 | 2.3 % (worst 19 %) | 5 | 4.29 | 6 / 33 |

Similarity is WavLM-SV between speech generated for two sentences and two *other* recordings of the speaker. Both
methods gain about as much similarity (the 0.003 between them is within noise), but token refinement often garbles a
word. The guided method uses WavLM-SV to choose among its checkpoints, the same model as the evaluation, though
against the reference recording and not the evaluation recordings. Its selection rule was chosen on the 20 VCTK
speakers below.

| 20 VCTK training speakers, p225–p246 | Speaker similarity | Better than the best preset | WER (Whisper) |
|---|---|---|---|
| Best preset voice for each speaker | 0.761 | – | – |
| Encoders only | 0.872 | 17 / 20 | 0.6 % (worst 5 %) |
| **Encoders + guided refinement** | **0.893** | 17 / 20 | 1.2 % (worst 5 %) |
| Encoders + token refinement | 0.883 | 19 / 20 | 2.8 % (worst 20 %) |
| *Previous encoders, for comparison* | *0.742* | *7 / 20* | *0.0 %* |
| *Previous encoders + token refinement* | *0.844* | *17 / 20* | *2.1 % (worst 17 %)* |

Here similarity is against the speaker's real recording of the generated sentence (mean of 2 seeds). With guided
refinement, LJSpeech, a voice outside the training data, went from 0.89 to 0.94. On the held-out speaker p251 it
found no better style.

Results vary between runs: the optimization is sensitive to small numerical differences. If a refined voice
disappoints, run it again with another `seed` (`tts.refine_voice(style, audio, seed=1)`) and listen to the result.

- **References:** about 3–10 s of clean speech from one speaker works best. Longer references are split into chunks of
  at most 9 s, and the TTL styles of the chunks are averaged (`single_crop=True` uses only the first 9 s). The DP style
  (speaking rate) uses the whole reference.
- **Robustness:** the TTL style encoder was trained with references degraded by EQ, band limits, reverb and noise
  (not codecs or clipping). Degraded references cost it more similarity than they cost the previous encoders, although
  it stays ahead on English. Old archival recordings remain a weak spot.
- **Languages:** the real recordings the encoders were trained on are English. On Spanish and French references they
  do about as well as the previous encoders. On two recordings in a language absent from all training (Kabyle) they
  did clearly worse.
- **Quality:** with the encoders alone, similarity is above that of the best preset voice for most speakers;
  refinement adds about 0.02–0.03 on average and more on some voices. See the
  [model card](https://huggingface.co/fdemelo/open-supertonic2-pytorch) for the full evaluation and limitations.
- **Consent:** clone a voice only with the consent of its owner. The model license forbids impersonation and
  undisclosed synthetic speech.

### Voice-cloning examples

Two speakers from the [VCTK corpus](https://doi.org/10.7488/ds/2645) (CC BY 4.0), with the released models as
published, seed 0 and default settings: the current release (v2) and, for comparison, the previous one (v1). The
encoders hear one recording (the reference); the model then reads a sentence from VCTK's "Please call Stella" passage,
next to the speaker's own recording of it, once with the encoders' style and once after refinement (150 steps).
Similarity is WavLM-SV against that real recording. The [model card](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) plays every clip in the page.

#### p225 (in the training data)

p225, VCTK's first speaker, is one of the speakers the style encoders were trained on (the reference clip itself was
not in the training subset). It was chosen before any results were seen.

| Clip | Model | Similarity to the original | Listen |
|---|:---:|:---:|:---:|
| Reference given to the encoders (real) | – | – | [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/vctk_p225_reference.wav) |
| Original recording of the sentence (real) | – | 0.97 (another real recording) | [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/vctk_p225_original.wav) |
| Generated: encoders only | v1 | 0.58 | [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/vctk_p225_v1_cloned.wav) |
| Generated: encoders + refinement (tokens) | v1 | 0.82 | [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/vctk_p225_v1_refined.wav) |
| **Generated: encoders only** | **v2** | **0.87** | [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/vctk_p225_cloned.wav) |
| **Generated: encoders + guided refinement** | **v2** | **0.95** | [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/vctk_p225_refined.wav) |

*"She can scoop these things into three red bags, and we will go meet her Wednesday at the train station."*

- **v2 encoders only: 0.87**, against 0.58 for v1 and 0.67 for the nearest preset voice. **With guided refinement:
  0.95**, against 0.82 for v1 with its refinement. All clips transcribe exactly (Whisper).

#### p251 (held out)

p251 was held out of the style-encoder training, in v1 and v2.

| Clip | Model | Similarity to the original | Listen |
|---|:---:|:---:|:---:|
| Reference given to the encoders (real) | – | – | [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/vctk_p251_reference.wav) |
| Original recording of the sentence (real) | – | 0.95 (another real recording) | [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/vctk_p251_original.wav) |
| Generated: encoders only | v1 | 0.82 | [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/vctk_p251_v1_cloned.wav) |
| Generated: encoders + refinement (tokens) | v1 | 0.74 | [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/vctk_p251_v1_refined.wav) |
| **Generated: encoders only** | **v2** | **0.82** | [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/vctk_p251_cloned.wav) |
| **Generated: encoders + guided refinement** | **v2** | **0.74** | [▶ play](https://huggingface.co/fdemelo/open-supertonic2-pytorch#voice-cloning-examples) · [wav](samples/vctk_p251_refined.wav) |

*"Six spoons of fresh snow peas, five thick slabs of blue cheese, and maybe a snack for her brother Bob."*

- **Encoders only: 0.82** in both releases, against 0.63 for the nearest preset. Both refinements came out lower in
  these runs (0.74). v2's guided refinement chose the checkpoint most similar to the reference recording, and here
  that disagreed with the speaker's other recording. On 60 held-out speakers that happened for 2 voices (see
  [Refinement](#refinement)). All clips transcribe exactly.

```python
tts = OpenSupertonicTTS.from_pretrained("fdemelo/open-supertonic2-pytorch")
voice = tts.clone_voice("samples/vctk_p225_reference.wav", refine_steps=150)   # refine_steps=0: encoders only
wav = tts.synthesize("She can scoop these things into three red bags, "
                     "and we will go meet her Wednesday at the train station.", voice=voice, lang="en", seed=0)
# the v1 clips: from_pretrained(..., revision="v1") and clone_voice(..., refine_method="tokens")
```

Source: Yamagishi, Veaux and MacDonald, *CSTR VCTK Corpus (version 0.92)*, University of Edinburgh,
[doi:10.7488/ds/2645](https://doi.org/10.7488/ds/2645), CC BY 4.0. The recordings are resampled to 44.1 kHz and
loudness-normalized.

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
├── pipeline.py                     # OpenSupertonicTTS: from_pretrained, synthesize, clone_voice, refine_voice
├── refine.py                       # VoiceRefiner: per-voice refinement of a cloned style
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
samples/                            # voice-cloning examples (VCTK p225 and p251)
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
