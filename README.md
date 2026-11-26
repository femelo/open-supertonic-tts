# open-supertonic-tts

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

The [training procedure of the released modules](#training-procedure-of-the-released-modules) is summarized below.

## Contents

- [About this code](#about-this-code) · [Highlights](#highlights) · [Installation](#installation) · [Quick start](#quick-start)
- [Inference](#inference): [PyTorch or ONNX weights](#pytorch-or-onnx-weights), [options](#synthesis-options), [lower-level API](#lower-level-api)
- [Voice cloning](#voice-cloning)
- [Architecture](#architecture)
- [Training](#training): [procedure of the released modules](#training-procedure-of-the-released-modules), [data](#0-data), [speech autoencoder](#1-speech-autoencoder), [text-to-speech](#2-text-to-speech),
  [voice-cloning encoders](#3-voice-cloning-encoders), [evaluation](#4-evaluation), [exporting](#exporting-checkpoints)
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
from supertonic_tts import SupertonicTTS

tts = SupertonicTTS.from_pretrained(device="cuda")          # or "cpu"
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

```python
tts = SupertonicTTS.from_pretrained(backend="pt")     # fdemelo/open-supertonic2-pytorch (default)
tts = SupertonicTTS.from_pretrained(backend="onnx")   # Supertone/supertonic-2, ONNX weights loaded into PyTorch
tts = SupertonicTTS.from_pretrained("path/to/dir")    # local directory, Hub layout (pt/ or onnx/, voice_styles/)
tts = SupertonicTTS.from_pretrained(voice_cloning=False)  # skip the speech and style encoders
```

| | `backend="pt"` | `backend="onnx"` |
|---|---|---|
| Default repository | [`fdemelo/open-supertonic2-pytorch`](https://huggingface.co/fdemelo/open-supertonic2-pytorch) | [`Supertone/supertonic-2`](https://huggingface.co/Supertone/supertonic-2) |
| Text encoder, flow model, duration predictor, vocoder | `pt/*.pt` (pickled modules) | `onnx/*.onnx`, weights copied into PyTorch modules (needs `onnx`) |
| Speech encoder and style encoders (voice cloning) | `pt/*.pt` | fetched from the PyTorch repository |

Both backends produce bit-identical audio for the same seed. The `.pt` files are pickled `nn.Module`s and are loaded
with `torch.load(..., weights_only=False)`, so only load them from sources you trust. The ONNX backend reads only
tensors.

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

`SupertonicTTS` wraps the following modules:

```python
from supertonic_tts.models.speech_generator import SpeechGenerator
from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechDecoder
from supertonic_tts.models.modules.text_vectorizer import TextVectorizer
from supertonic_tts.utils.style import Style
from supertonic_tts.utils import hub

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

The pipeline has four stages. Each `supertonic-*` command is also available as
`python -m supertonic_tts.<module>` and documents its options with `--help`.

| Stage | Command | Trains | Output |
|---|---|---|---|
| 0 | `scripts/prepare_encoder_data.py`, `supertonic-preprocess`, `scripts/split_dataset.py` | – | cached audio and spectrograms, manifests |
| 1 | `supertonic-train-autoencoder` | speech encoder + vocoder (or encoder only) | `speech-encoder.pt`, `vocoder.pt` |
| 2 | `supertonic-train-tts --training-mode ttl` / `dp` | text-to-latent model / duration predictor | `text_encoder.pt`, `vector_estimator.pt`, `duration_predictor.pt`, style encoders |
| 3 | `supertonic-generate-golden`, `supertonic-train-encoder-distill`, `supertonic-train-style`, `supertonic-train-style-sampling` | voice-cloning encoders for the released Supertonic 2 | `speech-encoder.pt`, `ttl-style-encoder.pt`, `dp-style-encoder.pt` |
| 4 | `supertonic-eval-style`, `scripts/eval_dp_style.py` | – | voice-cloning metrics |

Stages 1–2 train a TTS of your own. Stage 3 trains the voice-cloning encoders around Supertone's frozen model, which is
how the released encoders were made. All trainers use PyTorch Lightning, take `--wandb-project` for Weights & Biases
logging, and resume with `--resume-from`.

### Training procedure of the released modules

The text encoder, vector field, duration predictor and vocoder are Supertone's, converted to PyTorch and kept frozen.
These steps produced the three released modules Supertone did not publish: `speech-encoder.pt`,
`ttl-style-encoder.pt` and `dp-style-encoder.pt`.

1. **Prepare and preprocess the datasets** ([stage 0](#0-data)). Download the public corpora and RMS-normalize them to
   −20 dBFS. Cache the audio and its 228-bin log-mel spectrogram. Assign global speaker ids, then split the
   speakers into disjoint train and validation sets.
2. **Train the speech encoder** ([stage 1](#1-speech-autoencoder), encoder only). The encoder is trained on the
   public datasets against Supertone's **frozen vocoder**, with these losses:
   - **mel reconstruction** (weight 45): a multi-resolution log-mel L1 loss over three STFT resolutions;
   - **adversarial** (weight 0.05): multi-period and multi-resolution discriminators;
   - **WavLM feature matching** (weight 2): an SLM loss on `wavlm-base-plus` features.

   Mel L1 and mel-cepstral distortion (MCD) are logged on the validation set; MCD is a metric, not a training
   loss. A small golden set was also mixed in (MSE to Supertone's latents on every 10th batch). Its
   weight was too low to align the latent spaces: the encoder decoded audio well, but its latents sat in a different
   region from the ones the text-to-latent model produces.
3. **Generate the golden set** ([3a](#3-voice-cloning-encoders)). Supertone's public model synthesizes 50 k
   utterances from the ten preset voices, saving each one's audio, latents and style embeddings.
4. **Align the speech encoder with Supertone's latent space** ([3b](#3-voice-cloning-encoders)). The step-2
   encoder is fine-tuned for 30 k steps with three losses:
   - **L1 to the golden latents:** the encoder output on golden audio should equal the latents the public model
     generated for it.
   - **Multi-resolution STFT reconstruction of real speech:** through the frozen vocoder, so the encoder stays good on
     real recordings.
   - **A moment prior** (weight 30): per-channel mean → 0 and standard deviation → 0.25. These are the statistics of
     Supertone's normalized latents, which the vocoder undoes with `x / 0.25 · std + mean`.

   The checkpoint is selected by R² to the golden latents (0.69; ≈ 0 before this step).
5. **Warm-start both style encoders by direct matching** (`supertonic-train-style --mode distill`). The style
   encoders read golden audio, encoded by the speech encoder, and regress the preset style embeddings it was
   synthesized with. The loss is cosine plus MSE distance on the TTL (weight 0.975) and DP (weight 0.025)
   embeddings. On its own this does not generalize to new voices (there are only ten targets), so it serves only as
   the starting point for steps 6 and 7.
6. **Train the TTL style encoder by sampling** (`supertonic-train-style-sampling`). Training the encoder with the
   flow-matching loss through the frozen vector field is exploitable: the encoder learns to damp the field, and
   speech gets mumbled. This method instead scores what inference actually produces. For each training utterance:
   1. A style is computed from a reference: another utterance of the same speaker, or sometimes the same one.
   2. The utterance's text is synthesized at its true length, with 5 differentiable Euler steps through the frozen
      text encoder and vector field.
   3. The result is decoded by the frozen vocoder and compared with the target utterance (also decoded by the
      vocoder) using these losses:
      - **WavLM timbre:** sliding-window angular distance of layer-3 features over voiced frames.
      - **WavLM texture:** the same distance on the window standard deviation of layer-6 features.
      - **Autocorrelation pitch loss.**
      - **x-vector cosine loss** (weight 1): from `unispeech-sat-base-plus-sv`, a different model from the one used
        for evaluation.
      - **Flow matching** (weight 0.5), kept as a secondary term.
      - **Manifold hinge penalty** (weight 10): each style token's cosine to the presets' mean must stay ≥ 0.88. The
        tokens are L2-normalized, like the presets.

   The run had three phases: a 29 k-utterance subset without the x-vector loss, then with it, then four epochs on
   all 173 k utterances of 2–6.3 s. The checkpoints from 64 k to 84 k steps were weight-averaged. Checkpoints were
   chosen on held-out speaker similarity **and** WER ([stage 4](#4-evaluation)), not on the training loss.
7. **Train the DP style encoder on durations** (`supertonic-train-style --mode dp`). The encoder starts from step 5
   and is trained through the frozen duration predictor with an L1 loss between the log predicted and log true
   utterance durations. The style comes from a *different* utterance of the same speaker, used whole.
   Sampling is not needed here: the duration predictor's output is a single number that can be compared directly,
   and there is no vector field to exploit.
8. **Make the TTL style encoder robust to degraded references.** Starting from step 6, it was trained for one epoch
   at learning rate 5e-5. Each reference was replaced, with probability 0.5, by a channel-degraded copy: a random
   chain of EQ, room reverberation, band limiting, noise, codec and clipping. The flow-matching and sampling targets
   stay clean. On degraded references, speaker similarity rose from 0.748 to 0.778, and on clean references it was
   unchanged.
9. **Optional: the same for the DP style encoder.** The step-7 recipe was repeated with degraded references
   (probability 0.5). It changed duration accuracy only within noise. It is the released DP encoder.

The commands for every step follow, in stage order.

### 0. Data

Every trainer reads JSONL manifests with one utterance per line. Each line holds `text`, `lang`, `speaker`,
`speaker_id` and `corpus`, the cached RMS-normalized audio (`audio_path`) and its log-mel spectrogram (`spect_path`).

```bash
# Download and preprocess the 34 public corpora used here (LibriTTS, VCTK, Hi-Fi TTS, AISHELL-3, JSUT, OpenSLR sets, …),
# merged into <data-dir>/dataset.jsonl with global speaker ids
python scripts/prepare_encoder_data.py --data-dir data --max-workers 16
python scripts/prepare_encoder_data.py --data-dir data --datasets libriTTS vctk slr83   # a subset

# Or your own corpus (LJSpeech layout, or a folder of audio files)
supertonic-preprocess --input-dir /data/my_corpus --output-dir data/processed/my_corpus \
    --language en --sample-rate 44100 --dataset-format ljspeech --max-workers 8

# Speaker-disjoint train / validation split per language
python scripts/split_dataset.py data/dataset.jsonl --output-dir data --val-fraction 0.02
```

Check the licenses of the corpora you download. Several are non-commercial; the
[model card](https://huggingface.co/fdemelo/open-supertonic2-pytorch#training-data) lists them.

### 1. Speech autoencoder

The encoder and vocoder are trained with reconstruction (mel), adversarial (multi-period and multi-resolution
discriminators) and WavLM feature losses.

```bash
supertonic-train-autoencoder --dataset data/train.jsonl --val-dataset data/val.jsonl \
    --output-dir runs/autoencoder --batch-size 16 --max-spect-length 256 \
    --precision bf16-mixed --max-epochs 500

# Encoder only, against a frozen vocoder (e.g. Supertone's), with the loss weights of the released run:
supertonic-train-autoencoder --dataset data/train.jsonl --val-dataset data/val.jsonl --output-dir runs/encoder \
    --decoder-onnx onnx/vocoder.onnx --freeze-decoder --c-mel 45 --c-gen 0.05 --c-dsc 0.05 --c-slm 2
```

The best checkpoint is exported to `speech-encoder.pt` and `vocoder.pt` at the end. An encoder trained this way
reconstructs audio well, but its latents are **not** in the space Supertone's text-to-latent model expects. For
that, see [stage 3](#3-voice-cloning-encoders).

### 2. Text-to-speech

The text-to-latent module (text encoder, TTL style encoder, vector field) and the duration predictor (with its DP
style encoder) are trained separately, as in the paper. Latents are computed on the fly from the spectrograms with
a frozen speech encoder.

```bash
supertonic-train-tts --training-mode ttl --dataset data/train.jsonl \
    --encoder-path runs/autoencoder/speech-encoder.pt --decoder-path runs/autoencoder/vocoder.pt \
    --output-dir runs/tts_ttl --batch-size 8 --max-epochs 500

supertonic-train-tts --training-mode dp --dataset data/train.jsonl \
    --encoder-path runs/autoencoder/speech-encoder.pt --output-dir runs/tts_dp
```

- **TTL mode:** conditional flow matching with context-sharing batch expansion (`--lat-batch-exp-factor`),
  classifier-free-guidance dropout, and reference crops of 0.2–9 s excluded from the loss.
- **DP mode:** L1 loss on the utterance duration.
- **Export:** each run exports its modules to `<output-dir>/export/`. Put both exports and the vocoder in one folder to
  load it with `SupertonicTTS.from_dir`.
- **Audio examples:** with `--decoder-path` and W&B enabled, examples are logged during validation.

> The released TTS weights are Supertone's. These two trainers run end to end (smoke-tested), but a full training from
> scratch has not been validated against Supertone's quality.

### 3. Voice-cloning encoders

This is how the released speech encoder and style encoders were trained around Supertone's frozen model.

**3a. Golden dataset.** Speech, latents and spectrograms generated by the frozen model from the ten preset voices.

```bash
supertonic-generate-golden --output-dir data/golden --pairs-per-lang 10000 --device cuda   # downloads the ONNX models
```

**3b. Speech encoder distillation.** Starting from a stage-1 encoder, these losses move its latents into Supertone's
normalized latent space:

- L1 to the golden latents;
- STFT reconstruction of real speech through the frozen vocoder;
- a moment prior (μ 0, σ 0.25).

```bash
supertonic-train-encoder-distill --golden data/golden/golden_dataset.jsonl --real data/train.jsonl \
    --encoder runs/encoder/speech-encoder.pt --decoder pt/vocoder.pt \
    --output-dir runs/encoder_distill --steps 30000 --eval-every 2000 --lambda-moment 30
```

The output is `speech-encoder-best.pt`, selected by R² to the golden latents.

**3c. Style training data.** Encode the corpus with the distilled encoder, hold out evaluation speakers, select the
training utterances, and add a channel-degraded copy of each latent.

```bash
ENC=runs/encoder_distill/speech-encoder-best.pt
python scripts/precompute_latents.py --dataset data/dataset.jsonl --encoder $ENC \
    --output-dir data/latents --manifest data/latents.jsonl --min-lat-frames 6
python scripts/build_style_eval_set.py --manifest data/latents.jsonl --base-dir . --encoder $ENC \
    --output-dir data/style_eval --external jfk=/path/to/clip.wav:en   # --external: optional out-of-domain clips
python scripts/build_style_train_set.py --master data/latents.jsonl \
    --exclude data/style_eval/heldout_speakers.json --output-dir data/style_train --cap 200
python scripts/precompute_degraded_latents.py --manifest data/style_train/selected.jsonl --encoder $ENC \
    --output-dir data/style_train/degraded --out-manifest data/style_train/latents_deg.jsonl
```

`build_style_train_set.py` keeps languages the tokenizer supports and caps each speaker at `--cap` utterances, so that
speakers rather than hours dominate. For the TTL style encoder keep only 2–6.3 s utterances, since each is synthesized
whole during training:
`jq -c 'select(.duration >= 2 and .duration <= 6.3)' latents_deg.jsonl > latents_short_deg.jsonl`.

**3d. Style encoders.** `supertonic-train-style` has three modes, and `supertonic-train-style-sampling` is the method
used for the released TTL encoder:

| Command | Trains | Objective |
|---|---|---|
| `supertonic-train-style --mode distill` | TTL + DP | regress the preset voices' styles from their golden audio (a warm start; does not generalize to new voices alone) |
| `supertonic-train-style --mode ttl` | TTL | flow-matching loss through the frozen vector field. Exploitable: the encoder learns to damp the velocity field and speech gets mumbled. Kept for reference. |
| `supertonic-train-style --mode dp` | DP | log-L1 duration loss through the frozen duration predictor, with the style taken from another utterance of the speaker |
| `supertonic-train-style-sampling` | TTL | **released method.** 5-step differentiable sampling through the frozen TTS and vocoder, compared with the target utterance (WavLM timbre/texture, autocorrelation pitch, x-vector cosine), plus 0.5 × flow matching and a penalty that keeps the tokens on the preset voices' manifold |

```bash
# Supertone's modules in PyTorch format, with the preset voices (or convert the ONNX: scripts/extract_pt_from_onnx.py)
huggingface-cli download fdemelo/open-supertonic2-pytorch --local-dir supertonic2
PT=supertonic2/pt

# TTL style encoder (~0.3 s/step at batch 8 on one 32 GB GPU)
supertonic-train-style-sampling --mode ttl --pt-dir $PT \
    --latent-dataset data/style_train/latents_short_deg.jsonl \
    --exclude-speakers data/style_eval/heldout_speakers.json \
    --cross-utterance --same-utterance-prob 0.3 --voice-styles-dir supertonic2/voice_styles \
    --manifold-tau 0.88 --lambda-manifold 10 --expansion-factor 2 --lambda-sv 1.0 \
    --batch-size 8 --learning-rate 1e-4 --lr-decay 0.99998 --max-epochs 4 \
    --val-check-interval 4000 --checkpoint-every-n-steps 4000 --output-dir runs/style_ttl
# then a robustness fine-tune on degraded references
supertonic-export runs/style_ttl/checkpoints/last.ckpt runs/style_ttl/export
supertonic-train-style-sampling ... --init-ttl runs/style_ttl/export/ttl-style-encoder.pt \
    --ref-degrade-prob 0.5 --learning-rate 5e-5 --max-epochs 1 --output-dir runs/style_ttl_robust

# DP style encoder (minutes)
supertonic-train-style --mode dp --pt-dir $PT --latent-dataset data/style_train/latents_deg.jsonl \
    --exclude-speakers data/style_eval/heldout_speakers.json --cross-utterance --same-utterance-prob 0.0 \
    --ref-degrade-prob 0.5 --batch-size 64 --learning-rate 1e-4 --lr-decay 0.99998 --max-epochs 3 \
    --output-dir runs/style_dp
```

> The order and settings of the released runs are in
> [Training procedure of the released modules](#training-procedure-of-the-released-modules).

### 4. Evaluation

```bash
# Voice cloning on held-out speakers: speaker similarity (WavLM-SV), WER/CER (Whisper)
supertonic-eval-style --eval-set data/style_eval/eval_manifest.jsonl --pt-dir $PT \
    --output-dir runs/eval --system mine=encoder:runs/style_ttl/export/ttl-style-encoder.pt,runs/style_dp/dp-style-encoder.pt \
    --system public=public
# The same references, channel-degraded before encoding
python scripts/reencode_eval_set.py --eval-dir data/style_eval \
    --encoder runs/encoder_distill/speech-encoder-best.pt --output-dir data/style_eval_deg --degrade
# Duration accuracy of DP style encoders
python scripts/eval_dp_style.py --eval-set data/style_eval/eval_manifest.jsonl \
    --speech-encoder runs/encoder_distill/speech-encoder-best.pt --pt-dir $PT mine=runs/style_dp/dp-style-encoder.pt
```

`scripts/reconstruct_validation.py` writes the worst-reconstructed validation clips of an autoencoder checkpoint for
listening.

### Exporting checkpoints

`supertonic-export CHECKPOINT OUTPUT_DIR` recognizes which trainer wrote a checkpoint and writes its modules under
the release file names:

| Checkpoint from | Files |
|---|---|
| `supertonic-train-autoencoder` | `speech-encoder.pt`, `vocoder.pt` |
| `supertonic-train-tts` | TTL: `text_encoder.pt`, `vector_estimator.pt`, `ttl-style-encoder.pt`; DP: `duration_predictor.pt`, `dp-style-encoder.pt` |
| `supertonic-train-style` | `ttl-style-encoder.pt` and/or `dp-style-encoder.pt` |
| `supertonic-train-style-sampling` | `ttl-style-encoder.pt` |

Other conversions:
- `scripts/extract_pt_from_onnx.py` converts Supertone's ONNX graphs to `.pt` files.
- `scripts/export_onnx.py` exports the speech encoder and style encoders to ONNX.

## Repository layout

```
src/supertonic_tts/
├── pipeline.py                     # SupertonicTTS: from_pretrained, synthesize, clone_voice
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
├── preprocess.py                   # supertonic-preprocess
├── train_autoencoder.py            # stage 1
├── train_supertonic.py             # stage 2
├── generate_golden_dataset.py      # stage 3a
├── train_encoder_distill.py        # stage 3b
├── train_style_encoders.py         # stage 3d (distill / ttl / dp)
├── train_style_encoder_sampling.py # stage 3d (released TTL method)
└── eval_style.py                   # stage 4
scripts/                            # data preparation, latent precomputation, evaluation, conversions
tests/                              # pytest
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
