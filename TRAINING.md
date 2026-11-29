# Training open-supertonic-tts

How to train every module of [open-supertonic-tts](README.md), and how the released voice-cloning encoders
were made. For installation, inference and voice cloning with the released weights, see the [README](README.md).
The [About this code](README.md#about-this-code) notes there say how this code and its training strategy were written.

- [Overview](#overview)
- [Training procedure of the released modules](#training-procedure-of-the-released-modules): [v2](#v2) · [v1, the base of v2](#v1-the-base-of-v2)
- Commands: [0. Data](#0-data) · [1. Speech autoencoder](#1-speech-autoencoder) · [2. Text-to-speech](#2-text-to-speech) ·
  [3. Voice-cloning encoders](#3-voice-cloning-encoders) · [4. Evaluation](#4-evaluation) ·
  [Exporting checkpoints](#exporting-checkpoints)

## Overview

The pipeline has four stages. Each `supertonic-*` command is also available as
`python -m open_supertonic_tts.training.<module>` and documents its options with `--help`.

| Stage | Command | Trains | Output |
|---|---|---|---|
| 0 | `python -m open_supertonic_tts.training.prepare_encoder_data`, `supertonic-preprocess`, `python -m open_supertonic_tts.training.split_dataset` | – | cached audio and spectrograms, manifests |
| 1 | `supertonic-train-autoencoder` | speech encoder + vocoder (or encoder only) | `speech-encoder.pt`, `vocoder.pt` |
| 2 | `supertonic-train-tts --training-mode ttl` / `dp` | text-to-latent model / duration predictor | `text_encoder.pt`, `vector_estimator.pt`, `duration_predictor.pt`, style encoders |
| 3 | `supertonic-generate-golden`, `supertonic-train-encoder-distill`, `supertonic-train-style`, `supertonic-train-style-sampling` (v1); [`research/v2/`](research/v2/README.md) scripts (v2) | voice-cloning encoders for the released Supertonic 2 | `speech-encoder.pt`, `ttl-style-encoder.pt`, `dp-style-encoder.pt` |
| 4 | `supertonic-eval-style`, `python -m open_supertonic_tts.training.eval_dp_style` | – | voice-cloning metrics |

Stages 1–2 train a TTS of your own. Stage 3 trains the voice-cloning encoders around Supertone's frozen model, which is
how the released encoders were made. All trainers use PyTorch Lightning, take `--wandb-project` for Weights & Biases
logging, and resume with `--resume-from`.

All training code is in the [`open_supertonic_tts.training`](src/open_supertonic_tts/training) package. The trainers are installed
as the `supertonic-*` commands. The auxiliary tools for data preparation, latent precomputation, the style training and
evaluation sets, and evaluation run as modules, for example `python -m open_supertonic_tts.training.split_dataset --help`.

## Training procedure of the released modules

The text encoder, vector field, duration predictor and vocoder are Supertone's, converted to PyTorch and kept frozen.
The three modules Supertone did not publish were trained around them: `speech-encoder.pt`, `ttl-style-encoder.pt` and
`dp-style-encoder.pt`.

The current release is **v2**. Its speech encoder and TTL style encoder were retrained as described next. Its DP style
encoder, the golden set and the speech encoder it started from come from [v1](#v1-the-base-of-v2). The v2 steps
were run with the research scripts in [`research/v2/`](research/v2/README.md), which list every command and setting.
They are not yet package commands.

### v2

v1 trained the TTL style encoder by synthesizing speech from its style and comparing it with a real recording, an
indirect target. v2 instead learns from **exact pairs**: latents that the frozen model generates from a known style,
and that style. Two problems had to be solved for that. The ten presets cover only a small part of the style space,
so new valid styles had to be found (steps 1–2 and 5). And latents that the speech encoder computes from real speech
differ from generated latents, so real recordings had to be brought in (steps 5–8).

1. **Map the valid region of style space.** A style is 50 unit-length tokens of 256 dimensions. It reaches the model
   only through six cross-attentions (two in the text encoder, four in the vector field), and a change to it is felt
   through how much it changes their outputs. The **readout metric** measures that: a style difference δ is weighed
   by the attentions' value/output projections and their average attention weights over many utterances. Walks from
   the presets then mark where speech stays valid, using three kinds of coordinates:
   - the position in the 9-dimensional span of the presets (in units of the presets' spread σ);
   - a per-token rotation out of that span, along directions the metric weighs;
   - a **common-mode** shift, the same vector added to all tokens. Since attention weights sum to one, its effect
     does not depend on the text. Its 128 most-read directions form the common-mode basis.

   A style is **valid** if the model, speaking three check sentences with it, stays intelligible and natural: Whisper
   WER at most 10 % on average and 25 % for any one sentence, UTMOS at least 3.0, and median F0, F0 range and spectral
   tilt inside the range of known-good voices.
2. **Generate exact pairs across the valid region.** Styles are sampled uniformly in those coordinates: |span
   position| up to 10 σ, token rotation up to 20°, common-mode shift up to 8° (a second set draws the two angles as squared
   uniforms, so more of them are small). Invalid styles are dropped. Each valid style gets 13 clips of latents integrated by
   the frozen model with 10 flow steps: the 3 check sentences and 10 sentences in random languages and speeds.
   The sets are 20 k styles spread over the region and 40 k denser ones. More flow steps do not change these
   latents: 6 steps are already converged.
3. **Train the speech encoder on generated speech.** Starting from v1, the encoder is fine-tuned so that
   decode → mel → encode returns the latents the model generated, with an L1 loss. Each batch also includes real
   speech, with two goals: multi-resolution STFT reconstruction through the frozen vocoder, and per-channel means and
   standard deviations of real-speech latents matched to those of generated latents. R² against the generating
   latents (held-out styles) rose from 0.69 (v1) to 0.927.
4. **Train the TTL style encoder from scratch on exact pairs.** The encoder is larger than v1's: 512 channels,
   12 ConvNeXt blocks with dilations 1/2/4, and two layers of 8-head cross-attention from 50 learned query tokens
   (26.9 M parameters, against 3.7 M). On the same pairs it fits 0.03–0.05 better in metric R² than the v1-sized design. Its input is 1–3 clips of a
   voice, concatenated and randomly cropped. The loss is the readout-metric distance between the predicted and true
   style, plus 0.1 × the per-token squared error, which keeps directions the model barely reads in check. Data: the
   v1 golden set, the styles of the first guided searches (step 5), and the two step-2 sets. 80 k steps, learning rate 2e-4.
5. **Find a style for each real speaker (guided search).** For 1,516 English speakers (LibriTTS, VCTK, Hi-Fi TTS,
   EARS, RAVDESS, PTDB-TUG, OpenSLR 70 and 83), a search starts from the preset or
   valid sample whose speech is closest to the speaker. It then moves only the span and common-mode coordinates, by
   gradient descent through the frozen model, toward the speaker's x-vector, WavLM timbre/texture and pitch. A content
   term and a UTMOS hinge keep the speech clear. Every 20 of the 200 steps, the check sentences are synthesized: only
   checkpoints with valid WER and UTMOS compete, and the most similar to the reference (WavLM-SV) wins. Speech from
   the found styles averages 0.91 similarity to the speakers' *other* recordings, against 0.79 for the v1 encoders.
6. **Pair real recordings with the found styles, and add derived styles.** Up to 40 of each speaker's recordings
   (1.5–12 s, never the two used to judge the search) are encoded by the current speech encoder, and each is paired
   with the speaker's found style. 15 % of speakers, and every speaker of the evaluation set who was searched, are held out. Training
   uses speakers whose found style reached at least 0.8 similarity and was not more than 0.02 below v1's (1,162
   speakers). Around each training speaker's style, 30 **derived styles** are drawn: span noise up to 0.8 σ, token
   rotation up to 12°, common-mode shift up to 5°. The valid ones get generated latents like step 2 (35 k styles), so
   exact pairs also fill the region where real voices lie.
7. **Alternate style-encoder and speech-encoder fine-tunes, in rounds.**
   - The **style encoder** is fine-tuned on all sources at learning rate 5e-5. The weights are real pairs 0.3, derived
     styles 0.25, the two step-2 sets 0.15 each, golden 0.1 and searched 0.05.
   - The **speech encoder** is fine-tuned on generated speech including the derived styles, sampled at 30 %.
   - Each round re-encodes the real recordings with the newest speech encoder.

   Fine-tuning again on the same speakers stopped helping (round 3). What helped was more speakers.

   | Round | Training speakers | Speech encoder R² after the round | Held-out similarity |
   |---|---|---|---|
   | v1 | – | 0.69 | 0.797 (117 speakers) / 0.794 (229) |
   | 1 | 178 | 0.942 | 0.858 (117) |
   | 2 | 564 | 0.957 | 0.874 (117) |
   | 4 | 1,162 (filtered) | 0.966 | 0.869 (229) |
   | 5 (+ augmentation, step 8) | 1,162 | 0.966 | **0.874** (229) |

8. **Augment the real recordings.** Each recording also enters as a copy with a random EQ tilt (±3 dB/octave), and with
   some probability a low-pass at 6–16 kHz, reverb (RT60 0.1–0.4 s) or noise (SNR 25–45 dB). This gave +0.006
   similarity over the same run without it. Codecs and clipping were not used. That is why v2 loses more than v1 on
   degraded references (see the model card).
9. **Select checkpoints by speaker similarity on held-out speakers.** The training metric on real pairs peaked
   earlier than similarity did. The released TTL encoder is round 5 at 10 k steps, and the released speech encoder
   is round 4's. The 54-speaker evaluation set ([stage 4](#4-evaluation)) was not used for any choice.

**Cloning with refinement.** The guided search of step 5, started from the encoders' own style, is also what
`clone_voice(..., refine_steps=150)` runs by default (`refine_method="guided"`, see the README). Re-running the search
from the final encoder's prediction for 60 training speakers gave better styles than the step-5 search for about half of
them. That is also a way to improve the training targets in a further round.

### v1: the base of v2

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
   (probability 0.5). It changed duration accuracy only within noise. It is the released DP encoder (v1 and v2).

The commands for every v1 step follow, in stage order. The v2 commands are in [`research/v2/`](research/v2/README.md).

## 0. Data

Every trainer reads JSONL manifests with one utterance per line. Each line holds `text`, `lang`, `speaker`,
`speaker_id` and `corpus`, the cached RMS-normalized audio (`audio_path`) and its log-mel spectrogram (`spect_path`).

```bash
# Download and preprocess the 34 public corpora used here (LibriTTS, VCTK, Hi-Fi TTS, AISHELL-3, JSUT, OpenSLR sets, …),
# merged into <data-dir>/dataset.jsonl with global speaker ids
python -m open_supertonic_tts.training.prepare_encoder_data --data-dir data --max-workers 16
python -m open_supertonic_tts.training.prepare_encoder_data --data-dir data --datasets libriTTS vctk slr83   # a subset

# Or your own corpus (LJSpeech layout, or a folder of audio files)
supertonic-preprocess --input-dir /data/my_corpus --output-dir data/processed/my_corpus \
    --language en --sample-rate 44100 --dataset-format ljspeech --max-workers 8

# Speaker-disjoint train / validation split per language
python -m open_supertonic_tts.training.split_dataset data/dataset.jsonl --output-dir data --val-fraction 0.02
```

Check the licenses of the corpora you download. Several are non-commercial; the
[model card](https://huggingface.co/fdemelo/open-supertonic2-pytorch#training-data) lists them.

## 1. Speech autoencoder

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

## 2. Text-to-speech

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
  load it with `OpenSupertonicTTS.from_dir`.
- **Audio examples:** with `--decoder-path` and W&B enabled, examples are logged during validation.

> The released TTS weights are Supertone's. These two trainers run end to end (smoke-tested), but a full training from
> scratch has not been validated against Supertone's quality.

## 3. Voice-cloning encoders

These commands train the v1 speech encoder and style encoders around Supertone's frozen model. The v1 DP style
encoder is still the released one. v2 builds on the v1 speech encoder and golden set, with the research scripts in
[`research/v2/`](research/v2/README.md).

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
python -m open_supertonic_tts.training.precompute_latents --dataset data/dataset.jsonl --encoder $ENC \
    --output-dir data/latents --manifest data/latents.jsonl --min-lat-frames 6
python -m open_supertonic_tts.training.build_style_eval_set --manifest data/latents.jsonl --base-dir . --encoder $ENC \
    --output-dir data/style_eval --external jfk=/path/to/clip.wav:en   # --external: optional out-of-domain clips
python -m open_supertonic_tts.training.build_style_train_set --master data/latents.jsonl \
    --exclude data/style_eval/heldout_speakers.json --output-dir data/style_train --cap 200
python -m open_supertonic_tts.training.precompute_degraded_latents --manifest data/style_train/selected.jsonl --encoder $ENC \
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

## 4. Evaluation

```bash
# Voice cloning on held-out speakers: speaker similarity (WavLM-SV), WER/CER (Whisper)
supertonic-eval-style --eval-set data/style_eval/eval_manifest.jsonl --pt-dir $PT \
    --output-dir runs/eval --system mine=encoder:runs/style_ttl/export/ttl-style-encoder.pt,runs/style_dp/dp-style-encoder.pt \
    --system public=public
# The same references, channel-degraded before encoding
python -m open_supertonic_tts.training.reencode_eval_set --eval-dir data/style_eval \
    --encoder runs/encoder_distill/speech-encoder-best.pt --output-dir data/style_eval_deg --degrade
# Duration accuracy of DP style encoders
python -m open_supertonic_tts.training.eval_dp_style --eval-set data/style_eval/eval_manifest.jsonl \
    --speech-encoder runs/encoder_distill/speech-encoder-best.pt --pt-dir $PT mine=runs/style_dp/dp-style-encoder.pt
```

`python -m open_supertonic_tts.training.reconstruct_validation` writes the worst-reconstructed validation clips of an autoencoder checkpoint for
listening.

## Exporting checkpoints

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

