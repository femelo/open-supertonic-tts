# v2 voice-cloning encoders: research scripts

These are the scripts that produced the v2 speech encoder and TTL style encoder, as they were run. They are research
code, not part of the installed package: they read and write fixed locations, share setup code by executing parts of
each other, and some take hours on a GPU. [TRAINING.md](../../TRAINING.md#training-procedure-of-the-released-modules)
explains the method. This file gives the order of the runs and their exact settings.

## Setup

- The package installed (`pip install -e .` from the repository root), plus `librosa`, `soundfile` and `jiwer`.
- The corpora prepared as in [TRAINING.md, stage 0](../../TRAINING.md#0-data), under `$OST_ROOT/tts_datasets`
  (`dataset.jsonl`, the v1 style sets `style_eval/`, `style_train/`, `style_train_distill/`, and the v1 golden set
  `golden/`).
- UTMOS22: a clone of [SpeechMOS](https://github.com/tarepan/SpeechMOS) with the `utmos22_strong.pt` weights, at
  `$UTMOS_REPO`.
- Paths are set in [`_paths.py`](_paths.py) through `OST_ROOT`, `OST_DATA`, `UTMOS_REPO`, `OST_V1_DIR` and
  `OST_V2_DIR`. The v1 weights are fetched from the Hub (revision `v1`) when `OST_V1_DIR` is unset.

Intermediate results (`metric.pt`, `walks.jsonl`, `samples.jsonl`, `cm_basis.pt`, `guided/`, …) are written next to the
scripts and ignored by git. Run every command from this directory.

## 1. Map the style space (frozen v1 model)

```bash
python style_profile.py                 # metric.pt: how strongly each style token direction is read by the model
python explore.py                       # walks.jsonl: walks from the presets, where speech stays valid
python sample_span.py                   # samples.jsonl: valid samples in the span of the presets
python cm_sweep.py                      # cm_basis.pt: common-mode basis (a shift shared by all tokens)
```

`cm_basis.pt`'s first 128 directions are the package's `open_supertonic_tts/assets/style_cm_basis.pt`, which
`refine_voice(method="guided")` uses.

## 2. Styles for real speakers (guided search)

```bash
python guided_search.py                 # first 40 speakers (held-out VCTK, LibriTTS, Hi-Fi TTS, EARS, DAPS)
SCALE=1 python guided_search.py         # + 200 speakers
SCALE=1 MORE=400 python guided_search.py
MORE2="slr83:all,ears:all,ravdess:all,ptdb_tug:all,vctk:all,slr70:all,libriTTS:600" python guided_search.py
```

Each speaker's result is `guided/<corpus>_<speaker>.pt` (style, its span and shift coordinates, metrics). The runs
resume where they stopped. 1,516 speakers in total; about 65 s per speaker.

## 3. Generated training sets

```bash
python gen_vfe_dataset.py               # golden_searched: latents for the first searched styles, span samples, presets
python metric_dependence.py && python make_metric_stats.py     # metric_stats.pt for the readout-metric loss
python gen_whole_space.py               # golden_whole: 20 k valid styles spread over the valid region
OUT=$OST_DATA/golden_dense N_VALID=40000 SEED0=20000000 PFX=d TOK_POW=2 CM_POW=2 python gen_whole_space.py   # 40 k more
```

Every set stores, per valid style, 13 clips of latents integrated by the frozen model (10 flow steps): 3 English check
sentences and 10 sentences in random languages and speeds.

## 4. First style encoder and speech encoder

```bash
# TTL style encoder, v2 architecture, from scratch on generated pairs
ARCH=big STEPS=80000 LR=2e-4 W_GOLD=0.2 W_SEARCH=0.1 W_WHOLE=0.35 W_DENSE=0.35 \
    OUT=$OST_ROOT/runs/style_metric_big_dense python train_style_metric.py

# speech encoder, from v1
OUT=$OST_ROOT/runs/encoder_whole python train_encoder_whole.py
INIT=$OST_ROOT/runs/encoder_whole/speech-encoder-best.pt STEPS=90000 EVAL=2000 \
    OUT=$OST_ROOT/runs/encoder_whole_long python train_encoder_whole.py
DENSE=1 INIT=$OST_ROOT/runs/encoder_whole_long/speech-encoder-best.pt STEPS=60000 EVAL=2000 \
    OUT=$OST_ROOT/runs/encoder_dense python train_encoder_whole.py
```

## 5. Rounds with real speakers

A round: (real recordings, found style) pairs with the current speech encoder, derived styles around the found styles,
a style-encoder fine-tune, then a speech-encoder fine-tune that includes the derived styles' audio.

```bash
R=$OST_ROOT/runs; P=$OST_DATA/real_guided
# pairs: up to 40 recordings per speaker through the speech encoder -> the speaker's found style (resumable)
SPK=$R/encoder_dense/speech-encoder-best.pt python prep_real_guided.py
python gen_anchor.py                    # golden_anchor: 30 variations around each training speaker's found style
INIT_ENC=$R/style_metric_big_dense/ttl-style-encoder.pt STEPS=30000 LR=5e-5 EVAL=2500 W_GOLD=0.1 W_SEARCH=0.05 \
    W_WHOLE=0.15 W_DENSE=0.15 W_ANCHOR=0.25 W_REAL=0.3 OUT=$R/style_metric_real_ft python train_style_metric.py
EXTRA=dense,anchor OVER=anchor:0.3 INIT=$R/encoder_dense/speech-encoder-best.pt STEPS=40000 EVAL=2000 \
    OUT=$R/encoder_anchor python train_encoder_whole.py

# round 2 (more searched speakers): pairs with encoder_anchor, more derived styles
PAIRS=$P/pairs_anchor.pt SPK=$R/encoder_anchor/speech-encoder-best.pt python prep_real_guided.py
PAIRS=$P/pairs_anchor.pt python gen_anchor.py
PAIRS=$P/pairs_anchor.pt SAVE_ALL=1 INIT_ENC=$R/style_metric_real_ft/ttl-style-encoder.pt STEPS=20000 LR=5e-5 EVAL=2500 \
    W_GOLD=0.1 W_SEARCH=0.05 W_WHOLE=0.15 W_DENSE=0.15 W_ANCHOR=0.25 W_REAL=0.3 OUT=$R/style_metric_real_ft2 python train_style_metric.py
EXTRA=dense,anchor OVER=anchor:0.3 INIT=$R/encoder_anchor/speech-encoder-best.pt STEPS=40000 EVAL=2000 \
    OUT=$R/encoder_anchor2 python train_encoder_whole.py

# round 4 (1,516 speakers, quality filter): derived styles for the new speakers, speech encoder
PAIRS=$P/pairs_anchor2.pt SPK=$R/encoder_anchor2/speech-encoder-best.pt python prep_real_guided.py
PAIRS=$P/pairs_anchor2.pt REAL_MIN=0.8 python gen_anchor.py
EXTRA=dense,anchor OVER=anchor:0.3 INIT=$R/encoder_anchor2/speech-encoder-best.pt STEPS=40000 EVAL=2000 \
    OUT=$R/encoder_anchor3 python train_encoder_whole.py              # -> released speech-encoder.pt

# round 5: pairs with encoder_anchor3 and an augmented copy of every recording; final style encoder
PAIRS=$P/pairs_anchor3.pt SPK=$R/encoder_anchor3/speech-encoder-best.pt AUG=1 python prep_real_guided.py
PAIRS=$P/pairs_anchor3.pt REAL_MIN=0.8 REAL_AUG=1 SAVE_ALL=1 \
    INIT_ENC=$R/style_metric_real_ft2/ttl-style-encoder-10k.pt STEPS=15000 LR=5e-5 EVAL=2500 \
    W_GOLD=0.1 W_SEARCH=0.05 W_WHOLE=0.15 W_DENSE=0.15 W_ANCHOR=0.25 W_REAL=0.3 \
    OUT=$R/style_metric_r5b_aug python train_style_metric.py         # 10k checkpoint -> released ttl-style-encoder.pt
```

Round 3 (a fine-tune on the same speakers as round 2) and round 4's style-encoder fine-tune did not beat their
starting points and were not used further. Checkpoints were compared with `eval_real_ft.py` (speaker similarity on
the held-out speakers of the pairs), not by training loss: the training metric on real speakers peaked earlier
than similarity did.

## 6. Evaluation

```bash
PAIRS=$P/pairs_anchor3.pt SPK=$R/encoder_anchor3/speech-encoder-best.pt OUTJ=eval.json \
    TTLS="a=$R/style_metric_r5b_aug/ttl-style-encoder-10k.pt,b=$R/style_metric_real_ft2/ttl-style-encoder-10k.pt" python eval_real_ft.py
python eval_package.py                  # v1 vs v2 through the public API: similarity, WER, UTMOS on 229 held-out speakers
python make_eval_latents.py             # fresh reference latents of the 54-speaker set per release (DEG=1: degraded)
```

then `supertonic-eval-style` on the manifests `make_eval_latents.py` writes
([TRAINING.md, stage 4](../../TRAINING.md#4-evaluation)).

`self_train_pilot.py` tests self-training. It reruns the guided search from the final encoder's own prediction for
60 training speakers. Its result, a better target for about half the speakers, is the basis of the guided refinement
in `refine_voice`.
