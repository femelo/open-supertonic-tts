#!/usr/bin/env python3
"""Held-out duration accuracy of DP style encoders.

For each evaluation item with a transcribed reference, the DP style is taken
from the speaker's *other* clip (``ref2``, encoded with --speech-encoder),
the frozen duration predictor predicts the duration of the reference text,
and the prediction is compared with the reference's real duration.  Reported:
mean |log(pred / true)| (lower is better; 0.1 ≈ 10 % off) and the median
ratio pred / true (bias), overall and per group.

Systems: ``NAME=PATH`` pickled DP style encoders; ``public`` uses the mean
of the public voices' DP styles (no speaker information); ``self`` uses the
reference itself (same-utterance, an optimistic oracle) for the first encoder.
With --degrade, the style clips pass through a random channel degradation
(seeded from the item id) before encoding.

    python -m open_supertonic_tts.training.eval_dp_style --eval-set tts_datasets/style_eval/eval_manifest.jsonl \\
        --speech-encoder runs/encoder_distill/speech-encoder-best.pt --pt-dir pt \\
        v2=pt/dp-style-encoder.pt new=runs/style_dp/dp_style_encoder.pt
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import zlib
import statistics as st
from collections import defaultdict
from pathlib import Path

import torch

from open_supertonic_tts.audio.degrade import degrade, rms_normalize
from open_supertonic_tts.models.modules.duration.duration_prediction import DurationPredictorWrapper
from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechPreprocessor
from open_supertonic_tts.models.modules.text_to_latent_encoding.temporal_compressor import TemporalLatentCompressor
from open_supertonic_tts.models.modules.text_vectorizer import TextVectorizer
from open_supertonic_tts.training.train_style_encoders import _load_speech_encoder


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-set", type=Path, required=True)
    ap.add_argument("--speech-encoder", required=True)
    ap.add_argument("--pt-dir", type=Path, required=True)
    ap.add_argument("--voice-styles-dir", default=None,
                    help="Preset voices (default: download from Supertone/supertonic-2)")
    ap.add_argument("--degrade", action="store_true", help="Degrade the style clips before encoding")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("systems", nargs="+", metavar="NAME=PATH")
    args = ap.parse_args()
    from open_supertonic_tts.utils import hub
    styles_dir = str(args.voice_styles_dir or hub.download_voice_styles())
    dev = args.device

    enc = _load_speech_encoder(args.speech_encoder).to(dev).eval()
    pre = SpeechPreprocessor(n_fft=2048, win_length=2048, hop_length=512, sample_rate=44100)
    comp = TemporalLatentCompressor(input_dim=24, output_dim=144)
    dpw = DurationPredictorWrapper(); dpw.load_from_pt(str(args.pt_dir)); dpw = dpw.to(dev).eval()
    vec = TextVectorizer()
    systems = {}
    for spec in args.systems:
        name, _, path = spec.partition("=")
        systems[name] = torch.load(path, weights_only=False, map_location=dev).eval()
    pub = torch.stack([torch.tensor(json.load(open(f))["style_dp"]["data"]).view(8, 16)
                       for f in sorted(glob.glob(f"{styles_dir}/*.json"))]).mean(0, keepdim=True).to(dev)

    def latent(audio_path: str) -> torch.Tensor:
        a = rms_normalize(torch.load(audio_path, weights_only=True).float().reshape(1, -1))
        if args.degrade:
            a, _ = degrade(a, random.Random(zlib.crc32(audio_path.encode())))
        return comp.compress(enc(pre(a).to(dev)))[0]

    errs: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    first = next(iter(systems))
    items = [json.loads(l) for l in open(args.eval_set, encoding="utf-8")]
    with torch.no_grad():
        for it in items:
            if not it.get("ref2") or not it["ref"].get("text"):
                continue
            ids, msk = vec.tokenize([it["ref"]["text"]], lang_seq=it["synth_lang"])
            ids, msk = ids.to(dev), msk.to(dev)
            true = float(it["ref"]["duration"])
            lat2 = latent(it["ref2"]["audio_path"])
            styles = {n: m(lat2, None) for n, m in systems.items()}
            styles["public"] = pub
            styles[f"self({first})"] = systems[first](latent(it["ref"]["audio_path"]), None)
            for n, s in styles.items():
                pred = float(dpw.predict(ids, s, msk))
                e = math.log(pred / true)
                errs[n]["all"].append(e); errs[n][it["group"]].append(e)

    groups = ["all", "seen_en", "unseen_en", "es", "fr"]
    print("mean |log(pred/true)|  (median pred/true)")
    print(f"{'system':18s}" + "".join(f"{g:>18s}" for g in groups))
    for n, by in errs.items():
        row = ""
        for g in groups:
            v = by.get(g, [])
            row += f"{st.mean(abs(x) for x in v):>9.3f} ({math.exp(st.median(v)):.2f})" if v else f"{'–':>18s}"
        print(f"{n:18s}{row}")


if __name__ == "__main__":
    main()
