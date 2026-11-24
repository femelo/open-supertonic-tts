"""Evaluate voice cloning on held-out speakers.

Every system turns each evaluation item's reference into a style
(``style_ttl`` + ``style_dp``), synthesizes the item's evaluation sentences
with the frozen TTS, and is scored on:

* SIM-ref — speaker similarity (WavLM-base-plus-SV x-vector cosine) between
  the synthesized clip and the reference the style was taken from;
* SIM-o — the same against a *different* utterance of that speaker, which
  rewards the voice rather than the reference recording;
* WER / CER — Whisper transcript of the synthesized clip vs the input text.

A ``ground_truth`` row gives the natural ceilings: SIM between two real
utterances of the speaker, and Whisper's error on the real reference.

Systems (``--system NAME=SPEC``, repeatable):

* ``encoder:TTL_PT[,DP_PT]`` — pickled style encoders (DP defaults to
  ``<pt-dir>/dp-style-encoder.pt``);
* ``public`` — the public voice (F1–M5) closest to the reference by SIM, an
  oracle pick that shows what the voices already shipped can do;
* ``ceiling:CKPT,MANIFEST`` — per-item embeddings fitted directly to each
  reference by ``train_golden_style_embeddings`` on ``ceiling_manifest.jsonl``.

Each system writes ``<output-dir>/<name>/clips.jsonl`` (and WAVs); the
summary covers every system directory present, so systems can be added in
later runs.

Usage
-----
python -m supertonic_tts.eval_style \\
    --eval-set /home/flavio/working/tts_datasets/style_eval/eval_manifest.jsonl \\
    --pt-dir /home/flavio/working/output/assets/pt \\
    --output-dir /home/flavio/working/runs/style_eval \\
    --system public=public \\
    --system v1=encoder:/home/flavio/working/output/assets/pt/ttl-style-encoder-old.pt,/home/flavio/working/output/assets/pt/dp-style-encoder-old.pt
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import unicodedata
import zlib
from collections import defaultdict
from pathlib import Path

import jiwer
import torch
import torchaudio

_LOGGER = logging.getLogger("supertonic_tts.eval_style")

SR = 44100
SV_SR = 16000

# Evaluation sentences: none occur in the training transcripts, no digits
# (Whisper may write numbers either way), lower-case like the training text.
EVAL_TEXTS: dict[str, list[str]] = {
    "en": [
        "the old lighthouse keeper climbed the stairs every evening to watch the ships come home.",
        "could you please send me the report before the meeting starts tomorrow morning?",
        "we walked along the river for hours, talking about everything and nothing at all.",
    ],
    "es": [
        "el tren salió de la estación justo cuando empezaba a llover sobre la ciudad.",
        "¿podrías ayudarme a preparar la cena antes de que lleguen los invitados?",
        "mi abuela siempre decía que la paciencia es la mejor medicina.",
    ],
    "fr": [
        "le vieux marché du village ouvre ses portes chaque samedi matin.",
        "pourriez-vous m'indiquer le chemin le plus court pour aller à la gare ?",
        "nous avons passé l'après-midi à lire au bord du lac.",
    ],
}

WHISPER_LANG = {"en": "english", "es": "spanish", "fr": "french", "pt": "portuguese", "ko": "korean"}


# ---------------------------------------------------------------------------
# Scoring models
# ---------------------------------------------------------------------------

def to_16k(wav: torch.Tensor, sr: int = SR) -> torch.Tensor:
    """(1, T) or (T,) at ``sr`` → (T,) float32 at 16 kHz."""
    wav = wav.float().reshape(-1)
    return torchaudio.functional.resample(wav, sr, SV_SR) if sr != SV_SR else wav


class SpeakerVerifier:
    """WavLM-base-plus-SV x-vectors (unit norm)."""

    def __init__(self, model: str = "microsoft/wavlm-base-plus-sv", device: str = "cuda") -> None:
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.device = device
        self.fe = AutoFeatureExtractor.from_pretrained(model)
        self.model = WavLMForXVector.from_pretrained(model).to(device).eval()

    @torch.no_grad()
    def embed(self, wav16k: torch.Tensor) -> torch.Tensor:
        inputs = self.fe(wav16k.cpu().numpy(), sampling_rate=SV_SR, return_tensors="pt")
        emb = self.model(**{k: v.to(self.device) for k, v in inputs.items()}).embeddings
        return torch.nn.functional.normalize(emb[0].float(), dim=-1).cpu()


class Transcriber:
    """Whisper ASR with the language forced."""

    def __init__(self, model: str = "openai/whisper-large-v3-turbo", device: str = "cuda") -> None:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = device
        self.proc = WhisperProcessor.from_pretrained(model)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model, torch_dtype=torch.float16
        ).to(device).eval()

    @torch.no_grad()
    def __call__(self, wavs16k: list[torch.Tensor], lang: str, batch_size: int = 16) -> list[str]:
        out: list[str] = []
        for i in range(0, len(wavs16k), batch_size):
            chunk = [w.cpu().numpy() for w in wavs16k[i : i + batch_size]]
            feats = self.proc(chunk, sampling_rate=SV_SR, return_tensors="pt").input_features
            ids = self.model.generate(
                feats.to(self.device, torch.float16),
                language=WHISPER_LANG.get(lang, lang), task="transcribe",
            )
            out.extend(self.proc.batch_decode(ids, skip_special_tokens=True))
        return [t.strip() for t in out]


def normalize_text(text: str) -> str:
    """Lower-case, punctuation → space, collapse whitespace (for WER/CER)."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return re.sub(r"\s+", " ", text).strip()


def error_rates(ref: str, hyp: str) -> tuple[float, float]:
    r, h = normalize_text(ref), normalize_text(hyp)
    if not r:
        return float("nan"), float("nan")
    return jiwer.wer(r, h or "<empty>"), jiwer.cer(r, h or "<empty>")


# ---------------------------------------------------------------------------
# Evaluation set
# ---------------------------------------------------------------------------

def load_eval_set(path: Path, limit: int | None = None) -> list[dict]:
    items = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return items[:limit] if limit else items


def item_texts(item: dict) -> list[str]:
    return EVAL_TEXTS[item["synth_lang"]]


def load_audio(path: str) -> torch.Tensor:
    """Cached normalized audio (.pt, 44.1 kHz) or any audio file → (1, T) at 44.1 kHz."""
    if path.endswith(".pt"):
        a = torch.load(path, weights_only=True).float()
        return a.reshape(1, -1)
    wav, sr = torchaudio.load(path)
    wav = wav.mean(0, keepdim=True)
    return torchaudio.functional.resample(wav, sr, SR) if sr != SR else wav


# ---------------------------------------------------------------------------
# Systems: item → (style_ttl (1,50,256), style_dp (1,8,16))
# ---------------------------------------------------------------------------

class EncoderSystem:
    def __init__(self, ttl_path: str, dp_path: str, device: str) -> None:
        from supertonic_tts.models.modules.text_to_latent_encoding.reference_crop import (
            seconds_to_latent_frames,
        )
        load = lambda p: _unwrap(torch.load(p, weights_only=False, map_location=device)).eval()  # noqa: E731
        self.ttl, self.dp = load(ttl_path), load(dp_path)
        self.max_frames = seconds_to_latent_frames(9.0)
        self.device = device
        self.desc = f"encoder ttl={ttl_path} dp={dp_path}"

    @torch.no_grad()
    def style(self, item: dict) -> tuple[torch.Tensor, torch.Tensor]:
        from supertonic_tts.models.modules.text_to_latent_encoding.reference_crop import (
            encode_reference,
        )
        lat = torch.load(item["ref"]["latent_path"], weights_only=True).float()[None].to(self.device)
        ttl = encode_reference(lambda x, m: self.ttl(x, m), lat, None, self.max_frames)
        return ttl, self.dp(lat)


class CeilingSystem:
    """Embeddings fitted per reference by train_golden_style_embeddings."""

    def __init__(self, ckpt: str, manifest: str, device: str) -> None:
        import pathlib
        torch.serialization.add_safe_globals([pathlib.PosixPath])
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
        hp = torch.load(ckpt, map_location="cpu", weights_only=False).get("hyper_parameters", {})
        ttl, dp = sd["style_ttl_emb.weight"], sd.get("style_dp_emb.weight")
        if dp is None:
            raise ValueError(f"{ckpt} has no style_dp_emb (train with --style-mode both)")
        # Row order = manifest entries with text, latent_path and audio_path (StyleOptimDataset)
        rows = [e for e in map(json.loads, open(manifest, encoding="utf-8"))
                if e.get("text") and e.get("latent_path") and e.get("audio_path")]
        if len(rows) != ttl.size(0):
            raise ValueError(f"{manifest}: {len(rows)} rows vs {ttl.size(0)} embeddings in {ckpt}")
        n_ttl, d_ttl = int(hp.get("n_style_ttl", 50)), int(hp.get("stl_dim_ttl", 256))
        n_dp, d_dp = int(hp.get("n_style_dp", 8)), int(hp.get("stl_dim_dp", 16))
        self.by_id = {
            r["eval_id"]: (ttl[i].view(1, n_ttl, d_ttl).float().to(device),
                           dp[i].view(1, n_dp, d_dp).float().to(device))
            for i, r in enumerate(rows)
        }
        self.desc = f"ceiling ckpt={ckpt}"

    def style(self, item: dict) -> tuple[torch.Tensor, torch.Tensor] | None:
        return self.by_id.get(item["id"])


class PublicNearestSystem:
    """Public voice with the highest SIM to the reference (oracle choice)."""

    def __init__(self, styles_dir: str, device: str) -> None:
        from supertonic_tts.utils.style import Style
        self.voices = {
            p.stem: Style.load(p) for p in sorted(Path(styles_dir).glob("*.json"))
        }
        self.device = device
        self.voice_emb: dict[str, torch.Tensor] = {}
        self.ref_emb: dict[str, torch.Tensor] = {}
        self.desc = f"public nearest of {sorted(self.voices)}"

    def prepare(self, synth, sv: SpeakerVerifier, ref_emb: dict[str, torch.Tensor]) -> None:
        sample = EVAL_TEXTS["en"][0]
        for name, st in self.voices.items():
            wav = synth(st.ttl_enc.to(self.device), st.dur_prd.to(self.device), sample, "en", seed=0)
            self.voice_emb[name] = sv.embed(to_16k(wav))
        self.ref_emb = ref_emb

    def style(self, item: dict) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.ref_emb[item["id"]]
        name = max(self.voice_emb, key=lambda n: float(e @ self.voice_emb[n]))
        item.setdefault("_chosen", {})["public"] = name
        st = self.voices[name]
        return st.ttl_enc.to(self.device), st.dur_prd.to(self.device)


def _unwrap(m):
    return m._orig_mod if hasattr(m, "_orig_mod") else m


def make_system(spec: str, pt_dir: Path, styles_dir: str, device: str):
    kind, _, arg = spec.partition(":")
    if kind == "public":
        return PublicNearestSystem(styles_dir, device)
    if kind == "encoder":
        paths = arg.split(",")
        dp = paths[1] if len(paths) > 1 else str(pt_dir / "dp-style-encoder.pt")
        return EncoderSystem(paths[0], dp, device)
    if kind == "ceiling":
        ckpt, manifest = arg.split(",")
        return CeilingSystem(ckpt, manifest, device)
    raise ValueError(f"unknown system spec {spec!r}")


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------

class Synthesizer:
    def __init__(self, pt_dir: Path, device: str, n_steps: int) -> None:
        from supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechDecoder
        from supertonic_tts.models.modules.text_vectorizer import TextVectorizer
        from supertonic_tts.models.speech_generator import SpeechGenerator

        self.gen = SpeechGenerator()
        self.gen.load_from_pt(str(pt_dir))
        self.gen.to(device).eval()
        self.dec = SpeechDecoder.load(str(pt_dir / "vocoder.pt")).to(device).eval()
        self.vec = TextVectorizer()
        self.device = device
        self.n_steps = n_steps

    @torch.no_grad()
    def __call__(self, ttl: torch.Tensor, dp: torch.Tensor, text: str, lang: str, seed: int) -> torch.Tensor:
        txt_ids, txt_msk = self.vec.tokenize([text], lang_seq=lang)
        g = torch.Generator().manual_seed(seed)
        audio, _ = self.gen.predict(
            txt_ids=txt_ids.to(self.device), txt_msk=txt_msk.to(self.device),
            ttl_enc_stl_emb=ttl, dur_prd_stl_emb=dp,
            n_steps=self.n_steps, speech_decoder=self.dec, noise_generator=g,
        )
        return audio.reshape(1, -1).float().cpu()


def clip_seed(item_id: str, k: int) -> int:
    return zlib.crc32(f"{item_id}#{k}".encode())


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def reference_embeddings(items: list[dict], sv: SpeakerVerifier) -> tuple[dict, dict]:
    ref, ref2 = {}, {}
    for it in items:
        ref[it["id"]] = sv.embed(to_16k(load_audio(it["ref"]["audio_path"])))
        if it.get("ref2"):
            ref2[it["id"]] = sv.embed(to_16k(load_audio(it["ref2"]["audio_path"])))
    return ref, ref2


def run_ground_truth(items, out_dir: Path, ref_emb, ref2_emb, asr: Transcriber) -> None:
    rows = []
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        if it["ref"].get("text") and it["lang"] in WHISPER_LANG:
            by_lang[it["lang"]].append(it)
    hyps = {}
    for lang, its in by_lang.items():
        for it, h in zip(its, asr([to_16k(load_audio(i["ref"]["audio_path"])) for i in its], lang)):
            hyps[it["id"]] = h
    for it in items:
        row = {"system": "ground_truth", "id": it["id"], "group": it["group"]}
        if it["id"] in ref2_emb:
            row["sim_o"] = float(ref_emb[it["id"]] @ ref2_emb[it["id"]])
        if it["id"] in hyps:
            row["wer"], row["cer"] = error_rates(it["ref"]["text"], hyps[it["id"]])
            row["hyp"] = hyps[it["id"]]
        rows.append(row)
    _write_rows(out_dir / "ground_truth" / "clips.jsonl", rows)

    # Reference point: similarity of a reference to OTHER speakers' second
    # utterances in the same language (what SIM-o looks like for a wrong voice)
    other = []
    for it in items:
        sims = [float(ref_emb[it["id"]] @ ref2_emb[o["id"]]) for o in items
                if o["id"] != it["id"] and o["id"] in ref2_emb and o["lang"] == it["lang"]]
        if sims:
            other.append({"system": "different_speaker", "id": it["id"], "group": it["group"],
                          "sim_o": sum(sims) / len(sims)})
    _write_rows(out_dir / "different_speaker" / "clips.jsonl", other)


def run_system(name, system, items, synth: Synthesizer, sv, asr, ref_emb, ref2_emb,
               out_dir: Path, save_audio: bool) -> None:
    sys_dir = out_dir / name
    wav_dir = sys_dir / "wavs"
    if save_audio:
        wav_dir.mkdir(parents=True, exist_ok=True)
    clips = []
    for it in items:
        st = system.style(it)
        if st is None:
            _LOGGER.info("[%s] no style for %s — skipped", name, it["id"])
            continue
        ttl, dp = st
        for k, text in enumerate(item_texts(it)):
            wav = synth(ttl, dp, text, it["synth_lang"], seed=clip_seed(it["id"], k))
            if save_audio:
                torchaudio.save(str(wav_dir / f"{it['id']}_{k}.wav"), wav, SR)
            clips.append({"item": it, "k": k, "text": text, "wav": wav})
        _LOGGER.info("[%s] %s: %d clips", name, it["id"], len(item_texts(it)))

    # ASR per language
    hyps: dict[tuple[str, int], str] = {}
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for c in clips:
        by_lang[c["item"]["synth_lang"]].append(c)
    for lang, cs in by_lang.items():
        for c, h in zip(cs, asr([to_16k(c["wav"]) for c in cs], lang)):
            hyps[(c["item"]["id"], c["k"])] = h

    rows = []
    for c in clips:
        it, k = c["item"], c["k"]
        e = sv.embed(to_16k(c["wav"]))
        wer, cer = error_rates(c["text"], hyps[(it["id"], k)])
        row = {
            "system": name, "id": it["id"], "group": it["group"], "k": k,
            "sim_ref": float(e @ ref_emb[it["id"]]),
            "wer": wer, "cer": cer, "hyp": hyps[(it["id"], k)],
            "seconds": c["wav"].size(-1) / SR,
        }
        if it["id"] in ref2_emb:
            row["sim_o"] = float(e @ ref2_emb[it["id"]])
        if "_chosen" in it and "public" in it["_chosen"]:
            row["public_voice"] = it["_chosen"]["public"]
        rows.append(row)
    _write_rows(sys_dir / "clips.jsonl", rows)
    (sys_dir / "system.txt").write_text(system.desc + "\n", encoding="utf-8")


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x == x]  # drop NaN
    return sum(xs) / len(xs) if xs else None


def summarize(out_dir: Path) -> dict:
    systems = sorted(p.parent.name for p in out_dir.glob("*/clips.jsonl"))
    fixed = ["ground_truth", "different_speaker"]
    order = fixed + [s for s in systems if s not in fixed]
    summary: dict[str, dict] = {}
    for s in order:
        if s not in systems:
            continue
        rows = [json.loads(l) for l in open(out_dir / s / "clips.jsonl", encoding="utf-8")]
        groups = defaultdict(list)
        for r in rows:
            groups[r["group"]].append(r)
            groups["all"].append(r)
        summary[s] = {
            g: {
                "n": len(rs),
                "sim_ref": _mean([r["sim_ref"] for r in rs if "sim_ref" in r]),
                "sim_o": _mean([r["sim_o"] for r in rs if "sim_o" in r]),
                "wer": _mean([r["wer"] for r in rs if "wer" in r]),
                "cer": _mean([r["cer"] for r in rs if "cer" in r]),
            }
            for g, rs in groups.items()
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    group_order = ["all", "seen_en", "unseen_en", "es", "fr", "external"]
    lines = []
    f = lambda v, pct=False: "–" if v is None else (f"{100*v:.1f}" if pct else f"{v:.3f}")  # noqa: E731
    for metric, label, pct in [("sim_o", "SIM-o (vs another utterance of the speaker)", False),
                               ("sim_ref", "SIM-ref (vs the reference clip)", False),
                               ("wer", "WER %", True), ("cer", "CER %", True)]:
        lines += [f"### {label}", "", "| system | " + " | ".join(group_order) + " |",
                  "|---" * (len(group_order) + 1) + "|"]
        for s, groups in summary.items():
            lines.append(f"| {s} | " + " | ".join(
                f(groups.get(g, {}).get(metric), pct) for g in group_order) + " |")
        lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-set", type=Path, required=True)
    ap.add_argument("--pt-dir", type=Path, required=True, help="Frozen TTS modules (text_encoder.pt, …)")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--system", action="append", default=[], metavar="NAME=SPEC")
    ap.add_argument("--voice-styles-dir", default="/home/flavio/working/output/assets/voice_styles")
    ap.add_argument("--n-steps", type=int, default=10)
    ap.add_argument("--limit-items", type=int, default=None)
    ap.add_argument("--no-audio", action="store_true", help="Do not keep synthesized WAVs")
    ap.add_argument("--sv-model", default="microsoft/wavlm-base-plus-sv")
    ap.add_argument("--asr-model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    items = load_eval_set(args.eval_set, args.limit_items)
    _LOGGER.info("%d evaluation items", len(items))
    sv = SpeakerVerifier(args.sv_model, args.device)
    asr = Transcriber(args.asr_model, args.device)
    ref_emb, ref2_emb = reference_embeddings(items, sv)

    if not (args.output_dir / "ground_truth" / "clips.jsonl").exists():
        run_ground_truth(items, args.output_dir, ref_emb, ref2_emb, asr)

    if args.system:
        synth = Synthesizer(args.pt_dir, args.device, args.n_steps)
        for spec in args.system:
            name, _, s = spec.partition("=")
            system = make_system(s, args.pt_dir, args.voice_styles_dir, args.device)
            if isinstance(system, PublicNearestSystem):
                system.prepare(synth, sv, ref_emb)
            _LOGGER.info("=== %s: %s", name, system.desc)
            run_system(name, system, items, synth, sv, asr, ref_emb, ref2_emb,
                       args.output_dir, save_audio=not args.no_audio)

    summarize(args.output_dir)
    print((args.output_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
