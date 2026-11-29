"""Whole-valid-space dataset: sample styles, validate, store VFE latents (style-encoder targets are exact).

Sampler (from the pilots): |c| ~ U(0,10) preset-sigma, direction uniform on S^8;
per-token rotation ~ U(0,20°) along N(0, M_i) directions; common-mode shift ~ U(0,8°) in the 128 most-read
cm directions. DP style: random preset, speed jitter U(0.85,1.2).
Validity: 3 English check sentences -> WER mean ≤ 0.10 & max ≤ 0.25, UTMOS ≥ 3.0, F0 median / F0 range / tilt
inside p1-p99 (widened 25%) of known-good voices. Valid voices get N_EXTRA more clips (en/es/fr/ko/pt).
Output OUT/: voices.jsonl (params + metrics, valid and rejected), styles/<id>.pt (ttl fp16 + dp), lat/<id>.pt.
Resumable.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from _paths import ROOT, DATA, UTMOS_REPO, V1, V2  # noqa: E402,F401
import sys
sys.argv = sys.argv[:1]
D0 = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
src = open(f"{D0}/explore.py").read(); exec(src[:src.index("def jobs():")])
import random
from open_supertonic_tts.training.generate_golden_dataset import PROMPTS

OUT = os.environ.get("OUT", f"{ROOT}/tts_datasets/golden_whole")
for sub in ["styles", "lat"]: os.makedirs(f"{OUT}/{sub}", exist_ok=True)
N_VALID, N_EXTRA = int(os.environ.get("N_VALID", 20000)), 10
SEED0, PFX = int(os.environ.get("SEED0", 10_000_000)), os.environ.get("PFX", "w")
TOK_POW, CM_POW = float(os.environ.get("TOK_POW", 1)), float(os.environ.get("CM_POW", 1))   # θ = MAX·U^(1/POW): POW 2 → density ∝ θ
R_MAX, TOK_MAX, CM_MAX, UT_MIN = 10.0, 20.0, 8.0, 3.0
U = torch.load(f"{D}/cm_basis.pt")["U"][:, :128].float().to(dev)
ev, EV = torch.linalg.eigh(M); Lh = EV * ev.clamp_min(0).sqrt()[:, None, :]
REF = [json.loads(l) for l in open(f"{D}/samples.jsonl")]
REF = [r for r in REF if r["wer"] <= 0.10 and r["wer_max"] <= 0.25 and r["utmos"] >= 3.5] + \
      [json.loads(l) for l in open(f"{D}/walks.jsonl") if '"family": "base"' in l]
BOUNDS = {}
for f in ["f0_med", "f0_range", "alpha"]:
    lo, hi = np.nanpercentile([r[f] for r in REF], [1, 99]); BOUNDS[f] = (lo - 0.25 * (hi - lo), hi + 0.25 * (hi - lo))
g = tts.generator; LANGS = ["en", "en", "es", "fr", "ko", "pt"]

VJ = f"{OUT}/voices.jsonl"
rows = [json.loads(l) for l in open(VJ)] if os.path.exists(VJ) else []
n_valid = sum(r["valid"] for r in rows); i0 = len(rows)


def sample(gen):
    r_c, th_tok, th_cm = R_MAX * torch.rand(1, generator=gen).item(), TOK_MAX * torch.rand(1, generator=gen).item() ** (1 / TOK_POW), CM_MAX * torch.rand(1, generator=gen).item() ** (1 / CM_POW)
    u = F.normalize(torch.randn(9, generator=gen), dim=0).to(dev); c = r_c * u
    s = F.normalize((mu.reshape(-1) + (c * sig) @ Vg[:9]).reshape(50, 256), dim=-1)
    z = torch.randn(50, 256, generator=gen).to(dev)
    d = torch.einsum("kcd,kd->kc", Lh, z); d = F.normalize(d - (d * s).sum(-1, keepdim=True) * s, dim=-1)
    t = math.radians(th_tok); s = math.cos(t) * s + math.sin(t) * d
    dc = U @ F.normalize(torch.randn(128, generator=gen), dim=0).to(dev)
    s = F.normalize(s + math.tan(math.radians(th_cm)) * dc[None], dim=-1)
    return s, {"r_c": r_c, "th_tok": th_tok, "th_cm": th_cm, "c": c.cpu().tolist()}


@torch.no_grad()
def latents(ttl, dp, texts, langs, speed, seed):
    B = len(texts); ids, tm = tts.vectorizer.tokenize(texts, lang_seq=langs); ids, tm = ids.to(dev), tm.to(dev)
    dur = g.dur_predictor.predict(ids, stl_emb=dp.expand(B, -1, -1), txt_msk=tm) / speed
    m = g.get_latent_mask(dur).to(dev)
    z = g.lat_encoder.predict(txt_ids=ids, stl_emb=ttl.expand(B, -1, -1), txt_msk=tm, lat_msk=m, n_steps=10,
                              noise_generator=torch.Generator().manual_seed(seed))
    L = m.sum(-1).reshape(-1).long(); return [z[j, :, :L[j]] for j in range(B)]


t0 = time.time(); i = i0
while n_valid < N_VALID:
    gen = torch.Generator().manual_seed(SEED0 + i); rng = random.Random(i if SEED0 == 10_000_000 else SEED0 + i)
    s, par = sample(gen); vp = rng.choice(tts.voices); dp = presets[vp].dur_prd.to(dev).float()
    ttl = s[None]
    with torch.no_grad():
        zs = latents(ttl, dp, TEXTS, ["en"] * 3, torch.ones(3, device=dev), 0)
        wavs = [to_16k(tts.vocoder.decode(z[None]).reshape(-1).float().clamp(-1, 1).cpu(), 44100) for z in zs]
        hyps = asr(wavs, "en"); w = [error_rates(t, h)[0] for t, h in zip(TEXTS, hyps)]
        ut = [float(mos(x[None].to(dev), 16000).item()) for x in wavs]
    fe = [features(x.numpy()) for x in wavs]; stv = [f["st"][f["voiced"]] for f in fe]
    met = {"wer": float(np.mean(w)), "wer_max": float(np.max(w)), "utmos": float(np.mean(ut)),
           "f0_med": float(np.mean([np.nanmedian(x) for x in stv])),
           "f0_range": float(np.mean([np.nanpercentile(x, 90) - np.nanpercentile(x, 10) for x in stv])),
           "alpha": float(np.mean([np.nanmean(f["alpha"][f["voiced"]]) for f in fe]))}
    pros = all(BOUNDS[f][0] <= met[f] <= BOUNDS[f][1] for f in BOUNDS if not np.isnan(met[f]))
    valid = met["wer"] <= 0.10 and met["wer_max"] <= 0.25 and met["utmos"] >= UT_MIN and pros
    vid = f"{PFX}{i:06d}"
    if valid:
        langs = [rng.choice(LANGS) for _ in range(N_EXTRA)]; texts = [rng.choice(PROMPTS[l]) for l in langs]
        speed = torch.tensor([rng.uniform(0.85, 1.2) for _ in range(N_EXTRA)], device=dev)
        extra = latents(ttl, dp, texts, langs, speed, rng.randrange(2 ** 31))
        clips = [{"z": z.half().cpu(), "text": t, "lang": "en", "speed": 1.0} for z, t in zip(zs, TEXTS)] + \
                [{"z": z.half().cpu(), "text": t, "lang": l, "speed": float(sp)} for z, t, l, sp in zip(extra, texts, langs, speed)]
        torch.save({"ttl": s.half().cpu(), "dp": dp.reshape(8, 16).half().cpu(), "dp_voice": vp}, f"{OUT}/styles/{vid}.pt")
        torch.save(clips, f"{OUT}/lat/{vid}.pt"); n_valid += 1
    open(VJ, "a").write(json.dumps({"id": vid, "valid": valid, "prosody_ok": pros, "dp_voice": vp, **par, **met}) + "\n")
    if i % 200 == 0:
        print(f"[{i}] valid {n_valid}/{N_VALID} (rate {n_valid / (i + 1):.2f}) {time.time() - t0:.0f}s", flush=True)
    i += 1
print("DONE", n_valid, "valid of", i, flush=True)
