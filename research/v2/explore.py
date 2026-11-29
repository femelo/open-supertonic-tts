"""Boundary mapping of the TTL style space (TTL only; the DP style stays the anchor's).

Families of walks (every token kept unit-norm):
  global  : s = renorm(anchor + lam * sigma_k * v_k), v_k = k-th preset PC (flattened), k < 9,
            lam in +-{0.5,1,2,3,4,6}; anchors = all 10 presets.
  token   : rotate one token toward u by angle theta (other 49 fixed), u = per-token preset PC
            (top 3), both signs, theta in {10,20,30,45,60,90} deg; top-10 sensitive tokens;
            anchors F2, M2.
  control : same, u = top eigenvector of the token's first-layer metric ("sens") or a random
            direction drawn from its 64 least-sensitive eigenvectors ("lowsens"); one sign.
Per clip: WER (Whisper), UTMOS, SV drift vs the anchor's unperturbed clip (same text, seed),
F0 median / p10-p90 range (st), spectral tilt (alpha), CPP. SV embeddings saved for later.
Resumable: rows appended to walks.jsonl, done keys skipped.

    python explore.py [--limit N] [--family global|token|control]
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from _paths import ROOT, DATA, UTMOS_REPO, V1, V2  # noqa: E402,F401
import argparse, json, math, os, sys, time
import numpy as np, torch
import torch.nn.functional as F
pass  # (the package is installed)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prosody"))
from open_supertonic_tts import OpenSupertonicTTS
from open_supertonic_tts.training.eval_style import SpeakerVerifier, Transcriber, to_16k, error_rates
from analyze import features

D = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--family", default="")
args = ap.parse_args()
dev = "cuda"
TEXTS = ["Please call Stella and ask her to bring these things with her from the store.",
         "Did you really think it would be that easy? I certainly did not!",
         "When the sunlight strikes raindrops in the air, they act as a prism and form a rainbow."]
SEED = 0

tts = OpenSupertonicTTS.from_dir(V1, device=dev)
sv = SpeakerVerifier(device=dev); asr = Transcriber(device=dev)
REPO = f"{UTMOS_REPO}"
mos = torch.hub.load(REPO, "utmos22_strong", source="local", pretrained=False)
mos.load_state_dict(torch.load(f"{REPO}/utmos22_strong.pt", map_location="cpu")); mos = mos.eval().to(dev)
presets = {v: tts.load_voice(v) for v in tts.voices}
SHAPE = presets["F1"].ttl_enc.shape
Style = type(presets["F1"])
P = torch.stack([presets[v].ttl_enc.float().reshape(50, 256) for v in tts.voices]).to(dev)       # (10,50,256)
M = torch.load(f"{D}/metric.pt")["M"].to(dev)
sens = M.diagonal(dim1=1, dim2=2).sum(-1)
TOP = torch.argsort(-sens)[:10].tolist()

# global preset PCs
mu = P.mean(0)
_, Sg, Vg = torch.linalg.svd((P - mu).reshape(10, -1), full_matrices=False)
coords = (P - mu).reshape(10, -1) @ Vg[:9].T                                    # (10,9)
sig = coords.std(0)
# per-token preset PCs and metric eigenvectors
tok_pc = {i: torch.linalg.svd(P[:, i] - P[:, i].mean(0), full_matrices=False)[2][:3] for i in TOP}
g = torch.Generator(device="cpu").manual_seed(0)
tok_ctrl = {}
for i in TOP:
    ev, U = torch.linalg.eigh(M[i])
    low = U[:, :64] @ F.normalize(torch.randn(64, generator=g), dim=0).to(dev)
    tok_ctrl[i] = {"sens": U[:, -1], "lowsens": low}


def rotate(tok, u, deg):
    u = u - (u @ tok) * tok; u = F.normalize(u, dim=0)
    th = math.radians(deg)
    return math.cos(th) * tok + math.sin(th) * u


def jobs():
    for a in tts.voices:                                                       # baselines
        yield {"family": "base", "anchor": a}
    if args.family in ("", "global"):
        for a in tts.voices:
            for k in range(9):
                for lam in [-6, -4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4, 6]:
                    yield {"family": "global", "anchor": a, "pc": k, "lam": lam}
    if args.family in ("", "token"):
        for a in ["F2", "M2"]:
            for i in TOP:
                for k in range(3):
                    for sgn in [1, -1]:
                        for deg in [10, 20, 30, 45, 60, 90]:
                            yield {"family": "token", "anchor": a, "token": i, "pc": k, "sign": sgn, "deg": deg}
    if args.family in ("", "control"):
        for a in ["F2", "M2"]:
            for i in TOP:
                for kind in ["sens", "lowsens"]:
                    for deg in [10, 20, 30, 45, 60, 90]:
                        yield {"family": "control", "anchor": a, "token": i, "kind": kind, "deg": deg}


def style_for(j):
    s = presets[j["anchor"]].ttl_enc.float().reshape(50, 256).to(dev).clone()
    if j["family"] == "global":
        s = F.normalize(s + (j["lam"] * sig[j["pc"]] * Vg[j["pc"]]).reshape(50, 256), dim=-1)
    elif j["family"] == "token":
        s[j["token"]] = rotate(s[j["token"]], j["sign"] * tok_pc[j["token"]][j["pc"]], j["deg"])
    elif j["family"] == "control":
        s[j["token"]] = rotate(s[j["token"]], tok_ctrl[j["token"]][j["kind"]], j["deg"])
    return Style(ttl_enc=s.reshape(SHAPE), dur_prd=presets[j["anchor"]].dur_prd)


import hashlib
key = lambda j: json.dumps(j, sort_keys=True)
hid = lambda j: hashlib.md5(key(j).encode()).hexdigest()[:16]
out_path = f"{D}/walks.jsonl"; emb_dir = f"{D}/walk_emb"; os.makedirs(emb_dir, exist_ok=True)
done = {key(json.loads(l)["job"]) for l in open(out_path)} if os.path.exists(out_path) else set()
base_emb = {}
for f in os.listdir(emb_dir):
    if f.startswith("base_"):
        base_emb[f[5:-4]] = torch.from_numpy(np.load(f"{emb_dir}/{f}")).to(dev)
all_jobs = list(jobs()); todo = [j for j in all_jobs if key(j) not in done]
if args.limit: todo = todo[:args.limit]
print(f"{len(all_jobs)} jobs, {len(todo)} to do; top tokens {TOP}; preset PC sigma {sig.cpu().numpy().round(3)}", flush=True)
t0 = time.time()
with open(out_path, "a") as fo:
    for n, j in enumerate(todo):
        st = style_for(j)
        with torch.no_grad():
            wavs = [to_16k(tts.synthesize(t, voice=st, seed=SEED), 44100) for t in TEXTS]
            hyps = asr(wavs, "en")
            embs = torch.stack([sv.embed(w).to(dev) for w in wavs])                 # (3, d)
            u = [float(mos(w[None].to(dev), 16000).item()) for w in wavs]
        if j["family"] == "base":
            base_emb[j["anchor"]] = embs; np.save(f"{emb_dir}/base_{j['anchor']}.npy", embs.cpu().numpy())
        drift = 1 - (embs * base_emb[j["anchor"]]).sum(-1)
        fe = [features(w.numpy()) for w in wavs]
        st_ = [f["st"][f["voiced"]] for f in fe]
        row = {"job": j,
               "wer": float(np.mean([error_rates(t, h)[0] for t, h in zip(TEXTS, hyps)])),
               "wer_max": float(np.max([error_rates(t, h)[0] for t, h in zip(TEXTS, hyps)])),
               "utmos": float(np.mean(u)), "drift": float(drift.mean()),
               "f0_med": float(np.mean([np.nanmedian(x) for x in st_])),
               "f0_range": float(np.mean([np.nanpercentile(x, 90) - np.nanpercentile(x, 10) for x in st_])),
               "alpha": float(np.mean([np.nanmean(f["alpha"][f["voiced"]]) for f in fe])),
               "cpp": float(np.mean([np.nanmean(f["cpp"][f["voiced"]]) for f in fe])),
               "dur": float(np.mean([len(w) / 16000 for w in wavs]))}
        np.save(f"{emb_dir}/{hid(j)}.npy", embs.mean(0).cpu().numpy()); row["emb"] = hid(j)
        fo.write(json.dumps(row) + "\n"); fo.flush()
        if n % 50 == 0:
            el = time.time() - t0
            print(f"{n}/{len(todo)}  {el:.0f}s  eta {el / (n + 1) * (len(todo) - n - 1) / 60:.0f} min", flush=True)
print("DONE", flush=True)
