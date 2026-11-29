"""Dimension-by-dimension sweep of the common-mode TTL subspace.

A common-mode change (same 256-d vector d on every token) passes through every style
attention unchanged (attention weights sum to 1), so its first-layer effect is
content-independent: Delta_c = sum_{h} O_h W_h d. Basis = eigenvectors of
M_cm = sum_c 1/r_c^2 sum_{h,h'} (O_h W_h)^T (O_h' W_h') (largest first).
Each direction k is walked with both signs from 4 anchors: every token rotated by theta
toward the tangent projection of +-v_k; theta in 10,20,30,45; a ray stops at its first
invalid clip. Rows -> cm_sweep.jsonl (resumable)."""
import hashlib, json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.argv = [sys.argv[0]]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "explore.py")).read().split("def jobs():")[0])
torch.set_grad_enabled(False)
S_att = torch.load(f"{D}/metric.pt")["S"]
from collections import OrderedDict
le = tts.generator.lat_encoder; vf = le.vector_field; te = le.text_encoder.speech_prompted_text_encoder
cons = {f"vf{i}": vf.style_attn[i] for i in range(4)} | {"te1": te.attention1, "te2": te.attention2}
Mcm = torch.zeros(256, 256, device=dev)
for name, mod in cons.items():
    r2 = S_att[name]["r2"] / S_att[name]["n"]
    A = sum(mod.out_fc.weight[:, h * 128:(h + 1) * 128] @ mod.W_value.weight[h * 128:(h + 1) * 128] for h in range(2))
    Mcm += A.T @ A / r2
ev, U = torch.linalg.eigh(Mcm); ev, U = ev.flip(0), U.flip(1)
torch.save({"ev": ev.cpu(), "U": U.cpu()}, f"{D}/cm_basis.pt")
print("common-mode metric eigenvalues: top", ev[:5].cpu().numpy().round(3), "median", ev.median().item(), "min", ev[-1].item(), flush=True)
ANCH = ["F1", "F4", "M2", "M4"]; ANG = [10, 20, 30, 45]

def style_for(a, k, sgn, deg):
    s = presets[a].ttl_enc.float().reshape(50, 256).to(dev)
    u = (sgn * U[:, k]).expand(50, 256)
    u = F.normalize(u - (u * s).sum(-1, keepdim=True) * s, dim=-1)
    th = math.radians(deg)
    return Style(ttl_enc=(math.cos(th) * s + math.sin(th) * u).reshape(SHAPE), dur_prd=presets[a].dur_prd)

base_emb = {f[5:-4]: torch.from_numpy(np.load(f"{D}/walk_emb/{f}")).to(dev) for f in os.listdir(f"{D}/walk_emb") if f.startswith("base_")}
bstat = {json.loads(l)["job"]["anchor"]: json.loads(l) for l in open(f"{D}/walks.jsonl") if '"base"' in l}
out = f"{D}/cm_sweep.jsonl"; emb_dir = f"{D}/cm_emb"; os.makedirs(emb_dir, exist_ok=True)
done = {}
if os.path.exists(out):
    for l in open(out):
        r = json.loads(l); done[(r["anchor"], r["k"], r["sign"], r["deg"])] = r
def valid(r):
    return r["wer"] <= 0.10 and r["wer_max"] <= 0.25 and r["utmos"] >= max(3.5, bstat[r["anchor"]]["utmos"] - 0.5)
t0 = time.time(); n = 0
with open(out, "a") as fo:
    for k in range(256):
        for a in ANCH:
            for sgn in [1, -1]:
                for deg in ANG:
                    key = (a, k, sgn, deg)
                    if key in done:
                        if not valid(done[key]): break
                        continue
                    st = style_for(a, k, sgn, deg)
                    wavs = [to_16k(tts.synthesize(t, voice=st, seed=SEED), 44100) for t in TEXTS]
                    hyps = asr(wavs, "en"); embs = torch.stack([sv.embed(w).to(dev) for w in wavs])
                    u = [float(mos(w[None].to(dev), 16000).item()) for w in wavs]
                    fe = [features(w.numpy()) for w in wavs]; st_ = [f["st"][f["voiced"]] for f in fe]
                    w_ = [error_rates(t, h)[0] for t, h in zip(TEXTS, hyps)]
                    r = {"anchor": a, "k": k, "sign": sgn, "deg": deg, "wer": float(np.mean(w_)), "wer_max": float(np.max(w_)),
                         "utmos": float(np.mean(u)), "drift": float((1 - (embs * base_emb[a]).sum(-1)).mean()),
                         "f0_med": float(np.mean([np.nanmedian(x) if len(x) else np.nan for x in st_])),
                         "f0_range": float(np.mean([np.nanpercentile(x, 90) - np.nanpercentile(x, 10) if len(x) > 5 else np.nan for x in st_])),
                         "alpha": float(np.mean([np.nanmean(f["alpha"][f["voiced"]]) if f["voiced"].any() else np.nan for f in fe]))}
                    np.save(f"{emb_dir}/{a}_{k}_{sgn}_{deg}.npy", embs.mean(0).cpu().numpy())
                    fo.write(json.dumps(r) + "\n"); fo.flush(); n += 1
                    if not valid(r): break
        if k % 8 == 7:
            el = time.time() - t0; print(f"dir {k + 1}/256  clips {n}  {el / 60:.1f} min  eta {el / (k + 1) * (255 - k) / 60:.0f} min", flush=True)
print("DONE", flush=True)
