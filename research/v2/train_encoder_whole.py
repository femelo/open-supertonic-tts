"""Speech encoder -> true VFE latents, trained on audio decoded on the fly from the whole-valid-space set.

distill : L1 between encoder(mel(decoder(z_vfe))) and z_vfe, z_vfe from golden_whole (19.5k train voices x 13 clips)
          (+ optionally the old 50k golden set with stored mels, weight GOLD_FRAC)
recon   : multi-resolution STFT of decoder(encoder(real mel)) vs real audio (style_train)
moment  : per-base-channel mean/std of real-speech latents -> targets. MOMENTS=vfe (default): moments of the
          whole-space VFE latents themselves; MOMENTS=unit: mean 0 / std 0.25 (the old recipe).
Audio of a synthetic clip = frozen decoder on the FULL clip, peak-normalised, SpeechPreprocessor mel
(identical to generate_golden_dataset), then an aligned crop of FRAMES mel frames.
Eval: whole-space val (500 held-out voices, same split as train_style_metric.py), old golden val, real recon /
moments, and per-base-channel std ratio encoder/VFE on whole val (the 6 'shrunk' channels).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from _paths import ROOT, DATA, UTMOS_REPO, V1, V2  # noqa: E402,F401
import copy, json, math, os, random, sys, time
import numpy as np, torch
pass  # (the package is installed)
from torch.utils.data import DataLoader
from open_supertonic_tts.models.modules.losses import MultiResolutionSTFTLoss
from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechDecoder, SpeechPreprocessor
from open_supertonic_tts.models.modules.text_to_latent_encoding.temporal_compressor import TemporalLatentCompressor
from open_supertonic_tts.training.train_style_encoders import _load_speech_encoder
from open_supertonic_tts.training.train_encoder_distill import GoldenPairs, RealCrops, _collate, _loop, _channel_moments, KC

E = os.environ.get
W, R = f"{ROOT}/tts_datasets", f"{V1}/pt"
OUT = E("OUT", f"{ROOT}/runs/encoder_whole"); os.makedirs(OUT, exist_ok=True)
STEPS, EVAL, FR, BS, BR = int(E("STEPS", 30000)), int(E("EVAL", 1000)), int(E("FRAMES", 192)), int(E("BS", 16)), int(E("BR", 16))
LR, LD, LRC, LM, GOLD_FRAC = float(E("LR", 1e-4)), float(E("L_DISTILL", 1)), float(E("L_RECON", 1)), float(E("L_MOMENT", 10)), float(E("GOLD_FRAC", 0))
MOM = E("MOMENTS", "vfe"); dev = "cuda"; random.seed(0); torch.manual_seed(0)
comp = TemporalLatentCompressor(input_dim=24, output_dim=144)
dec = SpeechDecoder.load(f"{R}/vocoder.pt").to(dev).eval().requires_grad_(False)
pre = SpeechPreprocessor(sample_rate=44100).to(dev).eval()
enc = _load_speech_encoder(E("INIT", f"{R}/speech-encoder.pt")).to(dev); enc.train(); enc.norm.eval()
stft = MultiResolutionSTFTLoss().to(dev)

# ---- real + old golden
real = [json.loads(l) for l in open(f"{W}/style_train/style_train.jsonl")]
for r in real:
    for k in ("audio_path", "spect_path"):
        if not r[k].startswith("/"): r[k] = f"{ROOT}/{r[k]}"
real = [r for r in real if r.get("duration", 0) * 44100 / 512 >= FR + KC]; random.Random(1).shuffle(real)
r_val, r_tr = real[:300], real[300:]
gold = [json.loads(l) for l in open(f"{W}/golden/golden_dataset.jsonl")]; random.Random(0).shuffle(gold)
g_val, g_tr = gold[:1000], gold[1000:]
mk = lambda ds, b: DataLoader(ds, batch_size=b, shuffle=True, num_workers=6, collate_fn=_collate, drop_last=True, persistent_workers=True)
real_it = _loop(mk(RealCrops(r_tr, FR), BR))
gold_it = _loop(mk(GoldenPairs(g_tr, FR), max(1, round(BS * GOLD_FRAC)))) if GOLD_FRAC > 0 else None
random.seed(2); real_val = DataLoader([RealCrops(r_val, FR)[i] for i in range(len(r_val))], batch_size=16, collate_fn=_collate)
golden_val = DataLoader(GoldenPairs(g_val, None), batch_size=1, num_workers=4)


next(real_it)                                                       # start loader workers before the big caches are loaded
if gold_it: next(gold_it)

# ---- whole-space clips (same voice split as the style trainer)
C = torch.load(f"{W}/golden_whole/cache.pt"); ids = sorted(C["ttl"]); random.Random(0).shuffle(ids)
CL = C["clips"]; del C
wv, wt = ids[:500], ids[500:]
pool = [(v, j) for v in wt for j, z in enumerate(CL[v]) if z.size(-1) >= FR // KC]
n_whole = len(pool)                                                 # moment targets from the uniform whole-space set only
EXTRA = [x for x in E("EXTRA", "dense" if E("DENSE") else "").split(",") if x]   # extra generated sets (dense, anchor)
EXW = {}
for nm in EXTRA:                                                    # same 500 held out as the style trainer
    CD = torch.load(f"{DATA}/golden_{nm}/cache.pt")["clips"]
    dv = sorted(CD); random.Random(0).shuffle(dv); dv = dv[500:]
    CL.update({v: CD[v] for v in dv}); n0 = len(pool); pool += [(v, j) for v in dv for j, z in enumerate(CD[v]) if z.size(-1) >= FR // KC]
    EXW[nm] = (n0, len(pool)); del CD
print("extra sets (pool index ranges):", EXW, flush=True)
base = lambda z: comp.decompress(z)[0]                                    # (B,144,T) -> (B,24,6T)
Zs = torch.cat([base(CL[v][j][None].float()) for v, j in random.Random(1).sample(pool[:n_whole], 3000)], -1)[0]
VMU, VSD = Zs.mean(-1).to(dev), Zs.std(-1).to(dev)
if MOM == "unit": TMU, TSD = torch.zeros(24, device=dev), torch.full((24,), 0.25, device=dev)
else: TMU, TSD = VMU, VSD
print(f"whole: {len(wt)} train voices / {n_whole} clips (+{len(pool) - n_whole} dense clips), {len(wv)} val voices; VFE base-channel std "
      f"{VSD.min():.3f}..{VSD.max():.3f} (mean {VSD.mean():.3f}), |mean| {VMU.abs().mean():.3f}; moment targets = {MOM}", flush=True)


@torch.no_grad()
def synth_mel(z):                       # z (144,L) fp16 -> mel (228, T) aligned with z
    a = dec.decode(z[None].float().to(dev)).reshape(1, -1)
    a = a / a.abs().max().clamp(min=1e-6)
    m = pre(a)[0]; T = min(m.size(-1) // KC, z.size(-1)) * KC
    return m[:, :T], z[:, :T // KC].float().to(dev)


def synth_batch(rng, n):
    M, Z = [], []
    ov = E("OVER")
    if ov:
        nm, fr = ov.split(":"); a, b = EXW[nm]
        pick = lambda: pool[rng.randrange(a, b)] if rng.random() < float(fr) else rng.choice(pool)
    else:
        pick = lambda: rng.choice(pool)
    for v, j in (pick() for _ in range(n)):
        m, z = synth_mel(CL[v][j]); T = m.size(-1)
        s = rng.randrange(0, (T - FR) // KC + 1) * KC
        M.append(m[:, s:s + FR]); Z.append(z[:, s // KC:(s + FR) // KC])
    return torch.stack(M), torch.stack(Z)


# ---- fixed whole-space val set (2 clips per val voice, full length)
rv = random.Random(2); WVAL = [synth_mel(CL[v][j]) for v in wv for j in rv.sample(range(len(CL[v])), 2)]
def r2(pairs):
    e = torch.cat([p.reshape(144, -1) for p, _ in pairs], -1); g = torch.cat([t.reshape(144, -1) for _, t in pairs], -1)
    return (1 - ((e - g) ** 2).sum() / ((g - g.mean(1, keepdim=True)) ** 2).sum()).item(), (e - g).abs().mean().item()


@torch.no_grad()
def evaluate():
    enc.eval(); out = {}
    wp = [(comp.compress(enc(m[None]))[0][0, :, :z.size(-1)], z) for m, z in WVAL]
    out["whole_r2"], out["whole_l1"] = r2(wp)
    eb = torch.cat([base(p[None])[0] for p, _ in wp], -1); gb = torch.cat([base(z[None])[0] for _, z in wp], -1)
    ch = 1 - ((eb - gb) ** 2).sum(-1) / ((gb - gb.mean(-1, keepdim=True)) ** 2).sum(-1)
    ratio = eb.std(-1) / gb.std(-1)
    out["whole_ch_r2_min"], out["whole_std_ratio_min"], out["whole_std_ratio_mean"] = ch.min().item(), ratio.min().item(), ratio.mean().item()
    out["_ch_r2"], out["_ratio"] = [round(x, 3) for x in ch.tolist()], [round(x, 3) for x in ratio.tolist()]
    gp = []
    for m, z in golden_val: gp.append((comp.compress(enc(m.to(dev)))[0][0], z[0].to(dev)))
    out["golden_r2"], out["golden_l1"] = r2(gp)
    rec, zs = [], []
    for m, a in real_val:
        z = enc(m.to(dev)); zs.append(z); y = dec(comp.compress(z)[0]); T = min(y.size(-1), a.size(-1))
        rec.append(stft(a.to(dev)[:, :T], y[:, :T]).item())
    mu, sd = _channel_moments(torch.cat(zs))
    out["real_stft"] = float(np.mean(rec)); out["real_std_err_vfe"] = (sd - VSD).abs().mean().item()
    out["real_std_mean"] = sd.mean().item(); out["_real_sd"] = [round(x, 3) for x in sd.tolist()]
    enc.train(); enc.norm.eval(); return out


fmt = lambda m: " ".join(f"{k} {v:.4f}" for k, v in m.items() if not k.startswith("_"))
opt = torch.optim.AdamW(enc.parameters(), lr=LR, betas=(0.8, 0.99), weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
log = open(f"{OUT}/metrics.jsonl", "a")
m = evaluate(); print("step 0", fmt(m), "\n  VFE std", [round(x, 3) for x in VSD.tolist()], "\n  enc/VFE std ratio", m["_ratio"], flush=True)
log.write(json.dumps({"step": 0, **m}) + "\n"); log.flush()
best, rng, t0 = -1e9, random.Random(3), time.time()
for step in range(1, STEPS + 1):
    mel_s, lat_s = synth_batch(rng, BS - (round(BS * GOLD_FRAC) if gold_it else 0))
    if gold_it:
        mg, lg = next(gold_it); mel_s, lat_s = torch.cat([mel_s, mg.to(dev)]), torch.cat([lat_s, lg.to(dev)])
    mel_r, aud_r = next(real_it)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z_s, _ = comp.compress(enc(mel_s)); l_d = (z_s.float() - lat_s).abs().mean()
        z_r = enc(mel_r.to(dev)); y = dec(comp.compress(z_r)[0])
    aud_r = aud_r.to(dev); T = min(y.size(-1), aud_r.size(-1)); l_r = stft(aud_r[:, :T], y[:, :T].float())
    mu, sd = _channel_moments(z_r); l_m = (mu - TMU).pow(2).mean() + (sd - TSD).pow(2).mean()
    loss = LD * l_d + LRC * l_r + LM * l_m
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt.step(); sched.step()
    if step % 200 == 0:
        print(f"step {step} distill {l_d.item():.4f} recon {l_r.item():.4f} moment {l_m.item():.5f} ({(time.time() - t0) / 200:.2f} s/step)", flush=True); t0 = time.time()
    if step % EVAL == 0 or step == STEPS:
        m = evaluate(); print(f"step {step} EVAL", fmt(m), flush=True); log.write(json.dumps({"step": step, **m}) + "\n"); log.flush()
        out = copy.deepcopy(enc).eval().cpu(); torch.save(out, f"{OUT}/speech-encoder-last.pt")
        if m["whole_r2"] > best: best = m["whole_r2"]; torch.save(out, f"{OUT}/speech-encoder-best.pt")
print("final enc/VFE std ratio", m["_ratio"], "\nfinal per-channel R²", m["_ch_r2"], "\nreal std", m["_real_sd"], flush=True)
print("DONE best whole_r2", round(best, 4), flush=True)
