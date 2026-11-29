"""Derived styles around guided (real-speaker) styles: jitter -> validate -> VFE latents. Train speakers only. Resumable.
Guided style = build(c, g) (span coords c, common-mode g). Jitter: c' = c + N(0, s_c²) per coordinate (s_c ~ U(0, S_C)),
g kept, then per-token rotation U(0, TOK)° along N(0, M_i) directions and a cm shift U(0, CM)° (as in the whole-space sampler).
DP style = the speaker's. Validity and latents exactly as gen_whole_space.py (10 VFE steps, 3 check + 10 extra clips).
Out: $OST_DATA/golden_anchor/{voices.jsonl, styles/, lat/}
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from _paths import ROOT, DATA, UTMOS_REPO, V1, V2  # noqa: E402,F401
import sys
sys.argv = sys.argv[:1]
D0 = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
src = open(f"{D0}/gen_whole_space.py").read()
import os; os.environ["OUT"] = f"{DATA}/golden_anchor"
exec(src[:src.index("t0 = time.time(); i = i0")])
K, S_C, TOK, CM = int(os.environ.get("K", 30)), 0.8, 12.0, 5.0
REAL_MIN = float(os.environ.get("REAL_MIN", 0))
PAIRS = torch.load(os.environ.get("PAIRS", f"{DATA}/real_guided/pairs.pt"))["spk"]
done = {r["id"] for r in rows}
build = lambda c, gg: F.normalize(F.normalize((mu.reshape(-1) + (c * sig) @ Vg[:9]).reshape(50, 256), dim=-1) + (U @ gg)[None], dim=-1)
t0 = time.time(); n_new = n_val = 0
for key in sorted(PAIRS):
    P = PAIRS[key]
    if P["split"] != "train": continue
    if REAL_MIN and (P["sim_guided_heldout"] < REAL_MIN or P["sim_guided_heldout"] < P["sim_enc_heldout"] - 0.02): continue
    gr = torch.load(f"{D0}/guided/{key.replace('/', '_', 1).replace('/', '_')}.pt", weights_only=False)
    c, gg = gr["c"].float().to(dev), gr["g"].float().to(dev)
    assert (build(c, gg) - P["style"].float().to(dev)).abs().max() < 5e-3, key
    dp = P["dp"].float().reshape(1, 8, 16).to(dev)
    for k in range(K):
        vid = f"a_{key.replace('/', '_')}_{k:02d}"
        if vid in done: continue
        gen = torch.Generator().manual_seed(__import__("zlib").crc32(vid.encode())); rng = random.Random(vid)
        s_c, th_tok, th_cm = S_C * rng.random(), TOK * rng.random(), CM * rng.random()
        s = build(c + s_c * torch.randn(9, generator=gen).to(dev), gg)
        z = torch.randn(50, 256, generator=gen).to(dev)
        d = torch.einsum("kcd,kd->kc", Lh, z); d = F.normalize(d - (d * s).sum(-1, keepdim=True) * s, dim=-1)
        t = math.radians(th_tok); s = math.cos(t) * s + math.sin(t) * d
        dc = U @ F.normalize(torch.randn(128, generator=gen), dim=0).to(dev)
        s = F.normalize(s + math.tan(math.radians(th_cm)) * dc[None], dim=-1); ttl = s[None]
        with torch.no_grad():
            zs = latents(ttl, dp, TEXTS, ["en"] * 3, torch.ones(3, device=dev), 0)
            wavs = [to_16k(tts.vocoder.decode(zz[None]).reshape(-1).float().clamp(-1, 1).cpu(), 44100) for zz in zs]
            hyps = asr(wavs, "en"); w = [error_rates(tx, h)[0] for tx, h in zip(TEXTS, hyps)]
            ut = [float(mos(x[None].to(dev), 16000).item()) for x in wavs]
            emb = F.normalize(torch.stack([sv.embed(x) for x in wavs]).mean(0), dim=0).cpu()
        fe = [features(x.numpy()) for x in wavs]; stv = [f["st"][f["voiced"]] for f in fe]
        met = {"wer": float(np.mean(w)), "wer_max": float(np.max(w)), "utmos": float(np.mean(ut)),
               "f0_med": float(np.mean([np.nanmedian(x) for x in stv])),
               "f0_range": float(np.mean([np.nanpercentile(x, 90) - np.nanpercentile(x, 10) for x in stv])),
               "alpha": float(np.mean([np.nanmean(f["alpha"][f["voiced"]]) for f in fe])),
               "sim_speaker": float(emb @ P["eval_emb"])}
        pros = all(BOUNDS[f][0] <= met[f] <= BOUNDS[f][1] for f in BOUNDS if not np.isnan(met[f]))
        valid = met["wer"] <= 0.10 and met["wer_max"] <= 0.25 and met["utmos"] >= UT_MIN and pros
        if valid:
            langs = [rng.choice(LANGS) for _ in range(N_EXTRA)]; texts = [rng.choice(PROMPTS[l]) for l in langs]
            speed = torch.tensor([rng.uniform(0.85, 1.2) for _ in range(N_EXTRA)], device=dev)
            extra = latents(ttl, dp, texts, langs, speed, rng.randrange(2 ** 31))
            clips_ = [{"z": zz.half().cpu(), "text": tx, "lang": "en", "speed": 1.0} for zz, tx in zip(zs, TEXTS)] + \
                     [{"z": zz.half().cpu(), "text": tx, "lang": l, "speed": float(sp)} for zz, tx, l, sp in zip(extra, texts, langs, speed)]
            torch.save({"ttl": s.half().cpu(), "dp": dp.reshape(8, 16).half().cpu(), "speaker": key}, f"{OUT}/styles/{vid}.pt")
            torch.save(clips_, f"{OUT}/lat/{vid}.pt"); n_val += 1
        open(VJ, "a").write(json.dumps({"id": vid, "speaker": key, "valid": valid, "prosody_ok": pros, "s_c": s_c, "th_tok": th_tok, "th_cm": th_cm, **met}) + "\n")
        n_new += 1
        if n_new % 200 == 0: print(f"[{n_new}] valid {n_val} ({n_val / n_new:.2f}) {time.time() - t0:.0f}s", flush=True)
print("DONE", n_new, "new,", n_val, "valid", flush=True)
