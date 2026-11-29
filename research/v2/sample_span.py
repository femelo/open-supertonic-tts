"""Joint sampling inside the preset span: s = renorm(mu + sum_k c_k v_k), c_k ~ N(0, (k_scale*sigma_k)^2).
DP style = that of the preset nearest in span coordinates."""
import json, os, sys
import numpy as np, torch, torch.nn.functional as F
sys.argv = [sys.argv[0], "--limit", "1"]                    # reuse explore.py's setup without running its loop
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "explore.py")).read().split("key = lambda")[0]
exec(src)
OUTS = f"{D}/samples.jsonl"
rng = torch.Generator().manual_seed(1)
base_e = torch.stack([torch.from_numpy(np.load(f"{D}/walk_emb/base_{a}.npy")).mean(0) for a in tts.voices]).to(dev)
base_e = F.normalize(base_e, dim=-1)
with open(OUTS, "w") as fo:
    for scale in [1, 2, 3]:
        for n in range(100):
            c = torch.randn(9, generator=rng).to(dev) * sig * scale
            s = F.normalize((mu.reshape(-1) + c @ Vg[:9]).reshape(50, 256), dim=-1)
            near = int(torch.cdist(c[None], coords).argmin())
            st = Style(ttl_enc=s.reshape(SHAPE), dur_prd=presets[tts.voices[near]].dur_prd)
            with torch.no_grad():
                wavs = [to_16k(tts.synthesize(t, voice=st, seed=SEED), 44100) for t in TEXTS]
                hyps = asr(wavs, "en"); embs = torch.stack([sv.embed(w).to(dev) for w in wavs])
                u = [float(mos(w[None].to(dev), 16000).item()) for w in wavs]
            e = F.normalize(embs.mean(0), dim=0)
            fe = [features(w.numpy()) for w in wavs]; st_ = [f["st"][f["voiced"]] for f in fe]
            w_ = [error_rates(t, h)[0] for t, h in zip(TEXTS, hyps)]
            fo.write(json.dumps({"scale": scale, "c": (c / sig).tolist(), "near": tts.voices[near],
                "wer": float(np.mean(w_)), "wer_max": float(np.max(w_)), "utmos": float(np.mean(u)),
                "max_cos_preset": float((base_e @ e).max()), "emb": e.cpu().tolist(),
                "f0_med": float(np.mean([np.nanmedian(x) for x in st_])),
                "f0_range": float(np.mean([np.nanpercentile(x, 90) - np.nanpercentile(x, 10) for x in st_])),
                "alpha": float(np.mean([np.nanmean(f["alpha"][f["voiced"]]) for f in fe]))}) + "\n"); fo.flush()
        print("scale", scale, "done", flush=True)
