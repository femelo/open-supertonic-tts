"""End-to-end check of a release candidate through the public API (OpenSupertonicTTS.from_dir + clone_voice).
Held-out real speakers (pairs split == eval). Per system: SIM of 2 CHECK sentences (seed 0) to the speaker's held-out
clips, WER and UTMOS over the 3 CHECK sentences.
Systems: v1 = current release folder, v2 = candidate folder, mix = v2 TTL style + v1 DP style.
Out: eval_package.json
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from _paths import ROOT, DATA, UTMOS_REPO, V1, V2  # noqa: E402,F401
import os, sys
D0 = os.path.dirname(os.path.abspath(__file__)); src = open(f"{D0}/guided_search.py").read()
exec(src[:src.index("ok = lambda m, u0:")])
V1 = OpenSupertonicTTS.from_dir(os.environ.get("V1", f"{V1}"), device=dev)
V2 = OpenSupertonicTTS.from_dir(os.environ.get("V2", f"{V2}"), device=dev)
PR = torch.load(os.environ.get("PAIRS", f"{DATA}/real_guided/pairs_anchor3.pt"))["spk"]
Sty = type(presets["F1"])


@torch.no_grad()
def score(st, eh):
    wavs = [to_16k(V1.synthesize(t, voice=st, seed=0), 44100) for t in CHECK]
    hyps = asr(wavs, "en"); w = [error_rates(t, h)[0] for t, h in zip(CHECK, hyps)]
    e = F.normalize(torch.stack([sv.embed(x).cpu() for x in wavs[:2]]).mean(0), dim=0)
    return {"sim": float(e @ eh), "wer": float(np.mean(w)), "utmos": float(np.mean([float(mos(x[None].to(dev), 16000).item()) for x in wavs]))}


rows = []
for key, P in sorted(PR.items()):
    if P["split"] != "eval": continue
    corpus, spk = key.split("/", 1); cl = clips(corpus, spk)
    if cl is None: continue
    refx, _ = cl; eh = P["eval_emb"]
    s1 = V1.clone_voice(refx, sample_rate=44100); s2 = V2.clone_voice(refx, sample_rate=44100)
    row = {"spk": key, "corpus": corpus, "v1": score(s1, eh), "v2": score(s2, eh),
           "mix": score(Sty(ttl_enc=s2.ttl_enc, dur_prd=s1.dur_prd), eh)}
    rows.append(row); json.dump(rows, open(f"{D0}/eval_package.json", "w"))
    if len(rows) % 25 == 0: print(len(rows), "speakers", flush=True)
print(f"{len(rows)} held-out speakers")
for k in ["v1", "v2", "mix"]:
    g = lambda m: np.mean([r[k][m] for r in rows])
    print(f"  {k:4s} SIM {g('sim'):.3f}  WER {g('wer'):.3f}  UTMOS {g('utmos'):.2f}  WER>0.1 {np.mean([r[k]['wer'] > 0.1 for r in rows]):.2f}")
for corp in sorted({r["corpus"] for r in rows}):
    R = [r for r in rows if r["corpus"] == corp]
    print(f"  {corp:10s} n={len(R):3d} " + "  ".join(f"{k} {np.mean([r[k]['sim'] for r in R]):.3f}" for k in ["v1", "v2", "mix"]))
