"""Held-out real speakers (pairs.pt split == eval; never in any training set): SIM of generated speech (2 CHECK
sentences, seed 0) to the speaker's held-out real clips. Systems: release encoders, guided style (oracle-ish),
speech encoder encoder_dense + TTL encoder in TTLS (env TTLS="name=path,..."). Also metric d² to the guided style."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from _paths import ROOT, DATA, UTMOS_REPO, V1, V2  # noqa: E402,F401
import os, sys, glob
D0 = os.path.dirname(os.path.abspath(__file__)); src = open(f"{D0}/guided_search.py").read()
exec(src[:src.index("ok = lambda m, u0:")])
g = tts.generator; le = g.lat_encoder; te = le.text_encoder.speech_prompted_text_encoder; SD = D0
sm = open(f"{D0}/train_style_metric.py").read(); exec(sm[sm.index("CONS = {"):sm.index("# ---- data")])
from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechPreprocessor
pre = SpeechPreprocessor(sample_rate=44100).to(dev); comp = g.lat_compressor
ldm = lambda p: torch.load(p, weights_only=False, map_location=dev).eval()
SPKE = ldm(os.environ.get("SPK", f"{ROOT}/runs/encoder_dense/speech-encoder-best.pt"))
TTLS = {k: ldm(v) for k, v in (x.split("=") for x in os.environ["TTLS"].split(","))}
PR = torch.load(os.environ.get("PAIRS", f"{DATA}/real_guided/pairs.pt"))["spk"]; Sty = type(presets["F1"])

@torch.no_grad()
def style_from(a, enc):
    a = a.to(dev)[None]; a = (a * 0.1 / a.pow(2).mean().sqrt()).clamp(-1, 1)
    z, m = comp(SPKE(pre(a))); return enc(z, m)[0].float()

@torch.no_grad()
def sim(stl, dur, eh):
    st = Sty(ttl_enc=stl.reshape(SHAPE).float().cpu(), dur_prd=dur)
    e = F.normalize(torch.stack([sv.embed(to_16k(tts.synthesize(t, voice=st, seed=0), 44100)).cpu() for t in CHECK[:2]]).mean(0), dim=0)
    return float(e @ eh)

rows = []
for key, P in sorted(PR.items()):
    if P["split"] != "eval": continue
    corpus, spk = key.split("/", 1); cl = clips(corpus, spk)
    if cl is None: continue
    refx, _ = cl; eh = P["eval_emb"]; gs = P["style"].float().to(dev)
    enc = tts.clone_voice(refx, sample_rate=44100); dur = enc.dur_prd
    row = {"spk": key, "corpus": corpus, "release": sim(enc.ttl_enc.to(dev), dur, eh), "guided": sim(gs, dur, eh)}
    for name, m in TTLS.items():
        s = style_from(refx, m); row[name] = sim(s, dur, eh); row[f"d2_{name}"] = metric_d2((s - gs)[None]).item()
    rows.append(row)
json.dump(rows, open(os.environ.get("OUTJ", f"{D0}/eval_real_ft.json"), "w"))
cols = ["release", "guided"] + list(TTLS)
print(f"{len(rows)} held-out real speakers; SIM to their held-out real clips")
for c in cols: print(f"  {c:12s} mean {np.mean([r[c] for r in rows]):.3f}  median {np.median([r[c] for r in rows]):.3f}" +
                    (f"   d² to guided {np.mean([r['d2_' + c] for r in rows]):.3f}" if c in TTLS else ""))
for corp in sorted({r["corpus"] for r in rows}):
    R = [r for r in rows if r["corpus"] == corp]; print(f"  {corp:10s} n={len(R):2d} " + "  ".join(f"{c} {np.mean([r[c] for r in R]):.3f}" for c in cols))
