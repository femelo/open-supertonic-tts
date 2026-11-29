"""Self-training pilot: can a guided search STARTED FROM THE STYLE ENCODER'S PREDICTION beat the existing guided target?
Style = renorm(build(c, g) + r), r = s_enc - build(c_e, g_e) fixed (keeps the encoder's per-token detail), so the search
starts exactly at s_enc and moves only span (c) and common-mode (g) coordinates, as the original search did.
Same reference / held-out clips, losses, guard and selection (by SIM to the reference) as guided_search.py.
LibriTTS training speakers (pairs filter passed). Out: self_train_pilot.json
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from _paths import ROOT, DATA, UTMOS_REPO, V1, V2  # noqa: E402,F401
import os, sys
D0 = os.path.dirname(os.path.abspath(__file__)); src = open(f"{D0}/guided_search.py").read()
exec(src[:src.index("for si, (corpus, s) in enumerate(SPK):")])
from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechPreprocessor
pre = SpeechPreprocessor(sample_rate=44100).to(dev); comp = tts.generator.lat_compressor
ldm = lambda p: torch.load(p, weights_only=False, map_location=dev).eval()
SPKE = ldm(f"{ROOT}/runs/encoder_anchor3/speech-encoder-best.pt")
TTLE = ldm(f"{ROOT}/runs/style_metric_r5b_aug/ttl-style-encoder-10k.pt")
PR = torch.load(f"{DATA}/real_guided/pairs_anchor3.pt")["spk"]
N = int(os.environ.get("N", 60))
keys = sorted(k for k, v in PR.items() if v["split"] == "train" and k.startswith("libriTTS/") and v["sim_guided_heldout"] >= 0.8
              and v["sim_guided_heldout"] >= v["sim_enc_heldout"] - 0.02)
random.Random(11).shuffle(keys); keys = keys[:N]


@torch.no_grad()
def style_from(a):
    a = a.to(dev)[None]; a = (a * 0.1 / a.pow(2).mean().sqrt()).clamp(-1, 1)
    z, m = comp(SPKE(pre(a))); return TTLE(z, m)[0].float().reshape(50, 256)


def coords_of(s):
    c = ((s - mu).reshape(-1) @ V9.T) / sig; s0 = F.normalize((mu.reshape(-1) + (c * sig) @ V9).reshape(50, 256), dim=-1)
    return c, (s - s0).mean(0) @ U


rows = []
OUTJ = f"{D0}/self_train_pilot.json"
for ki, key in enumerate(keys):
    corpus, s = key.split("/", 1); cl = clips(corpus, s)
    if cl is None: continue
    t0 = time.time(); refx, evalx = cl
    eref = {"ref": F.normalize(sv.embed(to_16k(refx, 44100)).cpu(), dim=0),
            "heldout": F.normalize(torch.stack([sv.embed(to_16k(x, 44100)).cpu() for x in evalx]).mean(0), dim=0)}
    dur = tts.clone_voice(refx, sample_rate=44100).dur_prd; dur_dev = dur.to(dev).float()
    gold = PR[key]["style"].float().to(dev)
    s_e = style_from(refx); c_e, g_e = coords_of(s_e); r = s_e - build(c_e, g_e)
    mk = lambda c, g: F.normalize(build(c, g) + r, dim=-1)
    row = {"spk": key, "old_guided": evaluate(gold, dur, eref), "enc": evaluate(s_e, dur, eref),
           "proj": evaluate(build(c_e, g_e), dur, eref)}
    st0 = mk(c_e, g_e).detach(); u0 = row["enc"]["utmos"]
    tgt = ref._features(torchaudio.functional.resample(refx.reshape(1, -1), 44100, 16000).to(dev))
    c = torch.nn.Parameter(c_e.clone()); g = torch.nn.Parameter(g_e.clone())
    opt = torch.optim.Adam([{"params": [c], "lr": LR_C}, {"params": [g], "lr": LR_G}])
    rr = random.Random(0); best = (row["enc"]["sim"]["ref"], 0, row["enc"], st0.clone())
    for step in range(1, STEPS + 1):
        with torch.enable_grad():
            stl = mk(c, g)[None]; text, ns = rr.choice(REFINE_TEXTS["en"]), rr.randrange(2 ** 31)
            with torch.no_grad():
                content0 = ref._features(ref._synthesize(st0[None], dur_dev, text, "en", 10, None, ns))["content"]
            wav16 = ref._synthesize(stl, dur_dev, text, "en", 10, None, ns); f = ref._features(wav16)
            T = min(f["content"].size(0), content0.size(0))
            l_content = (1 - F.cosine_similarity(f["content"][:T], content0[:T], dim=-1)).mean()
            with torch.backends.cudnn.flags(enabled=False):
                ut = mos(wav16, 16000).mean()
            loss = (1 - (f["xvec"] * tgt["xvec"]).sum()) + (1 - F.cosine_similarity(f["timbre"], tgt["timbre"], dim=0)) \
                + 0.5 * (1 - F.cosine_similarity(f["texture"], tgt["texture"], dim=0)) + (f["pitch"] - tgt["pitch"]).abs().mean() \
                + LAM_CONTENT * l_content + LAM_UT * F.relu(UT_FLOOR - ut)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            with torch.no_grad():
                dg = g - g_e
                if dg.norm() > G_MAX: g.copy_(g_e + dg * (G_MAX / dg.norm()))
        if step % EVERY == 0:
            stc = mk(c, g).detach(); m = evaluate(stc, dur, eref)
            if ok(m, u0) and m["sim"]["ref"] > best[0]: best = (m["sim"]["ref"], step, m, stc.clone())
    row["new_search"] = best[2]; row["new_step"] = best[1]
    # self-training target rule: better of old guided / new search by SIM to the REFERENCE (no held-out leakage)
    pick_new = row["new_search"]["sim"]["ref"] > row["old_guided"]["sim"]["ref"]
    row["target"] = row["new_search"] if pick_new else row["old_guided"]; row["pick_new"] = pick_new
    for k in ["old_guided", "enc", "proj", "new_search", "target"]: row[k] = {kk: vv for kk, vv in row[k].items() if kk != "emb"}
    rows.append(row); json.dump(rows, open(OUTJ, "w"))
    h = lambda k: row[k]["sim"]["heldout"]
    print(f"[{ki + 1}/{len(keys)}] {key}: old guided {h('old_guided'):.3f}  enc {h('enc'):.3f}  proj {h('proj'):.3f}  "
          f"new {h('new_search'):.3f} (step {best[1]}, wer {row['new_search']['wer']:.2f} ut {row['new_search']['utmos']:.2f})  "
          f"target {'NEW' if pick_new else 'old'} {h('target'):.3f}  {time.time() - t0:.0f}s", flush=True)
H = lambda k: np.mean([r[k]["sim"]["heldout"] for r in rows])
print(f"\n{len(rows)} speakers, SIM to held-out clips: old guided {H('old_guided'):.3f}  enc {H('enc'):.3f}  proj {H('proj'):.3f}  "
      f"new search {H('new_search'):.3f}  self-train target {H('target'):.3f}  (new picked {np.mean([r['pick_new'] for r in rows]):.2f})", flush=True)
