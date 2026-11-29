"""Guarded search toward real speakers in a structured style space.

style(c, g) = renorm_tokens( renorm_tokens(mu + (c*sigma) @ V9) + U128 @ g )
  c : 9 preset-span coordinates (preset sigma units), g : common-mode shift over the 128
  identity-carrying cm directions (cm_basis.pt ranks 0-127); the same shift on every token,
  so clone groups stay tied.
Loss: VoiceRefiner speaker terms (x-vector, WavLM timbre/texture, pitch autocorr) + content term
vs the starting style + hinge on differentiable UTMOS (penalty below 4.0 only).
Guard: every CHECK steps, 3 held-out sentences -> WER (Whisper) and UTMOS; only valid checkpoints
(WER<=0.10, max<=0.25, UTMOS>=max(3.5, start-0.5)) compete; the best by WavLM-SV to the reference wins.
Evaluation: WavLM-SV to two OTHER clips of the speaker, WER, UTMOS, tilt, F0; baselines: encoder
clone, standard refine_voice, best start candidate (preset or span sample).
Per-speaker results -> guided/<corpus>_<speaker>.pt (resumable).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from _paths import ROOT, DATA, UTMOS_REPO, V1, V2  # noqa: E402,F401
import collections, json, math, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F, torchaudio
pass  # (the package is installed)
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
from open_supertonic_tts import OpenSupertonicTTS
from open_supertonic_tts.refine import VoiceRefiner, REFINE_TEXTS
from open_supertonic_tts.training.eval_style import SpeakerVerifier, Transcriber, to_16k, error_rates
from analyze import features

W = f"{ROOT}"; dev = "cuda"; OUT = f"{D}/guided"; os.makedirs(OUT, exist_ok=True)
CHECK = ["Please call Stella and ask her to bring these things with her from the store.",
         "Did you really think it would be that easy? I certainly did not!",
         "When the sunlight strikes raindrops in the air, they act as a prism and form a rainbow."]
STEPS, EVERY, LR_C, LR_G, UT_FLOOR, LAM_UT, LAM_CONTENT, G_MAX = 200, 20, 0.05, 2e-3, 4.0, 2.0, 2.0, 0.35
ONLY = int(sys.argv[1]) if len(sys.argv) > 1 else None

tts = OpenSupertonicTTS.from_dir(V1, device=dev)
ref = VoiceRefiner(tts); sv = SpeakerVerifier(device=dev); asr = Transcriber(device=dev)
REPO = f"{UTMOS_REPO}"
mos = torch.hub.load(REPO, "utmos22_strong", source="local", pretrained=False)
mos.load_state_dict(torch.load(f"{REPO}/utmos22_strong.pt", map_location="cpu")); mos = mos.eval().to(dev).requires_grad_(False)
for m in (tts.generator, tts.vocoder): m.requires_grad_(False)
presets = {v: tts.load_voice(v) for v in tts.voices}; SHAPE = presets["F1"].ttl_enc.shape
P = torch.stack([presets[v].ttl_enc.float().reshape(50, 256) for v in tts.voices]).to(dev)
mu = P.mean(0); _, _, Vg = torch.linalg.svd((P - mu).reshape(10, -1), full_matrices=False); V9 = Vg[:9]
coords = (P - mu).reshape(10, -1) @ V9.T; sig = coords.std(0)
U = torch.load(f"{D}/cm_basis.pt")["U"][:, :128].to(dev)                        # (256,128)

def build(c, g):
    s = F.normalize((mu.reshape(-1) + (c * sig) @ V9).reshape(50, 256), dim=-1)
    return F.normalize(s + (U @ g)[None], dim=-1)

# start candidates: presets + valid span samples (WavLM-SV embeddings over CHECK sentences)
cands = [(coords[i] / sig, F.normalize(torch.from_numpy(np.load(f"{D}/walk_emb/base_{v}.npy")).mean(0), dim=0)) for i, v in enumerate(tts.voices)]
for l in open(f"{D}/samples.jsonl"):
    s = json.loads(l)
    if s["wer"] <= 0.10 and s["wer_max"] <= 0.25 and s["utmos"] >= 3.5:
        cands.append((torch.tensor(s["c"], device=dev), torch.tensor(s["emb"])))
CE = torch.stack([e for _, e in cands])

# speakers
rows = [json.loads(l) for l in open(f"{W}/tts_datasets/dataset.jsonl")]
by = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    if r.get("lang", "en") == "en": by[r["corpus"]][r["speaker"]].append(r)
held = json.load(open(f"{W}/tts_datasets/style_eval/heldout_speakers.json"))
held = [s for s in (held["speakers"] if isinstance(held, dict) else held) if "vctk" in s]
vtrain = sorted({json.loads(l)["speaker"] for l in open(f"{W}/tts_datasets/style_train_distill/latents_short_deg.jsonl") if '"vctk"' in l})
def pick(corpus, n, rng, pool=None):
    spk = pool if pool is not None else sorted(by[corpus]); spk = [s for s in spk if s in by[corpus] and len(by[corpus][s]) >= 5]
    rng.shuffle(spk); return [(corpus, s) for s in spk[:n]]
rng = random.Random(0)
vctk_keys = {s.split("/")[-1]: s for s in by["vctk"]}
SPK = [("vctk", vctk_keys.get(s.split("/")[-1], s)) for s in held][:8] + pick("vctk", 8, rng, [vctk_keys.get(s.split("/")[-1], s) for s in vtrain]) \
    + pick("libriTTS", 10, rng) + pick("hi_fi_tts", 5, rng) + pick("ears", 5, rng) + pick("daps", 4, rng)
N_FIRST = len(SPK)
if os.environ.get("SCALE"):
    rng2 = random.Random(123); taken = {x[1] for x in SPK}
    def pick2(corpus, n):
        spk = [x for x in sorted(by[corpus]) if x not in taken and len(by[corpus][x]) >= 5]; rng2.shuffle(spk); return [(corpus, x) for x in spk[:n]]
    SPK = SPK + pick2("libriTTS", 140) + pick2("vctk", 40) + pick2("ears", 10) + pick2("daps", 10)

if os.environ.get("MORE"):                                  # extend with more English speakers, never the held-out eval speakers
    hall = json.load(open(f"{W}/tts_datasets/style_eval/heldout_speakers.json")); hall = hall["speakers"] if isinstance(hall, dict) else hall
    hnames = {h.split("/")[-1] for h in hall}; taken = {x[1] for x in SPK}; rng3 = random.Random(456); n = int(os.environ["MORE"])
    def pick3(corpus, k):
        spk = [x for x in sorted(by[corpus]) if x not in taken and x.split("/")[-1] not in hnames and len(by[corpus][x]) >= 5]
        rng3.shuffle(spk); return [(corpus, x) for x in spk[:k]]
    SPK = SPK + pick3("vctk", n // 10) + pick3("ears", n // 20) + pick3("hi_fi_tts", n // 40) + pick3("libriTTS", n)
    print("speakers to search:", len(SPK), flush=True)
if os.environ.get("MORE2"):                                 # "corpus:k,..." (k = 'all'); never held-out eval speakers; resumable
    hall = json.load(open(f"{W}/tts_datasets/style_eval/heldout_speakers.json")); hall = hall["speakers"] if isinstance(hall, dict) else hall
    hnames = {h.split("/")[-1] for h in hall}; taken = {x[1] for x in SPK}; rng4 = random.Random(789)
    for item in os.environ["MORE2"].split(","):
        corpus, k = item.split(":")
        spk = [x for x in sorted(by[corpus]) if x not in taken and x.split("/")[-1] not in hnames and len(by[corpus][x]) >= 5
               and not os.path.exists(f"{OUT}/{corpus}_{x.replace('/', '_')}.pt")]
        rng4.shuffle(spk); SPK = SPK + [(corpus, x) for x in (spk if k == "all" else spk[:int(k)])]
    print("speakers to search:", len(SPK), flush=True)

def load(p):
    p = p if os.path.isabs(p) else os.path.join(W, p)
    x = torch.load(p, map_location="cpu"); x = x if torch.is_tensor(x) else x["audio"]; return x.float().reshape(-1)

def clips(corpus, s):
    rr = list(by[corpus][s]); random.Random(1).shuffle(rr)
    xs = []
    for r in rr[:30]:
        x = load(r["audio_path"])
        if 2 * 44100 <= x.numel() <= (15 if corpus in ('ears', 'daps') else 9) * 44100: xs.append(x)
        if len(xs) >= 4: break
    if len(xs) < 4: return None
    return torch.cat([xs[0], torch.zeros(4410), xs[1]]), xs[2:4]

@torch.no_grad()
def evaluate(stl, dur, eref):
    st = type(presets["F1"])(ttl_enc=stl.reshape(SHAPE).float(), dur_prd=dur)
    wavs = [to_16k(tts.synthesize(t, voice=st, seed=0), 44100) for t in CHECK]
    hyps = asr(wavs, "en"); w = [error_rates(t, h)[0] for t, h in zip(CHECK, hyps)]
    u = [float(mos(x[None].to(dev), 16000).item()) for x in wavs]
    e = F.normalize(torch.stack([sv.embed(x).cpu() for x in wavs]).mean(0), dim=0)
    fe = [features(x.numpy()) for x in wavs]
    return {"wer": float(np.mean(w)), "wer_max": float(np.max(w)), "utmos": float(np.mean(u)),
            "sim": {k: float(e @ v) for k, v in eref.items()}, "emb": e,
            "alpha": float(np.mean([np.nanmean(f["alpha"][f["voiced"]]) for f in fe])),
            "f0": float(np.mean([np.nanmedian(f["st"][f["voiced"]]) for f in fe]))}

ok = lambda m, u0: m["wer"] <= 0.10 and m["wer_max"] <= 0.25 and m["utmos"] >= max(3.5, u0 - 0.5)

for si, (corpus, s) in enumerate(SPK):
    if ONLY is not None and si != ONLY: continue
    tag = f"{corpus}_{s.replace('/', '_')}"; path = f"{OUT}/{tag}.pt"
    if os.path.exists(path): continue
    cl = clips(corpus, s)
    if cl is None: print("skip", tag, flush=True); continue
    t0 = time.time(); refx, evalx = cl
    eref = {"ref": F.normalize(sv.embed(to_16k(refx, 44100)).cpu(), dim=0),
            "heldout": F.normalize(torch.stack([sv.embed(to_16k(x, 44100)).cpu() for x in evalx]).mean(0), dim=0)}
    ffr = [features(to_16k(x, 44100).numpy()) for x in [refx] + evalx]
    real = {"alpha": float(np.mean([np.nanmean(f["alpha"][f["voiced"]]) for f in ffr])), "f0": float(np.mean([np.nanmedian(f["st"][f["voiced"]]) for f in ffr]))}
    enc = tts.clone_voice(refx, sample_rate=44100); dur = enc.dur_prd
    res = {"corpus": corpus, "speaker": s, "real": real}
    res["enc"] = evaluate(enc.ttl_enc.to(dev).reshape(50, 256), dur, eref)
    if si < N_FIRST:
        rv = tts.refine_voice(enc, refx, 44100); res["refine"] = evaluate(rv.ttl_enc.to(dev).reshape(50, 256), dur, eref)
    j = int((CE @ eref["ref"]).argmax()); c0 = cands[j][0].clone().to(dev)
    st0 = build(c0, torch.zeros(128, device=dev)); res["start"] = evaluate(st0, dur, eref); res["start_idx"] = j
    # ---- guarded search
    tgt = ref._features(torchaudio.functional.resample(refx.reshape(1, -1), 44100, 16000).to(dev))
    c = torch.nn.Parameter(c0.clone()); g = torch.nn.Parameter(torch.zeros(128, device=dev))
    opt = torch.optim.Adam([{"params": [c], "lr": LR_C}, {"params": [g], "lr": LR_G}])
    rr = random.Random(0); best = (res["start"]["sim"]["ref"], st0.detach().clone(), c0.clone(), torch.zeros(128), 0, res["start"])
    u0 = res["start"]["utmos"]; traj = []
    dur_dev = dur.to(dev).float()
    for step in range(1, STEPS + 1):
        with torch.enable_grad():
            stl = build(c, g)[None]
            text, ns = rr.choice(REFINE_TEXTS["en"]), rr.randrange(2 ** 31)
            with torch.no_grad():
                content0 = ref._features(ref._synthesize(st0[None], dur_dev, text, "en", 10, None, ns))["content"]
            wav16 = ref._synthesize(stl, dur_dev, text, "en", 10, None, ns)
            f = ref._features(wav16)
            T = min(f["content"].size(0), content0.size(0))
            l_content = (1 - F.cosine_similarity(f["content"][:T], content0[:T], dim=-1)).mean()
            l_sv = 1 - (f["xvec"] * tgt["xvec"]).sum()
            l_tim = 1 - F.cosine_similarity(f["timbre"], tgt["timbre"], dim=0)
            l_tex = 1 - F.cosine_similarity(f["texture"], tgt["texture"], dim=0)
            l_pitch = (f["pitch"] - tgt["pitch"]).abs().mean()
            with torch.backends.cudnn.flags(enabled=False):
                ut = mos(wav16, 16000).mean()
            loss = l_sv + l_tim + 0.5 * l_tex + l_pitch + LAM_CONTENT * l_content + LAM_UT * F.relu(UT_FLOOR - ut)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            with torch.no_grad():
                if g.norm() > G_MAX: g.mul_(G_MAX / g.norm())
        if step % EVERY == 0:
            stc = build(c, g).detach(); m = evaluate(stc, dur, eref)
            valid = ok(m, u0); traj.append({"step": step, "valid": valid, "wer": m["wer"], "utmos": m["utmos"], "sim_ref": m["sim"]["ref"],
                                            "g_norm": float(g.norm()), "c_shift": float((c - c0).norm()), "ut_train": float(ut.detach())})
            if valid and m["sim"]["ref"] > best[0]:
                best = (m["sim"]["ref"], stc.clone(), c.detach().clone(), g.detach().cpu().clone(), step, m)
    res["search"] = best[5]; res["search_step"] = best[4]; res["traj"] = traj
    res["c0"] = c0.cpu(); res["c"] = best[2].cpu(); res["g"] = best[3]; res["style"] = best[1].cpu()
    res["search"] = dict(res["search"])
    for k in [k for k in ["enc", "refine", "start", "search"] if k in res]:
        if torch.is_tensor(res[k]["emb"]): res[k]["emb"] = res[k]["emb"].numpy()
    torch.save(res, path)
    fmt = lambda k: f"{k} {res[k]['sim']['heldout']:.3f}/{res[k]['wer']:.2f}/{res[k]['utmos']:.2f}"
    print(f"[{si + 1}/{len(SPK)}] {tag}: " + "  ".join(fmt(k) for k in ["enc", "refine", "start", "search"] if k in res) +
          f"  (best step {best[4]}, |g| {best[3].norm():.2f}) {time.time() - t0:.0f}s", flush=True)
print("DONE", flush=True)
