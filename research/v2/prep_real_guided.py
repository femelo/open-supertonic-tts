"""(real latents, guided style) pairs for every guided-searched speaker. Incremental.
Per speaker: guided style (target), DP style (release encoders on the search reference, as the search used),
speech-encoder (encoder_dense) latents of up to N_CLIPS of the speaker's English clips EXCLUDING the two held-out
evaluation clips of the search, plus those eval clips' SV embedding. Split: held-out list speakers + 15% random -> 'eval'.
Out: $OST_DATA/real_guided/pairs.pt
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from _paths import ROOT, DATA, UTMOS_REPO, V1, V2  # noqa: E402,F401
import os, sys, glob
D0 = os.path.dirname(os.path.abspath(__file__)); src = open(f"{D0}/guided_search.py").read()
exec(src[:src.index("ok = lambda m, u0:")])
from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechPreprocessor
pre = SpeechPreprocessor(sample_rate=44100).to(dev); comp = tts.generator.lat_compressor
SPKE = torch.load(os.environ.get("SPK", f"{ROOT}/runs/encoder_dense/speech-encoder-best.pt"), weights_only=False, map_location=dev).eval()
OUTD = f"{DATA}/real_guided"; os.makedirs(OUTD, exist_ok=True); OUTF = os.environ.get("PAIRS", f"{OUTD}/pairs.pt")
N_CLIPS = 40
P = torch.load(OUTF) if os.path.exists(OUTF) else {"spk": {}}
hall = json.load(open(f"{W}/tts_datasets/style_eval/heldout_speakers.json")); hall = hall["speakers"] if isinstance(hall, dict) else hall
hnames = {h.split("/")[-1] for h in hall}


@torch.no_grad()
def lat(x):
    a = x.to(dev)[None]; a = (a * 0.1 / a.pow(2).mean().sqrt()).clamp(-1, 1)
    return comp(SPKE(pre(a)))[0][0].half().cpu()


AUG = int(os.environ.get("AUG", 0))                           # augmented copies per clip (stored as z_aug; voice-preserving)


def augment(x, rng):                                          # x (T,) 44.1 kHz; EQ tilt, band-limit, reverb, noise
    T = x.numel(); X = torch.fft.rfft(x); f = torch.fft.rfftfreq(T, 1 / 44100).clamp_min(50)
    db = (rng.uniform(-3, 3) * torch.log2(f / 1000)).clamp(-12, 12)
    if rng.random() < 0.3: db = db - 60 * torch.sigmoid((f - rng.uniform(6000, 16000)) / 300)
    y = torch.fft.irfft(X * 10 ** (db / 20), n=T)
    if rng.random() < 0.3:                                    # exponential-decay noise IR
        rt = rng.uniform(0.1, 0.4); n = int(rt * 44100); t = torch.arange(n) / 44100
        g = torch.Generator().manual_seed(rng.randrange(2 ** 31))
        ir = torch.randn(n, generator=g) * torch.exp(-6.9 * t / rt); ir[0] = 0; ir = ir / ir.norm()
        wet = torch.fft.irfft(torch.fft.rfft(y, n=T + n) * torch.fft.rfft(ir, n=T + n), n=T + n)[:T]
        y = y + rng.uniform(0.1, 0.4) * wet * y.norm() / wet.norm().clamp_min(1e-8)
    if rng.random() < 0.5:
        g = torch.Generator().manual_seed(rng.randrange(2 ** 31)); nz = torch.randn(T, generator=g)
        if rng.random() < 0.5: nz = torch.cumsum(nz, 0); nz = nz - nz.mean()               # brown-ish
        snr = rng.uniform(25, 45); y = y + nz * (y.pow(2).mean().sqrt() / nz.pow(2).mean().sqrt()) * 10 ** (-snr / 20)
    return y


n0 = len(P["spk"])
for f in sorted(glob.glob(f"{D0}/guided/*.pt")):
    r = torch.load(f, weights_only=False); key = f"{r['corpus']}/{r['speaker']}"
    if key in P["spk"]: continue
    cl = clips(r["corpus"], r["speaker"])
    if cl is None: continue
    refx, evalx = cl
    enc = tts.clone_voice(refx, sample_rate=44100)
    eh = F.normalize(torch.stack([sv.embed(to_16k(x, 44100)).cpu() for x in evalx]).mean(0), dim=0)
    ev_len = {x.numel() for x in evalx}                                         # exclude the eval clips by length+content
    zs, za = [], []; arng = random.Random(f"aug{key}")
    rr = list(by[r["corpus"]][r["speaker"]]); random.Random(7).shuffle(rr)
    for row in rr:
        x = load(row["audio_path"])
        if x.numel() in ev_len and any(x.numel() == e.numel() and torch.equal(x, e) for e in evalx): continue
        if 1.5 * 44100 <= x.numel() <= 12 * 44100:
            zs.append(lat(x)); za.extend(lat(augment(x, arng)) for _ in range(AUG))
        if len(zs) >= N_CLIPS: break
    h = (random.Random(key).random() < 0.15) or r["speaker"].split("/")[-1] in hnames
    P["spk"][key] = {"style": r["style"].float().reshape(50, 256).half(), "dp": enc.dur_prd.float().reshape(8, 16).half(),
                     "z": zs, "z_aug": za, "eval_emb": eh, "split": "eval" if h else "train",
                     "sim_guided_heldout": r["search"]["sim"]["heldout"], "sim_enc_heldout": r["enc"]["sim"]["heldout"]}
    if len(P["spk"]) % 25 == 0: torch.save(P, OUTF); print(len(P["spk"]), "speakers", flush=True)
torch.save(P, OUTF)
S = P["spk"]
print(f"done: {len(S)} speakers (+{len(S) - n0}), train {sum(v['split'] == 'train' for v in S.values())}, eval {sum(v['split'] == 'eval' for v in S.values())}, "
      f"clips/speaker median {np.median([len(v['z']) for v in S.values()]):.0f}", flush=True)
