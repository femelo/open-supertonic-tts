"""How does the readout metric depend on content (utterance), language, voice and flow step?

Per utterance we record the FULL attention second moments E_t[a_{h,i} a_{h',j}] (cross-token terms
included) and the query-stream energy r² for each of the 6 style consumers (VF steps kept separate).
For a style difference δ (50,256):  d²(δ) = Σ_c 1/r²_c Σ_{h,h'} Σ_{i,j} E[a_{h,i} a_{h',j}] (A_h δ_i)·(A_{h'} δ_j),
A_h = out_fc[:, head h] @ W_value[head h]. We compare d(δ) across utterances / languages / voices.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from _paths import ROOT, DATA, UTMOS_REPO, V1, V2  # noqa: E402,F401
import json, os, random, sys
import numpy as np, torch, torch.nn.functional as F
pass  # (the package is installed)
from open_supertonic_tts import OpenSupertonicTTS
from open_supertonic_tts.training.generate_golden_dataset import PROMPTS

D = os.path.dirname(os.path.abspath(__file__)); dev = "cuda"; torch.manual_seed(0)
tts = OpenSupertonicTTS.from_dir(f"{V1}", device=dev)
g = tts.generator; le = g.lat_encoder; vf = le.vector_field; te = le.text_encoder.speech_prompted_text_encoder
presets = {v: tts.load_voice(v) for v in tts.voices}
torch.set_grad_enabled(False)

CUR = {}                                     # consumer -> list per call of (aa (2,2,50,50), n, r2sum)
def acc(name, a, x, valid):
    a = a[:, valid]; CUR.setdefault(name, []).append((torch.einsum("hnk,gnl->hgkl", a, a), a.size(1), x[valid].pow(2).sum().item()))
def vf_hook(i):
    def h(mod, args):
        latent, stl, msk = args[:3]
        x = latent.transpose(1, 2); q = torch.stack(mod.W_query(x).split(128, -1), 0)
        k = torch.tanh(torch.stack(mod.W_key(mod.key).split(128, -1), 0).transpose(-2, -1))
        acc(f"vf{i}", torch.softmax(q @ k / mod.scale, -1), x, msk[:, 0] > 0)
    return h
for i, m in enumerate(vf.style_attn): m.register_forward_pre_hook(vf_hook(i))
def wrap_te(name, mod):
    orig = mod.compute_delta
    def cd(x, stl, txt_msk):
        q = torch.cat([t.unsqueeze(0) for t in mod.W_query(x).split(128, -1)], 0)
        acc(name, torch.softmax(q @ torch.tanh(mod.key) / mod.scale, -1), x, txt_msk[:, 0] > 0)
        return orig(x, stl, txt_msk)
    mod.compute_delta = cd
wrap_te("te1", te.attention1); wrap_te("te2", te.attention2)
CONS = {f"vf{i}": vf.style_attn[i] for i in range(4)} | {"te1": te.attention1, "te2": te.attention2}
A = {c: [m.out_fc.weight[:, h * 128:(h + 1) * 128] @ m.W_value.weight[h * 128:(h + 1) * 128] for h in range(2)] for c, m in CONS.items()}

# ---------------------------------------------------------------- probe differences δ
P = torch.stack([presets[v].ttl_enc.float().reshape(50, 256) for v in tts.voices]).to(dev)
G = torch.load(f"{ROOT}/tts_datasets/golden_searched/golden_cache.pt")["s"]
VS = torch.load(f"{ROOT}/tts_datasets/golden_searched/voices.pt")
rng = random.Random(0); probes, kinds = [], []
for i in range(10):
    for j in range(i + 1, 10): probes.append(P[i] - P[j]); kinds.append("preset_pair")
for _ in range(80):
    a, b = rng.sample(range(len(G)), 2); probes.append((G[a] - G[b]).float().to(dev)); kinds.append("golden_pair")
nv = [i for i, k in enumerate(VS["kind"]) if k != "preset"]
for _ in range(80):
    a, b = rng.sample(nv, 2); probes.append((VS["ttl"][a] - VS["ttl"][b]).to(dev)); kinds.append("new_pair")
U = torch.load(f"{D}/cm_basis.pt")["U"].float().to(dev)
for k in list(range(0, 128, 8)) + list(range(128, 256, 16)):          # common-mode shifts (same vector on all tokens)
    probes.append(U[:, k][None].expand(50, -1) * 0.17); kinds.append("cm_sens" if k < 128 else "cm_inert")
for _ in range(24):                                                   # one token rotated ~10° in a random tangent direction
    t = rng.randrange(50); d = torch.zeros(50, 256, device=dev); r = torch.randn(256, device=dev)
    r = r - (r @ P[0, t]) * P[0, t]; d[t] = 0.17 * r / r.norm(); probes.append(d); kinds.append("single_token")
DL = torch.stack(probes)                                              # (K,50,256)
BH = {c: [torch.einsum("kic,dc->kid", DL, A[c][h]) for h in range(2)] for c in CONS}       # (K,50,D)
GR = {c: torch.stack([torch.stack([torch.einsum("kid,kjd->kij", BH[c][h], BH[c][hp]) for hp in range(2)]) for h in range(2)]) for c in CONS}  # (2,2,K,50,50)

def dist2(stats):                  # stats: consumer -> (aa_sum, n, r2sum) -> (K,) and per-consumer parts
    parts = {}
    for c, (aa, n, r2) in stats.items():
        parts[c] = torch.einsum("hgij,hgkij->k", aa / n, GR[c]) / (r2 / n)
    return sum(parts.values()), parts

# ---------------------------------------------------------------- utterances
search_voice = [i for i, k in enumerate(VS["kind"]) if k == "search"][0]
VOICES = {"F2": presets["F2"], "M2": presets["M2"],
          "search": type(presets["F1"])(ttl_enc=VS["ttl"][search_voice][None], dur_prd=VS["dp"][search_voice][None])}
LANGS = ["en", "es", "fr", "ko", "pt"]; NT = 12
rows = []
for lang in LANGS:
    texts = random.Random(1).sample(PROMPTS[lang], NT)
    for ti, text in enumerate(texts):
        for vn, st in VOICES.items():
            CUR.clear(); tts.synthesize(text, voice=st, lang=lang, seed=0)
            whole = {c: (sum(x[0] for x in L), sum(x[1] for x in L), sum(x[2] for x in L)) for c, L in CUR.items()}
            d2, parts = dist2(whole)
            steps = [dist2({c: CUR[c][s] for c in CUR if c.startswith("vf")})[0] for s in range(len(CUR["vf0"]))]
            rows.append({"lang": lang, "text": ti, "voice": vn, "d2": d2.cpu(), "parts": {c: v.cpu() for c, v in parts.items()},
                         "steps": torch.stack(steps).cpu(), "stats": {c: tuple(x.cpu() if torch.is_tensor(x) else x for x in v) for c, v in whole.items()}})
    print("done", lang, flush=True)
torch.save({"rows": rows, "kinds": kinds}, f"{D}/metric_dependence.pt")

# ---------------------------------------------------------------- analysis
K = np.array(kinds); LD = np.log(np.stack([r["d2"].numpy() for r in rows])) / 2          # (U,K) log distance
lang = np.array([r["lang"] for r in rows]); voice = np.array([r["voice"] for r in rows]); text = np.array([f"{r['lang']}{r['text']}" for r in rows])
pooled = {c: tuple(sum(r["stats"][c][j] for r in rows) for j in range(3)) for c in rows[0]["stats"]}
gl = np.log(dist2({c: tuple(x.to(dev) if torch.is_tensor(x) else x for x in v) for c, v in pooled.items()})[0].cpu().numpy()) / 2

def share(X, labels):             # fraction of variance of X (U,) explained by group means
    m = X.mean(); return sum(((X[labels == l].mean() - m) ** 2) * (labels == l).sum() for l in set(labels)) / ((X - m) ** 2).sum()
print(f"\n{len(rows)} utterances (5 langs x {NT} texts x 3 voices), {len(K)} probe differences")
print("Spread of a distance across utterances (std of log d → ×/÷ factor), and variance shares of log d:")
print(" probe kind    | ×/÷ factor | lang  | voice | text(within lang) | spearman(utt vs pooled ranking)")
from scipy.stats import spearmanr
rho = np.array([spearmanr(LD[u], gl).correlation for u in range(len(rows))])
for k in ["preset_pair", "golden_pair", "new_pair", "cm_sens", "cm_inert", "single_token", "ALL"]:
    sel = K == k if k != "ALL" else np.ones(len(K), bool)
    X = LD[:, sel]; fac = np.exp(X.std(0).mean())
    sh_l = np.mean([share(X[:, j], lang) for j in range(X.shape[1])]); sh_v = np.mean([share(X[:, j], voice) for j in range(X.shape[1])])
    sh_t = np.mean([share(X[:, j] - np.array([X[lang == l, j].mean() for l in lang]), text) for j in range(X.shape[1])]) * (1 - sh_l)
    print(f" {k:13s} | {fac:.2f}       | {sh_l:.2f}  | {sh_v:.2f}  | {sh_t:.2f}              |")
print(f"ranking of all probes by distance, per utterance vs pooled: Spearman mean {rho.mean():.3f}, min {rho.min():.3f}")
for l in LANGS:
    m = LD[lang == l].mean(0); print(f"  {l}: mean log-distance shift vs pooled {np.mean(m - gl):+.3f}, spearman {spearmanr(m, gl).correlation:.3f}")
# relative ranking between kinds is what a loss weights: how does cm vs pair ratio move with language?
for l in LANGS:
    m = LD[lang == l].mean(0)
    print(f"  {l}: d(cm_sens)/d(new_pair) = {np.exp(m[K == 'cm_sens'].mean() - m[K == 'new_pair'].mean()):.2f}, "
          f"d(single_token)/d(new_pair) = {np.exp(m[K == 'single_token'].mean() - m[K == 'new_pair'].mean()):.2f}")
print("\nper consumer: share of total d² (pooled over utterances) and its ×/÷ spread across utterances / language share")
for c in rows[0]["parts"]:
    Pc = np.stack([r["parts"][c].numpy() for r in rows]); tot = np.stack([r["d2"].numpy() for r in rows])
    X = np.log(Pc) / 2
    print(f"  {c}: share {np.mean(Pc / tot):.2f}  ×/÷ {np.exp(X.std(0).mean()):.2f}  lang share {np.mean([share(X[:, j], lang) for j in range(X.shape[1])]):.2f}")
ST = np.log(np.stack([r["steps"].numpy() for r in rows])) / 2           # (U,steps,K), VF part only
print("\nVF part by flow step (mean log-distance relative to step mean; ×/÷ across steps):",
      np.round(np.exp((ST - ST.mean(1, keepdims=True)).mean((0, 2))), 2), f" spread ×/÷ {np.exp(ST.std(1).mean()):.2f}")
