"""Profile the TTL style space as the model reads it.

The style (50 tokens x 256, every released token unit-norm) enters the TTS only through
6 cross-attentions (text encoder attention1/2, VF style_attn 0-3). In each, attention
weights over the 50 tokens depend on content only (fixed keys), and the style enters
linearly via W_value -> out_fc. So the first-order effect of perturbing token i by d is
    Delta_c(t) = sum_h a_{c,h,i}(t) O_{c,h} W_{c,h} d,
and its expected energy (relative to the residual stream) defines a metric
    M_i = sum_c 1/r_c^2 sum_{h,h'} E_t[a_h a_h'] (O_h W_h)^T (O_h' W_h').
Outputs: per-token attention mass, sensitivity, effective dimension; and where presets,
golden blends and encoder outputs (real speakers, all corpora) sit in that metric.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from _paths import ROOT, DATA, UTMOS_REPO, V1, V2  # noqa: E402,F401
import collections, json, random, sys
import numpy as np, torch
pass  # (the package is installed)
from open_supertonic_tts import OpenSupertonicTTS

OUT = os.path.dirname(os.path.abspath(__file__))
W = f"{ROOT}"
dev = "cuda"
torch.manual_seed(0)
tts = OpenSupertonicTTS.from_dir(f"{W}/release/supertonic2-pytorch", device=dev)
g = tts.generator; le = g.lat_encoder; vf = le.vector_field
te = le.text_encoder.speech_prompted_text_encoder
presets = {v: tts.load_voice(v) for v in tts.voices}

# ---------------------------------------------------------------- attention statistics
# per consumer: sum over valid frames of a_h a_h' (2,2,50), frame count, residual energy
S = {}
def acc(name, a, x, valid):          # a (2,B,T,50), x (B,T,D), valid (B,T) bool
    a = a[:, valid]                  # (2,N,50)
    st = S.setdefault(name, {"aa": torch.zeros(2, 2, 50, device=dev), "n": 0, "r2": 0.0, "mass": torch.zeros(2, 50, device=dev)})
    st["aa"] += torch.einsum("hnk,gnk->hgk", a, a); st["mass"] += a.sum(1)
    st["n"] += a.size(1); st["r2"] += x[valid].pow(2).sum(-1).sum().item()

def vf_hook(i):
    def h(mod, args):
        latent, stl, msk = args[:3]
        x = latent.transpose(1, 2); q = mod.W_query(x); q = torch.stack(q.split(128, -1), 0)
        k = mod.W_key(mod.key); k = torch.tanh(torch.stack(k.split(128, -1), 0).transpose(-2, -1))
        a = torch.softmax(q @ k / mod.scale, -1)
        acc(f"vf{i}", a, x, msk[:, 0] > 0)
    return h
for i, m in enumerate(vf.style_attn):
    m.register_forward_pre_hook(vf_hook(i))

def wrap_te(name, mod):
    orig = mod.compute_delta
    def cd(x, stl, txt_msk):
        q = mod.W_query(x); q = torch.cat([t.unsqueeze(0) for t in q.split(128, -1)], 0)
        a = torch.softmax(q @ torch.tanh(mod.key) / mod.scale, -1)
        acc(name, a, x, txt_msk[:, 0] > 0)
        return orig(x, stl, txt_msk)
    mod.compute_delta = cd
wrap_te("te1", te.attention1); wrap_te("te2", te.attention2)

TEXTS = [("en", "Please call Stella and ask her to bring these things with her from the store."),
         ("en", "The rainbow is a division of white light into many beautiful colors."),
         ("en", "Six spoons of fresh snow peas, five thick slabs of blue cheese, and maybe a snack for her brother Bob."),
         ("en", "Did you really think it would be that easy? I certainly did not!"),
         ("en", "We also need a small plastic snake and a big toy frog for the kids."),
         ("en", "When the sunlight strikes raindrops in the air, they act as a prism and form a rainbow.")]
with torch.no_grad():
    for v, st in presets.items():
        for lang, t in TEXTS:
            tts.synthesize(t, voice=st, seed=0)

torch.set_grad_enabled(False)
consumers = {f"vf{i}": vf.style_attn[i] for i in range(4)} | {"te1": te.attention1, "te2": te.attention2}
M = torch.zeros(50, 256, 256, device=dev)
report = {"consumers": {}}
for name, mod in consumers.items():
    st = S[name]; Eaa = st["aa"] / st["n"]; r2 = st["r2"] / st["n"]
    Wv = mod.W_value.weight; O = mod.out_fc.weight                           # (256,256), (D,256)
    A = [O[:, h * 128:(h + 1) * 128] @ Wv[h * 128:(h + 1) * 128] for h in range(2)]   # (D,256) each
    Mc = sum(Eaa[h, hp][:, None, None] * (A[h].T @ A[hp])[None] for h in range(2) for hp in range(2)) / r2
    M += Mc
    mass = (st["mass"] / st["n"]).cpu().numpy()                               # (2,50) mean attention
    ent = -(mass * np.log(mass + 1e-12)).sum(1)
    report["consumers"][name] = {"trace": Mc.diagonal(dim1=1, dim2=2).sum().item(),
                                 "attn_eff_tokens_per_head": np.exp(ent).round(1).tolist(),
                                 "top_tokens": np.argsort(-mass.sum(0))[:8].tolist()}
torch.save({"M": M.cpu(), "S": {k: {kk: (vv.cpu() if torch.is_tensor(vv) else vv) for kk, vv in v.items()} for k, v in S.items()}},
           f"{OUT}/metric.pt")

# per-token sensitivity / effective dimension (tangent to the unit sphere at the preset mean direction)
P = torch.stack([presets[v].ttl_enc.float().reshape(50, 256) for v in presets]).to(dev)   # (10,50,256)
norms_p = P.norm(dim=-1)
tok_sens = M.diagonal(dim1=1, dim2=2).sum(-1)                                   # trace per token
ev = torch.linalg.eigvalsh(M)                                                   # (50,256) ascending
pr = ev.sum(-1) ** 2 / (ev ** 2).sum(-1)                                        # participation ratio
d90 = ((ev.flip(-1).cumsum(-1) / ev.sum(-1, keepdim=True)) < 0.9).sum(-1) + 1
preset_var = ((P - P.mean(0)) ** 2).sum(-1).mean(0)                             # per-token spread over presets
preset_var_M = torch.einsum("pkc,kcd,pkd->pk", P - P.mean(0), M, P - P.mean(0)).mean(0)   # in metric
report["tokens"] = {"sensitivity_trace": tok_sens.cpu().tolist(), "eff_dim_pr": pr.cpu().tolist(),
                    "dims_for_90pct": d90.cpu().tolist(), "preset_spread_euclid": preset_var.cpu().tolist(),
                    "preset_spread_metric": preset_var_M.cpu().tolist()}
print("preset token norms: min %.4f max %.4f" % (norms_p.min(), norms_p.max()))
print("token sensitivity (trace) quantiles:", np.quantile(tok_sens.cpu().numpy(), [0, .25, .5, .75, 1]).round(4))
print("top-10 tokens by sensitivity:", torch.argsort(-tok_sens)[:10].tolist())
print("eff. dim per token (participation ratio): median %.1f, range %.1f-%.1f; dims for 90%%: median %d" %
      (pr.median(), pr.min(), pr.max(), d90.median()))
print("corr(token sensitivity, preset spread in metric) %.2f" %
      np.corrcoef(tok_sens.cpu(), preset_var_M.cpu())[0, 1])
for k, v in report["consumers"].items(): print(k, v)

# ---------------------------------------------------------------- style sets
def mdist2(D):          # D (N,50,256) deviations -> metric energy per item
    return torch.einsum("nkc,kcd,nkd->n", D, M, D)

golden = [json.loads(l) for l in open(f"{W}/tts_datasets/golden/golden_dataset.jsonl") if l.strip()]
random.Random(0).shuffle(golden)
G = torch.stack([torch.load(r["style_ttl_path"], weights_only=True).float().reshape(50, 256) for r in golden[:300]]).to(dev)

rows = [json.loads(l) for l in open(f"{W}/tts_datasets/dataset.jsonl")]
by = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows: by[r["corpus"]][r["speaker"]].append(r)
rng = random.Random(0); picks = []
for corpus in sorted(by):
    spks = sorted(by[corpus]); rng.shuffle(spks)
    for s in spks[:6]:
        picks.append((corpus, s, rng.choice(by[corpus][s])))
def load(p):
    import os
    p = p if os.path.isabs(p) else os.path.join(W, p)
    x = torch.load(p, map_location="cpu"); x = x if torch.is_tensor(x) else x["audio"]
    return x.float().reshape(-1)
E, meta = [], []
with torch.no_grad():
    for corpus, s, r in picks:
        cands = [load(rr["audio_path"]) for rr in rng.sample(by[corpus][s], min(8, len(by[corpus][s])))]
        cands = [x for x in cands if 3 * 44100 <= x.numel() <= 12 * 44100] or cands
        x = max(cands, key=lambda x: x.numel())
        E.append(tts.clone_voice(x, sample_rate=44100).ttl_enc.float().reshape(50, 256).to(dev)); meta.append((corpus, s))
E = torch.stack(E)
print(f"\nencoder styles: {len(E)} speakers from {len(by)} corpora")

mu = P.mean(0)
basis = torch.linalg.svd((P - mu).reshape(10, -1), full_matrices=False)[2][:9]          # Euclidean preset span
def span_resid(X):
    D = (X - mu).reshape(len(X), -1); Dr = D - (D @ basis.T) @ basis
    return D.reshape(-1, 50, 256), Dr.reshape(-1, 50, 256)
pp = torch.cdist(P.reshape(10, -1), P.reshape(10, -1)); pp_med = pp[pp > 0].median()
res = {}
for name, X in [("presets", P), ("golden", G), ("encoder", E)]:
    D, Dr = span_resid(X)
    nn_d = torch.cdist(X.reshape(len(X), -1), P.reshape(10, -1)).sort(1).values[:, 1 if name == "presets" else 0]
    tn = X.norm(dim=-1)
    res[name] = {"token_norm_mean": tn.mean().item(), "token_norm_min": tn.min().item(),
                 "resid_frac_euclid": (Dr.reshape(len(X), -1).norm(dim=1) / D.reshape(len(X), -1).norm(dim=1).clamp_min(1e-9)).mean().item(),
                 "resid_frac_metric": (mdist2(Dr) / mdist2(D).clamp_min(1e-12)).sqrt().mean().item(),
                 "dev_from_preset_mean_metric": mdist2(D).sqrt().mean().item(),
                 "nearest_preset_dist_over_median_interpreset": (nn_d / pp_med).mean().item()}
    print(name, {k: round(v, 3) for k, v in res[name].items()})

# effective dimensionality of encoder outputs (metric-whitened PCA)
L = torch.linalg.cholesky(M + 1e-6 * torch.eye(256, device=dev))                   # (50,256,256)
def whiten(X): return torch.einsum("nkc,kcd->nkd", X, L).reshape(len(X), -1)
for name, X in [("golden", G), ("encoder", E)]:
    Z = whiten(X); Z = Z - Z.mean(0)
    sv = torch.linalg.svdvals(Z) ** 2; c = sv.cumsum(0) / sv.sum()
    res[name]["pca_dims_80_90_95"] = [int((c < q).sum()) + 1 for q in (0.8, 0.9, 0.95)]
    print(name, "metric-PCA dims for 80/90/95% variance:", res[name]["pca_dims_80_90_95"])
    # how much of the encoder spread lies in the (whitened) preset span
Pw = whiten(P); Bw = torch.linalg.svd(Pw - Pw.mean(0), full_matrices=False)[2][:9]
for name, X in [("golden", G), ("encoder", E)]:
    Z = whiten(X) - Pw.mean(0)
    res[name]["spread_in_preset_span_metric"] = ((Z @ Bw.T).pow(2).sum() / Z.pow(2).sum()).item()
    print(name, "fraction of metric energy (around preset mean) inside preset span: %.3f" % res[name]["spread_in_preset_span_metric"])

# per corpus: distance from preset mean (metric) and residual fraction
D, Dr = span_resid(E); dd = mdist2(D).sqrt(); rf = (mdist2(Dr) / mdist2(D)).sqrt()
pc = collections.defaultdict(list)
for (c, s), a, b in zip(meta, dd.tolist(), rf.tolist()): pc[c].append((a, b))
res["encoder_by_corpus"] = {c: [float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v]))] for c, v in pc.items()}
report["sets"] = res
torch.save({"P": P.cpu(), "G": G.cpu(), "E": E.cpu(), "meta": meta}, f"{OUT}/styles.pt")
json.dump(report, open(f"{OUT}/profile.json", "w"), indent=1)
print("by corpus (metric dist from preset mean, resid frac):")
for c, v in sorted(res["encoder_by_corpus"].items(), key=lambda kv: -kv[1][0]): print(f"  {c:10s} {v[0]:.3f} {v[1]:.3f}")
