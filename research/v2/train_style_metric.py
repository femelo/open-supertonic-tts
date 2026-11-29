"""TTL style encoder: VFE latent -> exact style, readout-metric loss, three exact-pair sources.

Sources (all (VFE latent, generating style)):
  golden  : tts_datasets/golden (50k preset blends, 1 clip each)            weight W_GOLD
  searched: tts_datasets/golden_searched (433 voices, 100 clips each)        weight W_SEARCH
  whole   : tts_datasets/golden_whole (whole-valid-space voices, 13 clips)   weight W_WHOLE
Reference: 1-3 clips of the voice concatenated (golden: its single clip), random crop [ref_min, ref_max].
Loss: exact first-layer readout distance d²(pred - target) with pooled attention second moments
(cross-token terms included; metric_stats.pt) + LAMBDA_EUC * per-token squared error (keeps inert directions tame).
Validation per source; whole-space val is also broken down by sampler radii.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from _paths import ROOT, DATA, UTMOS_REPO, V1, V2  # noqa: E402,F401
import copy, glob, json, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
pass  # (the package is installed)
from open_supertonic_tts import OpenSupertonicTTS

SD = os.path.dirname(os.path.abspath(__file__)); W = f"{ROOT}/tts_datasets"
OUT = os.environ.get("OUT", f"{ROOT}/runs/style_metric_whole"); os.makedirs(OUT, exist_ok=True)
STEPS, B, LR, EVAL = int(os.environ.get("STEPS", 60000)), 32, float(os.environ.get("LR", 1e-4)), int(os.environ.get("EVAL", 2500))
WTS = {"golden": float(os.environ.get("W_GOLD", 0.25)), "searched": float(os.environ.get("W_SEARCH", 0.15)), "whole": float(os.environ.get("W_WHOLE", 0.6)), "dense": float(os.environ.get("W_DENSE", 0)),
       "anchor": float(os.environ.get("W_ANCHOR", 0)), "real": float(os.environ.get("W_REAL", 0))}
WTS = {k: v for k, v in WTS.items() if v > 0 or k in ("golden", "searched", "whole")}
LAMBDA_EUC = float(os.environ.get("LAMBDA_EUC", 0.1))
dev = "cuda"; torch.manual_seed(0)

tts = OpenSupertonicTTS.from_dir(f"{V1}", device=dev)
g = tts.generator; enc = g.lat_encoder.style_encoder
if os.environ.get("INIT_ENC"): enc = torch.load(os.environ["INIT_ENC"], weights_only=False).to(dev)
if int(os.environ.get("GROW", 0)):                          # extra ConvNeXt blocks, near-identity init (gamma 1e-3)
    from open_supertonic_tts.models.modules.components import ConvNextBlock
    for _ in range(int(os.environ["GROW"])):
        enc.convnext.append(ConvNextBlock(dim=256, interm_dim=int(os.environ.get("GROW_FFN", 1024)), scale=1e-3, per_item_edge=True).to(dev))
if os.environ.get("ARCH") == "big":                         # from scratch: width 512, 12 dilated ConvNeXt blocks, 8-head pooling
    from open_supertonic_tts.models.modules.components import ConvNextBlock, StyleEncoderCrossAttention
    from open_supertonic_tts.models.modules.text_to_latent_encoding.encoders import TTLStyleEncoder
    Dm, NL = int(os.environ.get("BIG_DIM", 512)), int(os.environ.get("BIG_LAYERS", 12))
    proto = g.lat_encoder.style_encoder.prototypes.detach().clone()
    enc = TTLStyleEncoder(embed_dim=Dm, ffnet_dim=4 * Dm, n_cn_layers=0)
    enc.convnext = torch.nn.ModuleList([ConvNextBlock(dim=Dm, interm_dim=4 * Dm, dilation=[1, 2, 4][i % 3], scale=0.1, per_item_edge=True) for i in range(NL)])
    enc.style_token_layer = StyleEncoderCrossAttention(dim=Dm, stl_dim=256, n_style=50, n_heads=int(os.environ.get("BIG_HEADS", 8)), prototype_dim=256, n_units=Dm)
    enc.tie_prototypes(proto, trainable=True); enc = enc.to(dev)
enc.train().requires_grad_(True); print("style encoder params", sum(p.numel() for p in enc.parameters()) / 1e6, "M", flush=True)
RMIN, RMAX = g.ref_min_frames, g.ref_max_frames
le = g.lat_encoder; te = le.text_encoder.speech_prompted_text_encoder
CONS = {f"vf{i}": le.vector_field.style_attn[i] for i in range(4)} | {"te1": te.attention1, "te2": te.attention2}

# ---- readout metric: pooled second moments
ST = torch.load(f"{SD}/{os.environ.get('METRIC_STATS', 'metric_stats.pt')}")          # consumer -> {"Eaa": (2,2,50,50), "r2": float}
A = {c: [m.out_fc.weight[:, h * 128:(h + 1) * 128].detach() @ m.W_value.weight[h * 128:(h + 1) * 128].detach() for h in range(2)] for c, m in CONS.items()}
EAA = {c: ST[c]["Eaa"].to(dev) / ST[c]["r2"] for c in CONS}


def metric_d2(delta):                                  # (N,50,256) -> (N,)
    out = 0
    for c in CONS:
        Bh = [delta @ A[c][h].T for h in range(2)]     # (N,50,D)
        for h in range(2):
            for hp in range(2):
                out = out + torch.einsum("ij,nid,njd->n", EAA[c][h, hp], Bh[h], Bh[hp])
    return out


# ---- data
SRC = {}
G = torch.load(f"{W}/golden_searched/golden_cache.pt"); gi = list(range(len(G["z"]))); random.Random(0).shuffle(gi)
SRC["golden"] = {"clips": {k: [G["z"][k]] for k in gi}, "ttl": {k: G["s"][k] for k in gi}, "val": gi[:1000], "train": gi[1000:]}
V = torch.load(f"{W}/golden_searched/voices.pt"); idx = {n: i for i, n in enumerate(V["names"])}
groups = sorted(set(V["group"])); rg = random.Random(0); rg.shuffle(groups); vg = set(groups[: max(10, len(groups) // 10)])
SRC["searched"] = {"clips": {n: [c["z"] for c in torch.load(f"{W}/golden_searched/lat/{n}.pt")] for n in V["names"]},
                   "ttl": {n: V["ttl"][idx[n]] for n in V["names"]},
                   "val": [n for n in V["names"] if V["group"][idx[n]] in vg], "train": [n for n in V["names"] if V["group"][idx[n]] not in vg]}
wc = f"{W}/golden_whole/cache.pt"
WH = [json.loads(l) for l in open(f"{W}/golden_whole/voices.jsonl")]; WH = {r["id"]: r for r in WH if r["valid"]}
if not os.path.exists(wc) or torch.load(wc)["n"] != len(WH):
    ids = sorted(WH); torch.save({"n": len(ids), "clips": {i: [c["z"] for c in torch.load(f"{W}/golden_whole/lat/{i}.pt")] for i in ids},
                                  "ttl": {i: torch.load(f"{W}/golden_whole/styles/{i}.pt")["ttl"] for i in ids}}, wc)
C = torch.load(wc); ids = sorted(C["ttl"]); random.Random(0).shuffle(ids)
SRC["whole"] = {"clips": C["clips"], "ttl": C["ttl"], "val": ids[:500], "train": ids[500:]}
if os.environ.get("OVERFIT"):                                  # memorisation test: train == val == n high-detail voices
    sub = [k for k in ids[500:] if WH[k]["th_tok"] >= 10 or WH[k]["th_cm"] >= 4][: int(os.environ["OVERFIT"])]
    SRC["whole"]["train"] = SRC["whole"]["val"] = sub
def load_synth(name, DD):                                   # a generated set (voices.jsonl / lat / styles) with its own cache
    dc = f"{DD}/cache.pt"
    DR = {r["id"]: r for r in map(json.loads, open(f"{DD}/voices.jsonl")) if r["valid"]}; WH.update(DR)
    if not os.path.exists(dc) or torch.load(dc)["n"] != len(DR):
        di = sorted(DR); torch.save({"n": len(di), "clips": {i: [c["z"] for c in torch.load(f"{DD}/lat/{i}.pt")] for i in di},
                                     "ttl": {i: torch.load(f"{DD}/styles/{i}.pt")["ttl"] for i in di}}, dc)
    CD = torch.load(dc); di = sorted(CD["ttl"]); random.Random(0).shuffle(di)
    SRC[name] = {"clips": CD["clips"], "ttl": CD["ttl"], "val": di[:500], "train": di[500:]}
if WTS.get("dense", 0) > 0: load_synth("dense", f"{DATA}/golden_dense")
if WTS.get("anchor", 0) > 0: load_synth("anchor", f"{DATA}/golden_anchor")
REAL_MIN = float(os.environ.get("REAL_MIN", 0))          # training-target filter: guided SIM >= REAL_MIN and >= release SIM - 0.02
good_pair = lambda v: REAL_MIN == 0 or (v["sim_guided_heldout"] >= REAL_MIN and v["sim_guided_heldout"] >= v["sim_enc_heldout"] - 0.02)
if WTS.get("real", 0) > 0:                                  # real clips (speech-encoder latents) -> the speaker's guided style
    PR = torch.load(os.environ.get("PAIRS", f"{DATA}/real_guided/pairs.pt"))["spk"]
    RAUG = os.environ.get("REAL_AUG") == "1"                # training speakers also use augmented-audio latents
    SRC["real"] = {"clips": {k: v["z"] + (v.get("z_aug", []) if RAUG and v["split"] == "train" else []) for k, v in PR.items() if len(v["z"])}, "ttl": {k: v["style"] for k, v in PR.items()},
                   "val": sorted(k for k, v in PR.items() if v["split"] == "eval" and len(v["z"])),
                   "train": sorted(k for k, v in PR.items() if v["split"] == "train" and len(v["z"]) and good_pair(v))}
print({k: (len(v["train"]), len(v["val"])) for k, v in SRC.items()}, "ref frames", RMIN, RMAX, flush=True)


def item(src, key, rng):
    cl = SRC[src]["clips"][key]
    z = torch.cat([cl[rng.randrange(len(cl))] for _ in range(rng.choice([1, 2, 3]) if len(cl) > 1 else 1)], -1).float()
    T = z.size(-1); L = rng.randint(min(RMIN, T), min(T, RMAX)); a = rng.randint(0, T - L)
    return z[:, a:a + L], SRC[src]["ttl"][key].float().reshape(50, 256)


def collate(its):
    T = max(z.size(-1) for z, _ in its); x = torch.zeros(len(its), its[0][0].size(0), T); m = torch.zeros(len(its), 1, T)
    for i, (z, _) in enumerate(its): x[i, :, :z.size(-1)] = z; m[i, :, :z.size(-1)] = 1
    return x.to(dev), m.to(dev), torch.stack([s for _, s in its]).to(dev)


@torch.no_grad()
def validate():
    enc.eval(); out = {}
    for src in SRC:
        rng = random.Random(1); keys = SRC[src]["val"]; P, T = [], []
        for _ in range(1 if src == "golden" else 2):
            for i in range(0, len(keys), 64):
                x, m, t = collate([item(src, k, rng) for k in keys[i:i + 64]]); P.append(enc(x, m).float()); T.append(t)
        P, T = torch.cat(P), torch.cat(T)
        dm = metric_d2(P - T); vm = metric_d2(T - T.mean(0, keepdim=True))
        Pn = F.normalize(P, dim=-1)[:400]
        pw = ((torch.einsum("akc,bkc->ab", Pn, Pn) / 50).sum() - len(Pn)) / (len(Pn) * (len(Pn) - 1))
        out[src] = {"cos": F.cosine_similarity(P, T, dim=-1).mean().item(), "r2": (1 - ((P - T) ** 2).sum() / ((T - T.mean(0)) ** 2).sum()).item(),
                    "r2_metric": (1 - dm.sum() / vm.sum()).item(), "pair": pw.item(), "_dm": dm.cpu(), "_vm": vm.mean().item()}
    # whole-space breakdown by sampler radii (relative metric error per voice, both val passes averaged)
    dm = out["whole"]["_dm"].reshape(2, -1).mean(0); vm = out["whole"]["_vm"]; keys = SRC["whole"]["val"]
    for par, edges in [("r_c", [0, 3.3, 6.7, 10]), ("th_tok", [0, 7, 14, 20]), ("th_cm", [0, 3, 6, 8])]:
        v = np.array([WH[k][par] for k in keys])
        out["whole"][f"by_{par}"] = [round(1 - dm[(v >= a) & (v < b)].mean().item() / vm, 3) for a, b in zip(edges[:-1], edges[1:])]
    enc.train()
    for s in out: out[s].pop("_dm", None); out[s].pop("_vm", None)
    return out


fmt = lambda v: " | ".join(f"{s}: R²m {d['r2_metric']:+.3f} R² {d['r2']:+.3f} cos {d['cos']:.3f} pair {d['pair']:.3f}" for s, d in v.items()) + \
    f" | whole by r_c {v['whole']['by_r_c']} tok {v['whole']['by_th_tok']} cm {v['whole']['by_th_cm']}"
opt = torch.optim.AdamW(enc.parameters(), lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS, pct_start=0.05)
v0 = validate(); print("step 0 |", fmt(v0), flush=True)
srcs, wts = list(WTS), [WTS[s] for s in WTS]
vscale = {s: metric_d2(torch.stack([SRC[s]["ttl"][k].float().reshape(50, 256) for k in SRC[s]["train"][:512]]).to(dev)
                       - torch.stack([SRC[s]["ttl"][k].float().reshape(50, 256) for k in SRC[s]["train"][:512]]).to(dev).mean(0, keepdim=True)).mean().item() for s in SRC}
MS = float(np.mean(list(vscale.values()))); print("metric variance per source", {k: round(v, 5) for k, v in vscale.items()}, flush=True)
best, log, rng, t0 = (-1e9, None), [], random.Random(0), time.time()
for step in range(1, STEPS + 1):
    its = [item(s, rng.choice(SRC[s]["train"]), rng) for s in rng.choices(srcs, wts, k=B)]
    x, m, t = collate(its); p = enc(x, m)
    loss_m = metric_d2(p - t).mean() / MS; loss_e = ((p - t) ** 2).sum(-1).mean()
    loss = loss_m + LAMBDA_EUC * loss_e
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt.step(); sched.step()
    if step % EVAL == 0:
        v = validate(); log.append({"step": step, "loss_m": loss_m.item(), "loss_e": loss_e.item(), **v})
        print(f"step {step} Lm {loss_m.item():.3f} Le {loss_e.item():.3f} |", fmt(v), f"| {time.time() - t0:.0f}s", flush=True)
        score = np.mean([v[s]["r2_metric"] for s in v])
        if score > best[0]: best = (score, step); torch.save(copy.deepcopy(enc).eval().cpu(), f"{OUT}/ttl-style-encoder.pt")
        if os.environ.get("SAVE_ALL"): torch.save(copy.deepcopy(enc).eval().cpu(), f"{OUT}/ttl-style-encoder-{step // 1000}k.pt")
json.dump({"val0": v0, "log": log, "best_step": best[1], "weights": WTS, "lambda_euc": LAMBDA_EUC}, open(f"{OUT}/train_log.json", "w"), indent=1)
print("DONE best step", best[1], "mean metric R²", round(best[0], 4), flush=True)
