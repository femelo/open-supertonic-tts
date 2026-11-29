"""VFE-latent dataset for style-encoder training: (latent produced by integrating the VFE with style s) -> s.

Voices: guarded-search styles (seed 0 and seed 1), valid span samples, presets. Held-out eval speakers excluded.
Per voice: N_CLIPS utterances (en/es/fr prompts, random seed, speed jitter), latents stored fp16 at their own length.
Output: OUT/voices.pt (names, kind, group, ttl (V,50,256), dp (V,8,16)) and OUT/lat/<v>.pt (list of clips).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from _paths import ROOT, DATA, UTMOS_REPO, V1, V2  # noqa: E402,F401
import os, glob, json, random
D = os.path.dirname(os.path.abspath(__file__))
src = open(f"{D}/guided_search.py").read(); exec(src[:src.index("ok = lambda m, u0:")])   # tts, presets, build, clips, ...
from open_supertonic_tts.training.generate_golden_dataset import PROMPTS

OUT = os.environ.get("OUT", f"{ROOT}/tts_datasets/golden_searched"); os.makedirs(f"{OUT}/lat", exist_ok=True)
N_CLIPS, BATCH = int(os.environ.get("N_CLIPS", 100)), 25
LANGS = ["en"] * 3 + ["es", "fr"]
held = set(json.load(open(f"{ROOT}/tts_datasets/style_eval/heldout_speakers.json"))["speakers"])

# ---------------------------------------------------------------- voices
if not os.path.exists(f"{OUT}/voices.pt"):
    names, kind, group, TTL, DP = [], [], [], [], []
    def add(n, k, gr, ttl, dp):
        names.append(n); kind.append(k); group.append(gr); TTL.append(ttl.reshape(50, 256).float().cpu()); DP.append(dp.reshape(8, 16).float().cpu())
    for v in tts.voices: add(f"preset_{v}", "preset", f"preset_{v}", presets[v].ttl_enc, presets[v].dur_prd)
    for i, l in enumerate(open(f"{D}/samples.jsonl")):
        s = json.loads(l)
        if s["wer"] <= 0.10 and s["wer_max"] <= 0.25 and s["utmos"] >= 3.5:
            add(f"span_{i}", "span", f"span_{i}", build(torch.tensor(s["c"], device=dev), torch.zeros(128, device=dev)), presets[s["near"]].dur_prd)
    skipped = 0
    for p in sorted(glob.glob(f"{D}/guided/*.pt")):
        r = torch.load(p, weights_only=False); spk = f"{r['corpus']}/{r['speaker']}"
        if spk in held: skipped += 1; continue
        cl = clips(r["corpus"], r["speaker"]); dp = tts.clone_voice(cl[0], sample_rate=44100).dur_prd
        tag = os.path.basename(p)[:-3]
        if r["search_step"] > 0: add(f"search_{tag}", "search", spk, r["style"], dp)
        p1 = f"{D}/guided_seed1/{tag}.pt"
        if os.path.exists(p1):
            r1 = torch.load(p1, weights_only=False)
            if r1["search_step"] > 0: add(f"seed1_{tag}", "search", spk, r1["style"], dp)
    torch.save({"names": names, "kind": kind, "group": group, "ttl": torch.stack(TTL), "dp": torch.stack(DP)}, f"{OUT}/voices.pt")
    print(f"voices: {len(names)} (held-out speakers skipped: {skipped}); kinds", {k: kind.count(k) for k in set(kind)}, flush=True)
V = torch.load(f"{OUT}/voices.pt")

# ---------------------------------------------------------------- latents
g = tts.generator
for vi, name in enumerate(V["names"]):
    path = f"{OUT}/lat/{name}.pt"
    if os.path.exists(path): continue
    if os.environ.get("SMOKE") and vi >= 3: break
    rng = random.Random(vi); items = []
    ttl, dp = V["ttl"][vi].to(dev)[None], V["dp"][vi].to(dev)[None]
    for b0 in range(0, N_CLIPS, BATCH):
        langs = [rng.choice(LANGS) for _ in range(BATCH)]; texts = [rng.choice(PROMPTS[l]) for l in langs]
        speed = torch.tensor([rng.uniform(0.9, 1.15) for _ in range(BATCH)], device=dev); seed = rng.randrange(2 ** 31)
        ids, tm = tts.vectorizer.tokenize(texts, lang_seq=langs); ids, tm = ids.to(dev), tm.to(dev)
        with torch.no_grad():
            dur = g.dur_predictor.predict(ids, stl_emb=dp.expand(BATCH, -1, -1), txt_msk=tm) / speed
            m = g.get_latent_mask(dur).to(dev)
            z = g.lat_encoder.predict(txt_ids=ids, stl_emb=ttl.expand(BATCH, -1, -1), txt_msk=tm, lat_msk=m, n_steps=10,
                                      noise_generator=torch.Generator().manual_seed(seed))
        L = m.sum(-1).reshape(-1).long()
        for j in range(BATCH):
            items.append({"z": (z[j, :, :L[j]]).half().cpu(), "text": texts[j], "lang": langs[j], "speed": float(speed[j])})
    torch.save(items, path)
    if vi % 25 == 0: print(f"[{vi}/{len(V['names'])}] {name}: {len(items)} clips, mean frames {np.mean([it['z'].shape[-1] for it in items]):.0f}", flush=True)
print("DONE", flush=True)
