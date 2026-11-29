"""Pooled readout statistics for the readout-metric loss (metric_stats.pt), from metric_dependence.pt.

Per style consumer (te1, te2, vf0-3): E[a aᵀ] of the attention readouts, the mean residual-stream energy r², and the
number of frames, summed over the metric_dependence.py rows (180 utterances, 5 languages, voices F2/M2/searched)."""
import os
import torch
D = os.path.dirname(os.path.abspath(__file__))
d = torch.load(f"{D}/metric_dependence.pt", weights_only=False); rows = d["rows"]
out = {}
for c in rows[0]["stats"]:
    aa = sum(r["stats"][c][0] for r in rows); n = sum(r["stats"][c][1] for r in rows); r2 = sum(r["stats"][c][2] for r in rows)
    out[c] = {"Eaa": (aa / n).float(), "r2": r2 / n, "n_frames": n, "source": "metric_dependence: 180 utt, 5 langs, voices F2/M2/search"}
torch.save(out, f"{D}/metric_stats.pt")
print({c: (tuple(v["Eaa"].shape), round(v["r2"], 2), v["n_frames"]) for c, v in out.items()})
