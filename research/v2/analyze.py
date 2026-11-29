"""Prosody survey, stage 2 (CPU): pitch/energy/effort/rhythm features and comparisons.

Per clip (16 kHz): pYIN F0, frame energy, alpha ratio (spectral tilt), cepstral peak
prominence (CPP), speech/pause segmentation, articulation rate.
Speaker level (pooled over the 4 sentences, free synthesis): compare each system's
statistics with the speaker's real recordings — error, bias, and across-speaker
correlation (does the clone track speaker differences?).
Contours: F0 / energy correlation with the real recording of the same sentence,
along a DTW path (free synthesis) or frame by frame (length-forced synthesis).
"""
import glob, json, os, re, sys
from multiprocessing import Pool
import numpy as np, librosa

D = os.path.dirname(os.path.abspath(__file__))
SR, HOP = 16000, 160
NUMS = [2, 3, 4, 5]
SYSTEMS = ["enc", "refined", "preset"]


def syllables(text):
    return sum(max(1, len(re.findall(r"[aeiouy]+", w))) for w in re.findall(r"[a-z']+", text.lower()))


def yin(x, fmin=60, fmax=500, N=1024, thr=0.15):
    """Vectorized YIN (de Cheveigné & Kawahara 2002); centered frames, hop HOP.
    Returns f0 (Hz, nan when unvoiced) and voicing flags."""
    W = N // 2
    xp = np.pad(x, N // 2)
    nf = 1 + len(x) // HOP
    idx = np.arange(N)[None] + HOP * np.arange(nf)[:, None]
    xp = np.pad(xp, (0, max(0, idx.max() + 1 - len(xp))))
    fr = xp[idx]                                                  # (F, N)
    A = np.fft.rfft(fr[:, :W], 2 * N); X = np.fft.rfft(fr, 2 * N)
    c = np.fft.irfft(np.conj(A) * X, 2 * N)[:, :W]                # sum_j x_j x_{j+tau}
    cs = np.concatenate([np.zeros((nf, 1)), np.cumsum(fr ** 2, 1)], 1)
    e0 = cs[:, W:W + 1]
    et = cs[:, W:2 * W] - cs[:, :W]
    d = np.maximum(e0 + et - 2 * c, 0)
    cm = np.ones_like(d)
    cm[:, 1:] = d[:, 1:] * np.arange(1, W) / (np.cumsum(d[:, 1:], 1) + 1e-12)
    lo, hi = int(SR / fmax), int(SR / fmin)
    f0 = np.full(nf, np.nan); v = np.zeros(nf, bool)
    for i in range(nf):
        seg = cm[i, lo:hi]
        below = np.where(seg < thr)[0]
        if len(below):
            t = below[0]
            while t + 1 < len(seg) and seg[t + 1] < seg[t]:
                t += 1
        else:
            t = int(np.argmin(seg))
            if seg[t] > 0.35:
                continue
        tau = t + lo
        if 0 < t < len(seg) - 1:                                  # parabolic interpolation
            a, b, cc = seg[t - 1], seg[t], seg[t + 1]
            den = a - 2 * b + cc
            if abs(den) > 1e-12:
                tau = tau + 0.5 * (a - cc) / den
        f0[i] = SR / tau; v[i] = True
    # remove isolated voiced frames and median-smooth octave jumps
    from scipy.signal import medfilt
    st = np.where(v, 12 * np.log2(np.where(v, f0, 1.0) / 55.0), np.nan)
    med = medfilt(np.nan_to_num(st, nan=np.nanmedian(st) if v.any() else 0.0), 5)
    st = np.where(v, med, np.nan)
    return np.where(v, 55.0 * 2 ** (st / 12), np.nan), v


def features(x):
    x = x.astype(np.float32); x = x * (0.1 / (np.sqrt((x ** 2).mean()) + 1e-8))
    f0, vflag = yin(x)
    rms = librosa.feature.rms(y=x, frame_length=400, hop_length=HOP)[0]
    db = 20 * np.log10(rms + 1e-6)
    S = np.abs(librosa.stft(x, n_fft=1024, hop_length=HOP)) ** 2
    fr = librosa.fft_frequencies(sr=SR, n_fft=1024)
    lo, hi = S[(fr >= 50) & (fr < 1000)].sum(0), S[(fr >= 1000) & (fr < 5000)].sum(0)
    alpha = 10 * np.log10((hi + 1e-10) / (lo + 1e-10))
    logS = np.log(S + 1e-10)
    ceps = np.fft.irfft(logS, axis=0)                       # real cepstrum per frame
    q = np.arange(ceps.shape[0]) / SR
    band = (q >= 1 / 500) & (q <= 1 / 60)
    cdb = 20 * np.log10(np.abs(ceps[band]) + 1e-10)
    qb = q[band]
    A = np.vstack([qb, np.ones_like(qb)]).T
    coef = np.linalg.lstsq(A, cdb, rcond=None)[0]           # (2, frames) regression line per frame
    cpp = cdb.max(0) - (coef[0] * qb[cdb.argmax(0)] + coef[1])
    n = min(len(f0), len(db), S.shape[1])
    f0, vflag, db, alpha, cpp = f0[:n], vflag[:n], db[:n], alpha[:n], cpp[:n]
    speech = db > db.max() - 35
    idx = np.where(speech)[0]
    a, b = (idx[0], idx[-1] + 1) if len(idx) else (0, n)
    sp = speech[a:b]
    # pauses: runs of non-speech >= 100 ms inside the speech span
    pauses, run = 0, 0
    for s in sp:
        if not s: run += 1
        else:
            if run >= 10: pauses += run
            run = 0
    span = (b - a) * HOP / SR
    v = vflag & ~np.isnan(f0)
    st = 12 * np.log2(np.where(v, f0, np.nan) / 55.0)
    return {"st": st, "db": db, "speech": speech, "voiced": v, "alpha": alpha, "cpp": cpp,
            "span": span, "pause": pauses * HOP / SR}


def sent_stats(fe, text):
    st = fe["st"][fe["voiced"]]
    sdb = fe["db"][fe["speech"]]
    art = fe["span"] - fe["pause"]
    return {"f0_median": np.nanmedian(st) if len(st) else np.nan,
            "f0_range": (np.nanpercentile(st, 95) - np.nanpercentile(st, 5)) if len(st) > 5 else np.nan,
            "f0_std": np.nanstd(st) if len(st) > 5 else np.nan,
            "energy_std": np.std(sdb), "alpha": np.mean(fe["alpha"][fe["voiced"]]) if fe["voiced"].any() else np.nan,
            "cpp": np.mean(fe["cpp"][fe["voiced"]]) if fe["voiced"].any() else np.nan,
            "rate": syllables(text) / max(art, 0.1), "pause_ratio": fe["pause"] / max(fe["span"], 0.1),
            "duration": fe["span"]}


def mfcc(x):
    return librosa.feature.mfcc(y=x.astype(np.float32), sr=SR, n_mfcc=13, n_fft=400, hop_length=HOP)


def contour(fr, fg, path):
    """F0 (semitones) and energy correlation along an alignment path [(i_real, j_gen)]."""
    i, j = path[:, 0], path[:, 1]
    i, j = i[(i < len(fr["st"])) & (j < len(fg["st"]))], j[(i < len(fr["st"])) & (j < len(fg["st"]))]
    both = fr["voiced"][i] & fg["voiced"][j]
    out = {}
    if both.sum() > 10:
        a, b = fr["st"][i][both], fg["st"][j][both]
        out["f0_corr"] = float(np.corrcoef(a, b)[0, 1])
        out["f0_shape_rmse"] = float(np.sqrt(np.mean(((a - np.median(a)) - (b - np.median(b))) ** 2)))
    sp = fr["speech"][i]
    if sp.sum() > 10:
        out["energy_corr"] = float(np.corrcoef(fr["db"][i][sp], fg["db"][j][sp])[0, 1])
    out["vuv_agree"] = float((fr["voiced"][i] == fg["voiced"][j]).mean())
    return out


def do_speaker(path):
    pid = os.path.basename(path)[6:-4]
    meta = json.load(open(f"{D}/meta_{pid}.json"))
    clips = np.load(path)
    texts = {int(k): v for k, v in meta["texts"].items()}
    F = {k: features(clips[k]) for k in clips.files}
    rows = []
    for n in NUMS:
        fr = F[f"real_{n}"]
        rows.append({"speaker": pid, "split": meta["split"], "sent": n, "system": "real", **sent_stats(fr, texts[n])})
        variants = [("other_real", f"other_{n}", "free")] + \
                   [(s, f"{s}_free_{n}", "free") for s in SYSTEMS] + [(s, f"{s}_forced_{n}", "forced") for s in SYSTEMS]
        mr = mfcc(clips[f"real_{n}"])
        for sysname, key, mode in variants:
            fg = F[key]
            r = {"speaker": pid, "split": meta["split"], "sent": n, "system": sysname, "mode": mode,
                 **sent_stats(fg, texts[n])}
            if mode == "free":
                _, wp = librosa.sequence.dtw(X=mr, Y=mfcc(clips[key]), metric="euclidean")
                path = wp[::-1]
            else:
                m = min(len(fr["st"]), len(fg["st"])); path = np.stack([np.arange(m), np.arange(m)], 1)
            r.update(contour(fr, fg, path))
            rows.append(r)
    return rows


if __name__ == "__main__":
    files = sorted(glob.glob(f"{D}/clips_*.npz"))
    with Pool(min(16, len(files))) as p:
        rows = [r for rs in p.map(do_speaker, files) for r in rs]
    with open(f"{D}/prosody_rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({k: (None if isinstance(v, float) and np.isnan(v) else (float(v) if isinstance(v, (np.floating, float)) else v)) for k, v in r.items()}) + "\n")
    print(len(rows), "rows")
