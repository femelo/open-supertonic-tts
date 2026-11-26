"""Random channel degradations for reference audio.

Used to train style encoders that read a voice through a bad channel —
telephone and broadcast band limits, codecs, rooms, noise, cheap
microphones — while the training target stays clean, so the encoder learns
the voice and ignores the recording.

Every effect preserves length (and, up to a codec delay that is measured and
removed, alignment), so a degraded latent lines up frame by frame with the
clean one.  The result is RMS-normalized like the preprocessing cache
(linear RMS 0.1).

    rng = random.Random(seed)
    audio_deg, desc = degrade(audio, rng)     # (1, T) at 44.1 kHz
"""
from __future__ import annotations

import math
import random
import subprocess

import numpy as np
import torch
import torchaudio.functional as AF

SR = 44100

# Probability that each effect is part of the chain (applied in this order)
EFFECT_PROBS = {
    "eq": 0.40,
    "reverb": 0.30,
    "bandlimit": 0.50,
    "noise": 0.40,
    "codec": 0.35,
    "clip": 0.10,
}


# ---------------------------------------------------------------------------
# Effects: (1, T) float32 at SR → (1, T) float32
# ---------------------------------------------------------------------------

def _loguniform(rng: random.Random, lo: float, hi: float) -> float:
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def eq(x: torch.Tensor, rng: random.Random) -> tuple[torch.Tensor, str]:
    parts = []
    if rng.random() < 0.5:
        fc = _loguniform(rng, 60, 300)
        x = AF.highpass_biquad(x, SR, fc)
        parts.append(f"hp{fc:.0f}")
    for _ in range(rng.randint(1, 2)):
        f0 = _loguniform(rng, 150, 7000)
        gain = rng.uniform(-10, 8)
        q = rng.uniform(0.5, 2.5)
        x = AF.equalizer_biquad(x, SR, f0, gain, q)
        parts.append(f"pk{f0:.0f}{gain:+.0f}dB")
    return x, "eq(" + ",".join(parts) + ")"


def reverb(x: torch.Tensor, rng: random.Random) -> tuple[torch.Tensor, str]:
    """Exponentially decaying noise tail after a unit direct path."""
    rt60 = rng.uniform(0.2, 1.0)
    drr_db = rng.uniform(0, 10)                       # direct-to-reverberant ratio
    n = int(rt60 * 1.2 * SR)
    t = torch.arange(n, dtype=torch.float32) / SR
    g = torch.Generator().manual_seed(rng.randrange(2**31))
    tail = torch.randn(n, generator=g) * torch.exp(-6.908 * t / rt60)
    tail[: int(0.002 * SR)] = 0                       # 2 ms gap before reflections
    tail = tail / tail.norm() * 10 ** (-drr_db / 20)
    rir = tail
    rir[0] = 1.0
    y = AF.fftconvolve(x, rir[None])[..., : x.size(-1)]
    return y, f"reverb(rt{rt60:.2f},drr{drr_db:.0f})"


def bandlimit(x: torch.Tensor, rng: random.Random) -> tuple[torch.Tensor, str]:
    sr = rng.choices([8000, 11025, 16000, 22050], weights=[0.25, 0.15, 0.4, 0.2])[0]
    y = AF.resample(AF.resample(x, SR, sr), sr, SR)
    return _fit(y, x.size(-1)), f"bl({sr})"


def noise(x: torch.Tensor, rng: random.Random) -> tuple[torch.Tensor, str]:
    snr = rng.uniform(5, 30)
    alpha = rng.uniform(0, 2)                         # 0 white … 1 pink … 2 brown
    g = torch.Generator().manual_seed(rng.randrange(2**31))
    T = x.size(-1)
    spec = torch.fft.rfft(torch.randn(T, generator=g))
    f = torch.arange(spec.numel(), dtype=torch.float32).clamp(min=1)
    n = torch.fft.irfft(spec / f ** (alpha / 2), n=T)
    desc = f"noise(snr{snr:.0f},a{alpha:.1f}"
    if rng.random() < 0.2:                            # mains hum + harmonics
        f0 = rng.choice([50, 60])
        tt = torch.arange(T, dtype=torch.float32) / SR
        hum = sum(math.pow(0.5, k) * torch.sin(2 * math.pi * f0 * (k + 1) * tt) for k in range(3))
        n = n / n.norm() + hum / hum.norm() * rng.uniform(0.3, 1.0)
        desc += f",hum{f0}"
    sig_p = x.pow(2).mean()
    n = n / n.pow(2).mean().clamp(min=1e-12).sqrt() * (sig_p / 10 ** (snr / 10)).sqrt()
    return x + n[None], desc + ")"


# (name, weight, encode args, container, decode args) — rates chosen per codec.
# The container is "write:read" when ffmpeg's muxer and demuxer names differ.
_CODECS = [
    ("mp3", 0.35, lambda r: ["-ar", str(r.choice([16000, 22050, 44100])), "-c:a", "libmp3lame",
                             "-b:a", f"{r.choice([16, 24, 32, 48])}k"], "mp3", []),
    ("opus", 0.20, lambda r: ["-ar", "48000", "-c:a", "libopus",
                              "-b:a", f"{r.choice([8, 12, 16, 24])}k"], "ogg", []),
    ("aac", 0.20, lambda r: ["-ar", "22050", "-c:a", "aac", "-b:a", f"{r.choice([24, 32, 48])}k"],
     "adts:aac", []),
    ("gsm", 0.10, lambda r: ["-ar", "8000", "-c:a", "libgsm"], "gsm", ["-ar", "8000"]),
    ("mulaw", 0.15, lambda r: ["-ar", "8000", "-c:a", "pcm_mulaw"], "mulaw", ["-ar", "8000", "-ac", "1"]),
]


def _ffmpeg(args: list[str], data: bytes) -> bytes:
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", *args],
        input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if out.returncode != 0:
        raise RuntimeError(f"ffmpeg {' '.join(args)}: {out.stderr.decode(errors='replace').strip()}")
    return out.stdout


def codec(x: torch.Tensor, rng: random.Random) -> tuple[torch.Tensor, str]:
    name, _, enc_args, fmt, dec_in = rng.choices(_CODECS, weights=[c[1] for c in _CODECS])[0]
    eargs = enc_args(rng)
    fmt_w, _, fmt_r = fmt.partition(":")
    raw = x.reshape(-1).clamp(-1, 1).numpy().astype(np.float32).tobytes()
    try:
        enc = _ffmpeg(["-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0", *eargs,
                       "-ac", "1", "-f", fmt_w, "pipe:1"], raw)
        dec = _ffmpeg(["-f", fmt_r or fmt_w, *dec_in, "-i", "pipe:0", "-f", "f32le",
                       "-ar", str(SR), "-ac", "1", "pipe:1"], enc)
    except RuntimeError:
        return x, f"{name}(failed)"               # leave the clip as it was
    y = torch.from_numpy(np.frombuffer(dec, dtype=np.float32).copy())[None]
    y = _align(y, x)
    detail = next((a for a in eargs if a.endswith("k")), eargs[1])
    return y, f"{name}({detail})"


def clip(x: torch.Tensor, rng: random.Random) -> tuple[torch.Tensor, str]:
    drive = 10 ** (rng.uniform(3, 12) / 20)
    y = x / x.abs().max().clamp(min=1e-6) * drive
    if rng.random() < 0.5:
        y = torch.tanh(y)
        kind = "soft"
    else:
        y = y.clamp(-1, 1)
        kind = "hard"
    return y, f"clip({kind},{20 * math.log10(drive):.0f}dB)"


EFFECTS = {"eq": eq, "reverb": reverb, "bandlimit": bandlimit, "noise": noise,
           "codec": codec, "clip": clip}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fit(y: torch.Tensor, n: int) -> torch.Tensor:
    """Trim or zero-pad the time axis to n samples."""
    if y.size(-1) >= n:
        return y[..., :n]
    return torch.nn.functional.pad(y, (0, n - y.size(-1)))


def _align(y: torch.Tensor, ref: torch.Tensor, max_lag: int = 4096) -> torch.Tensor:
    """Remove a codec delay (≤ max_lag samples) by cross-correlation, then fit length."""
    n = ref.size(-1)
    a, b = ref.reshape(-1), _fit(y, n).reshape(-1)
    L = 1 << (2 * n - 1).bit_length()
    xc = torch.fft.irfft(torch.fft.rfft(b, L) * torch.fft.rfft(a, L).conj(), L)
    lags = torch.cat([xc[: max_lag + 1], xc[-max_lag:]])            # lag 0..max, -max..-1
    i = int(lags.argmax())
    lag = i if i <= max_lag else i - len(lags)
    y = y.reshape(-1)
    y = y[lag:] if lag > 0 else torch.nn.functional.pad(y, (-lag, 0))
    return _fit(y[None], n)


def rms_normalize(x: torch.Tensor, target: float = 0.1) -> torch.Tensor:
    rms = x.pow(2).mean().sqrt()
    return (x * (target / rms)).clamp(-1, 1) if rms > 1e-8 else x


def degrade(x: torch.Tensor, rng: random.Random) -> tuple[torch.Tensor, str]:
    """Apply a random chain of at least one effect; returns (audio, description)."""
    x = x.float().reshape(1, -1)
    n = x.size(-1)
    chain = [k for k, p in EFFECT_PROBS.items() if rng.random() < p]
    if not chain:
        chain = [rng.choices(list(EFFECT_PROBS), weights=list(EFFECT_PROBS.values()))[0]]
        chain.sort(key=list(EFFECT_PROBS).index)
    descs = []
    for name in chain:
        x, d = EFFECTS[name](x, rng)
        x = _fit(x, n)
        descs.append(d)
    return rms_normalize(x), " ".join(descs)
