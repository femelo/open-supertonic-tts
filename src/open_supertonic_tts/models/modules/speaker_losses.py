"""Speaker-similarity losses on generated audio.

Used by ``train_style_encoder_sampling``: the style encoder is trained by
comparing speech synthesized with its style against the target utterance in
WavLM feature space (timbre and texture) and through a differentiable
autocorrelation pitch term.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def _autocorrelation_pitch_loss(
    gen_audio: Tensor,
    tgt_audio: Tensor,
    sample_rate: int = 16000,
    min_pitch_hz: int = 60,
    max_pitch_hz: int = 500,
) -> Tensor:
    """Differentiable periodicity loss via Wiener-Khinchin autocorrelation.

    Isolates the physical rhythm of the vocal cords (F0) from volume and formants.
    The autocorrelation function of a perfectly-pitched voice shows an unmistakable
    spike at the lag corresponding to the glottal cycle period, regardless of vocal
    quality (metallic, breathy, fry, etc.).

    Steps:
      1. Zero-pad to the next power of 2 to prevent circular convolution.
      2. rfft → power spectrum (|FFT|²) → irfft = time-domain autocorrelation.
      3. Energy-normalise by lag-0 (total power) so the function lives in [−1, 1]
         and is completely independent of loudness.
      4. Slice the lag range corresponding to human F0 (default 60–500 Hz ≈ lags
         32–266 samples at 16 kHz) and apply L1 loss on that slice.

    Because PyTorch FFT is fully differentiable, gradients flow back through the
    power spectrum into the generated waveform.

    audio inputs: (B, T) at `sample_rate` Hz (16 kHz after WavLM resampling)
    """
    if gen_audio.dim() == 3:
        gen_audio = gen_audio.squeeze(1)
        tgt_audio = tgt_audio.squeeze(1)

    n = gen_audio.size(-1)
    n_fft = 2 ** math.ceil(math.log2(2 * n - 1))

    gen_fft = torch.fft.rfft(gen_audio.float(), n=n_fft)
    tgt_fft = torch.fft.rfft(tgt_audio.float(), n=n_fft)

    gen_power = torch.abs(gen_fft) ** 2
    tgt_power = torch.abs(tgt_fft) ** 2

    gen_autocorr = torch.fft.irfft(gen_power, n=n_fft)[..., :n]
    tgt_autocorr = torch.fft.irfft(tgt_power, n=n_fft)[..., :n]

    # Normalise by lag-0 (total energy) → bounded in [−1, 1], volume-invariant
    gen_autocorr = gen_autocorr / (gen_autocorr[..., 0:1] + 1e-7)
    tgt_autocorr = tgt_autocorr / (tgt_autocorr[..., 0:1] + 1e-7)

    lag_min = int(sample_rate / max_pitch_hz)   # ~32 samples at 16 kHz / 500 Hz
    lag_max = int(sample_rate / min_pitch_hz)   # ~266 samples at 16 kHz / 60 Hz

    return F.l1_loss(gen_autocorr[..., lag_min:lag_max], tgt_autocorr[..., lag_min:lag_max])


def _wavlm_speaker_loss(
    feat_gen_l3: Tensor,
    feat_tgt_l3: Tensor,
    feat_gen_l6: Tensor,
    feat_tgt_l6: Tensor,
    energy_threshold: float = 0.025,
    window_size: int = 16,
    step_size: int = 4,
    texture_magnitude_weight: float = 0.5,
    texture_weight: float = 1.2,
) -> Tensor:
    """Dual-layer sliding-window angular distance (identity + texture).

    Layer 3 → static identity / throat shape (mean per window).
    Layer 6 → dynamic texture / vocal fry (std per window).

    Pitch anchoring is handled externally by `_autocorrelation_pitch_loss` on raw
    audio (Wiener-Khinchin autocorrelation, physically exact) rather than by a neural proxy layer.

    VAD mask is derived from Layer-3 target energy and applied identically to
    all four tensors so both layers share the exact same temporal support.

    Sliding windows (unfold) give (T_active − window_size) // step_size + 1
    overlapping windows of `window_size` frames (~320 ms at WavLM's ~50 Hz).
    Utterances shorter than `window_size` active frames are skipped.

    Texture has two axes:
      • Shape — angular distance on L6 std vectors (direction of fry).
      • Depth — L1 penalty on the L2 norms of those vectors (amount of fry).

    Total per item = identity + texture_weight × (texture_angle + texture_magnitude_weight × texture_magnitude).
    """
    B, T_gen, H = feat_gen_l3.shape
    T = min(T_gen, feat_tgt_l3.size(1))

    feat_gen_l3 = feat_gen_l3[:, :T, :]
    feat_tgt_l3 = feat_tgt_l3[:, :T, :]
    feat_gen_l6 = feat_gen_l6[:, :T, :]
    feat_tgt_l6 = feat_tgt_l6[:, :T, :]

    energy_tgt = torch.norm(feat_tgt_l3, dim=-1)   # (B, T) — VAD from L3

    loss_identity_total     = feat_gen_l3.new_zeros(1).squeeze()
    loss_texture_cos_total  = feat_gen_l6.new_zeros(1).squeeze()
    loss_texture_mag_total  = feat_gen_l6.new_zeros(1).squeeze()
    valid_batches = 0

    for b in range(B):
        max_e = energy_tgt[b].max()
        vad   = energy_tgt[b] > (max_e * energy_threshold)   # (T,)

        act_gen_l3 = feat_gen_l3[b][vad]
        act_tgt_l3 = feat_tgt_l3[b][vad]
        act_gen_l6 = feat_gen_l6[b][vad]
        act_tgt_l6 = feat_tgt_l6[b][vad]

        T_active = act_gen_l3.size(0)
        if T_active < window_size:
            continue

        # Sliding windows: (T_active, H).unfold(0, W, S) → (n_win, H, W).transpose → (n_win, W, H)
        gen_blocks_l3 = act_gen_l3.unfold(0, window_size, step_size).transpose(1, 2)
        tgt_blocks_l3 = act_tgt_l3.unfold(0, window_size, step_size).transpose(1, 2)
        gen_blocks_l6 = act_gen_l6.unfold(0, window_size, step_size).transpose(1, 2)
        tgt_blocks_l6 = act_tgt_l6.unfold(0, window_size, step_size).transpose(1, 2)
        # shapes: (n_win, window_size, H)

        # Layer 3 — identity / throat shape (mean per window)
        gen_mean_l3 = gen_blocks_l3.mean(dim=1)   # (n_win, H)
        tgt_mean_l3 = tgt_blocks_l3.mean(dim=1)
        sim_l3 = torch.clamp(F.cosine_similarity(gen_mean_l3, tgt_mean_l3, dim=-1), -0.99999, 0.99999)
        loss_identity_total = loss_identity_total + torch.arccos(sim_l3).mean() / math.pi

        # Layer 6 — texture / vocal fry (std per window)
        gen_std_l6 = gen_blocks_l6.std(dim=1)     # (n_win, H)
        tgt_std_l6 = tgt_blocks_l6.std(dim=1)
        sim_l6 = torch.clamp(F.cosine_similarity(gen_std_l6, tgt_std_l6, dim=-1), -0.99999, 0.99999)
        loss_texture_cos_total = loss_texture_cos_total + torch.arccos(sim_l6).mean() / math.pi

        gen_std_norm = torch.norm(gen_std_l6, p=2, dim=-1)   # (n_win,)
        tgt_std_norm = torch.norm(tgt_std_l6, p=2, dim=-1)
        loss_texture_mag_total = loss_texture_mag_total + F.l1_loss(gen_std_norm, tgt_std_norm)

        valid_batches += 1

    if valid_batches == 0:
        z = feat_gen_l3.sum() * 0.0 + feat_gen_l6.sum() * 0.0
        return z, z, z, z

    timbre      = loss_identity_total / valid_batches
    tex_cos     = loss_texture_cos_total / valid_batches
    tex_mag     = loss_texture_mag_total / valid_batches
    combined    = timbre + texture_weight * (tex_cos + texture_magnitude_weight * tex_mag)
    return combined, timbre, tex_cos, tex_mag



autocorrelation_pitch_loss = _autocorrelation_pitch_loss
wavlm_speaker_loss = _wavlm_speaker_loss
