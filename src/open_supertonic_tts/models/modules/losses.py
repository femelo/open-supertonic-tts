from __future__ import annotations
import math
from typing import Callable
import torch
from torch import nn
from torch.nn import functional as F
import torchaudio
from transformers import AutoModel
from open_supertonic_tts.models.modules.discriminators import (
    MultiPeriodDiscriminator,
    MultiResolutionDiscriminator,
    WavLMDiscriminator,
)


class SpectralConvergengeLoss(nn.Module):
    """Spectral convergence loss module."""

    def __init__(self: SpectralConvergengeLoss) -> None:
        """Initilize spectral convergence loss module."""
        super().__init__()

    def forward(
        self: SpectralConvergengeLoss,
        y_mag: torch.Tensor,
        y_hat_mag: torch.Tensor,
    ) -> torch.Tensor:
        """Calculate forward propagation.
        Args:
            y_mag (Tensor): Magnitude spectrogram of groundtruth signal (B, #frames, #freq_bins).
            y_hat_mag (Tensor): Magnitude spectrogram of predicted signal (B, #frames, #freq_bins).
        Returns:
            Tensor: Spectral convergence loss value.
        """
        return torch.norm(y_mag - y_hat_mag, p=1) / torch.norm(y_mag, p=1)


class STFTLoss(nn.Module):
    """STFT loss module."""

    def __init__(
        self: STFTLoss,
        fft_size: int = 1024,
        shift_size: int = 120,
        win_length: int = 600,
        window: Callable = torch.hann_window,
    ):
        """Initialize STFT loss module."""
        super().__init__()

        self.fft_size = fft_size
        self.shift_size = shift_size
        self.win_length = win_length
        self.to_mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=22050,
            n_fft=fft_size,
            win_length=win_length,
            hop_length=shift_size,
            window_fn=window,
        )

        self.spectral_convergenge_loss = SpectralConvergengeLoss()

    def forward(self: STFTLoss, y: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
        """Calculate forward propagation.
        Args:
            y (Tensor): Groundtruth signal (B, T).
            y_hat (Tensor): Predicted signal (B, T).
        Returns:
            Tensor: Spectral convergence loss value.
            Tensor: Log STFT magnitude loss value.
        """
        y_mag = self.to_mel(y)
        mean, std = -4, 4
        y_mag = (torch.log(1e-5 + y_mag) - mean) / std

        y_hat_mag = self.to_mel(y_hat)
        mean, std = -4, 4
        y_hat_mag = (torch.log(1e-5 + y_hat_mag) - mean) / std

        sc_loss = self.spectral_convergenge_loss(y_mag, y_hat_mag)    
        return sc_loss


class MultiResolutionSTFTLoss(nn.Module):
    """Multi resolution STFT loss module."""

    def __init__(
        self: MultiResolutionSTFTLoss,
        fft_sizes: tuple[int, ...] | list[int] = [1024, 2048, 512],
        hop_sizes: tuple[int, ...] | list[int] = [120, 240, 50],
        win_lengths: tuple[int, ...] | list[int] = [600, 1200, 240],
        window: Callable = torch.hann_window,
    ):
        """Initialize Multi resolution STFT loss module.
        Args:
            fft_sizes (list): list of FFT sizes.
            hop_sizes (list): list of hop sizes.
            win_lengths (list): list of window lengths.
            window (str): Window function type.
        """
        super().__init__()

        assert len(fft_sizes) == len(hop_sizes) == len(win_lengths)

        self.stft_losses = nn.ModuleList()
        for fs, ss, wl in zip(fft_sizes, hop_sizes, win_lengths):
            self.stft_losses += [STFTLoss(fs, ss, wl, window)]

    def forward(
        self: MultiResolutionSTFTLoss,
        y: torch.Tensor,
        y_hat: torch.Tensor,
    ) -> torch.Tensor:
        """Calculate forward propagation.
        Args:
            y (Tensor): Groundtruth signal (B, T).
            y_hat (Tensor): Predicted signal (B, T).
        Returns:
            Tensor: Multi resolution spectral convergence loss value.
            Tensor: Multi resolution log STFT magnitude loss value.
        """
        sc_loss = torch.tensor(0.0, device=y.device)
        for f in self.stft_losses:
            sc_l = f(y, y_hat)
            sc_loss += sc_l
        sc_loss /= len(self.stft_losses)

        return sc_loss


def feature_loss(
    fmap_r: list[torch.Tensor],
    fmap_g: list[torch.Tensor],
) -> torch.Tensor:
    loss = torch.tensor(0.0, device=fmap_g[0][0].device)
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            rl = rl.float().detach()
            gl = gl.float()
            loss += torch.mean(torch.abs(rl - gl))

    return loss * 2 / len(fmap_r)


def discriminator_loss(
    disc_real_outputs: list[torch.Tensor],
    disc_generated_outputs: list[torch.Tensor],
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    loss = torch.tensor(0.0, device=disc_generated_outputs[0].device)
    r_losses = []
    g_losses = []
    n = len(disc_real_outputs)
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        # Clamp logits to ±3: caps per-head loss at (1−(−3))²+(3²) = 16+9 = 25,
        # preventing runaway discriminator values from destabilising the generator.
        dr = dr.float().clamp(-3.0, 3.0)
        dg = dg.float().clamp(-3.0, 3.0)
        r_loss = torch.mean((1.0 - dr) ** 2)
        g_loss = torch.mean(dg ** 2)
        loss += r_loss + g_loss
        r_losses.append(r_loss.item())
        g_losses.append(g_loss.item())

    # Normalize by number of heads so the loss scale is independent of
    # how many discriminators are active.
    loss = loss / n
    return loss, r_losses, g_losses


def generator_loss(disc_outputs: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
    loss = torch.tensor(0.0, device=disc_outputs[0].device)
    gen_losses = []
    for dg in disc_outputs:
        # Same ±3 clamp as discriminator_loss: when D(fake)=−3 (discriminator wins),
        # generator loss = (1−(−3))² = 16 per head instead of (1−(−10))² = 121.
        dg = dg.float().clamp(-3.0, 3.0)
        l_dg = torch.mean((1.0 - dg) ** 2)
        gen_losses.append(l_dg)
        loss += l_dg

    # Normalize by number of heads so scale is independent of discriminator count.
    loss = loss / len(disc_outputs)
    return loss, gen_losses


def _tprls_l_rel(dr: torch.Tensor, dg: torch.Tensor) -> torch.Tensor:
    """Compute the L_rel term for TPRLS safely.

    torch.mean(tensor[mask]) returns NaN when the mask is all-False, which
    happens when the discriminator is saturated (all outputs clamped to ±3,
    so dr−dg is a constant and the median equals every element, leaving
    no values strictly below it).  We use a safe masked mean instead.
    """
    dr = dr.float().clamp(-3.0, 3.0)
    dg = dg.float().clamp(-3.0, 3.0)
    diff = dr - dg
    m_DG = torch.median(diff)
    mask = (diff < m_DG).float()
    diffs_sq = (diff - m_DG) ** 2
    # Safe mean: if mask is all-zero (saturated discriminator), L_rel = 0
    # and the loss contribution is tau - relu(tau - 0) = 0, providing no
    # gradient — correct behaviour when the discriminator is fully confident.
    n = mask.sum().clamp(min=1.0)
    return (diffs_sq * mask).sum() / n


""" https://dl.acm.org/doi/abs/10.1145/3573834.3574506 """
def discriminator_tprls_loss(
    disc_real_outputs: list[torch.Tensor],
    disc_generated_outputs: list[torch.Tensor],
) -> torch.Tensor:
    loss = torch.tensor(0.0, device=disc_generated_outputs[0].device)
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        tau = 0.04
        L_rel = _tprls_l_rel(dr, dg)
        loss += tau - F.relu(tau - L_rel)
    return loss


def generator_tprls_loss(
    disc_real_outputs: list[torch.Tensor],
    disc_generated_outputs: list[torch.Tensor],
) -> torch.Tensor:
    loss = torch.tensor(0.0, device=disc_generated_outputs[0].device)
    for dg, dr in zip(disc_real_outputs, disc_generated_outputs):
        tau = 0.04
        L_rel = _tprls_l_rel(dr, dg)
        loss += tau - F.relu(tau - L_rel)
    return loss


def kl_loss(
    z_p: torch.Tensor,
    logs_q: torch.Tensor,
    m_p: torch.Tensor,
    logs_p: torch.Tensor,
    z_mask: torch.Tensor,
) -> torch.Tensor:
    """
    z_p, logs_q: [b, h, t_t]
    m_p, logs_p: [b, h, t_t]
    """
    z_p = z_p.float()
    logs_q = logs_q.float()
    m_p = m_p.float()
    logs_p = logs_p.float()
    z_mask = z_mask.float()

    kl = logs_p - logs_q - 0.5
    kl += 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    kl = torch.sum(kl * z_mask)
    l_kl = kl / torch.sum(z_mask)
    return l_kl


class MelCepstralDistortion(nn.Module):
    """Mel Cepstral Distortion (MCD) in dB.

    MCD = (10 / ln 10) * sqrt(2) * mean_over_frames(
              sqrt( sum_{k=1}^{K} (c_k_ref - c_k_hat)^2 )
          )

    Cepstral coefficient C_0 (overall energy) is excluded following the
    standard MCD convention.  The mel spectrogram is computed internally
    from raw waveforms so that the metric is independent of the training
    mel filterbank configuration.
    """

    _SCALE: float = 10.0 / math.log(10) * math.sqrt(2)

    def __init__(
        self,
        sample_rate: int,
        n_mels: int = 80,
        n_mfcc: int = 24,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: int = 2048,
    ) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        # DCT matrix: (n_mels, n_mfcc+1) — we drop column 0 (C_0) after creation
        dct = torchaudio.functional.create_dct(n_mfcc + 1, n_mels, norm="ortho")
        # dct shape: (n_mels, n_mfcc+1) → keep columns 1..n_mfcc → (n_mels, n_mfcc)
        self.register_buffer("dct_mat", dct[:, 1:])  # (n_mels, n_mfcc)

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
        """Compute mean MCD over the batch.

        Args:
            y:     (B, 1, T) reference waveform, float32 in [-1, 1]
            y_hat: (B, 1, T) reconstructed waveform, same shape

        Returns:
            Scalar MCD in dB.
        """
        # (B, n_mels, T_frames)
        mel_y   = self.mel(y.squeeze(1))
        mel_hat = self.mel(y_hat.squeeze(1))

        log_mel_y   = torch.log(mel_y.clamp(min=1e-5))
        log_mel_hat = torch.log(mel_hat.clamp(min=1e-5))

        # (B, n_mfcc, T_frames)  via  (n_mels, n_mfcc)^T × (B, n_mels, T)
        mc_y   = torch.einsum("mk,bmt->bkt", self.dct_mat, log_mel_y)
        mc_hat = torch.einsum("mk,bmt->bkt", self.dct_mat, log_mel_hat)

        # per-frame L2 distance, then mean over time and batch
        mcd = (mc_y - mc_hat).pow(2).sum(dim=1).sqrt().mean()
        return self._SCALE * mcd


class GeneratorLoss(nn.Module):

    def __init__(
        self: GeneratorLoss,
        mpd: MultiPeriodDiscriminator,
        msd: MultiResolutionDiscriminator | None = None,
    ) -> None:
        super().__init__()
        self.mpd = mpd
        self.msd = msd

    def forward(self: GeneratorLoss, y: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
        # MPD
        y_df_hat_r, y_df_hat_g, fmap_f_r, fmap_f_g = self.mpd(y, y_hat)
        loss_fm_f = feature_loss(fmap_f_r, fmap_f_g)
        loss_gen_f, _losses_gen_f = generator_loss(y_df_hat_g)
        loss_rel = generator_tprls_loss(y_df_hat_r, y_df_hat_g)
        loss_gen_all = loss_gen_f + loss_fm_f

        # MSD
        if self.msd is not None:
            y_ds_hat_r, y_ds_hat_g, fmap_s_r, fmap_s_g = self.msd(y, y_hat)
            loss_fm_s = feature_loss(fmap_s_r, fmap_s_g)
            loss_gen_s, _losses_gen_s = generator_loss(y_ds_hat_g)
            loss_rel += generator_tprls_loss(y_ds_hat_r, y_ds_hat_g)
            loss_gen_all += loss_gen_s + loss_fm_s

        loss_gen_all += loss_rel

        return loss_gen_all.mean()


class DiscriminatorLoss(torch.nn.Module):

    def __init__(
        self: DiscriminatorLoss,
        mpd: MultiPeriodDiscriminator,
        msd: MultiResolutionDiscriminator | None = None,
    ) -> None:
        super().__init__()
        self.mpd = mpd
        self.msd = msd
        
    def forward(self: DiscriminatorLoss, y: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
        # MPD
        y_df_hat_r, y_df_hat_g, _, _ = self.mpd(y, y_hat)
        loss_disc_f, _losses_disc_f_r, _losses_disc_f_g = discriminator_loss(y_df_hat_r, y_df_hat_g)
        # NOTE: discriminator_tprls_loss is intentionally excluded from the discriminator
        # update. Its unbounded squared term (dr - dg)² causes loss_dsc to grow to 30–40+
        # as the discriminator separates real from fake, which in turn drives loss_gen to
        # 300+ and destabilises training. It is kept in GeneratorLoss where the relativistic
        # signal is useful but does not feed back into discriminator weight updates.
        # loss_rel = discriminator_tprls_loss(y_df_hat_r, y_df_hat_g)
        d_loss = loss_disc_f

        # MSD
        if self.msd is not None:
            y_ds_hat_r, y_ds_hat_g, _, _ = self.msd(y, y_hat)
            loss_disc_s, _losses_disc_s_r, _losses_disc_s_g = discriminator_loss(y_ds_hat_r, y_ds_hat_g)
            # loss_rel += discriminator_tprls_loss(y_ds_hat_r, y_ds_hat_g)
            d_loss += loss_disc_s

        # d_loss += loss_rel

        return d_loss.mean()


class WavLMLoss(nn.Module):

    def __init__(
        self: WavLMLoss,
        model: str,
        wd: WavLMDiscriminator,
        model_sr: int,
        slm_sr: int = 16000,
        layers_to_match: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.wavlm = AutoModel.from_pretrained(model)
        for param in self.wavlm.base_model.parameters():
            param.requires_grad = False
        self.wd = wd
        self.resample = torchaudio.transforms.Resample(model_sr, slm_sr)
        n_wavlm_layers = len(self.wavlm.base_model.encoder.layers)
        self.layers_to_match: list[int] = layers_to_match if layers_to_match is not None else list(range(7))
        assert all(0 <= i < n_wavlm_layers for i in self.layers_to_match), \
            f"layers_to_match indices must be in [0, {n_wavlm_layers}), got {self.layers_to_match}"

    def _select(self: WavLMLoss, embeddings: tuple | list) -> list[torch.Tensor]:
        return [embeddings[i] for i in self.layers_to_match]

    def encode(self: WavLMLoss, x: torch.Tensor) -> list[torch.Tensor]:
        x_r = self.resample(x)
        embeddings = self.wavlm(input_values=x_r.squeeze(1), output_hidden_states=True).hidden_states
        return list(embeddings)

    def forward(self: WavLMLoss, y_wav: torch.Tensor, y_rec: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            wav_16 = self.resample(y_wav)
            wav_embeddings = self.wavlm(input_values=wav_16.squeeze(), output_hidden_states=True).hidden_states
        rec_16 = self.resample(y_rec)
        rec_embeddings = self.wavlm(input_values=rec_16.squeeze(), output_hidden_states=True).hidden_states

        floss = torch.tensor(0.0, device=rec_embeddings[0].device)
        for er, eg in zip(self._select(wav_embeddings), self._select(rec_embeddings)):
            floss += torch.mean(torch.abs(er - eg))

        return floss.mean()

    def generator(self: WavLMLoss, y_rec: torch.Tensor) -> torch.Tensor:
        rec_16 = self.resample(y_rec)
        rec_embeddings = self.wavlm(input_values=rec_16.squeeze(), output_hidden_states=True).hidden_states
        rec_embeddings = torch.stack(self._select(rec_embeddings), dim=1).transpose(-1, -2).flatten(start_dim=1, end_dim=2)
        y_df_hat_g = self.wd(rec_embeddings)
        loss_gen = torch.mean((1.0 - y_df_hat_g) ** 2)

        return loss_gen

    def discriminator(self: WavLMLoss, y_wav: torch.Tensor, y_rec: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            wav_16 = self.resample(y_wav)
            wav_embeddings = self.wavlm(input_values=wav_16.squeeze(), output_hidden_states=True).hidden_states
            rec_16 = self.resample(y_rec)
            rec_embeddings = self.wavlm(input_values=rec_16.squeeze(), output_hidden_states=True).hidden_states

            y_wav_embeddings = torch.stack(self._select(wav_embeddings), dim=1).transpose(-1, -2).flatten(start_dim=1, end_dim=2)
            y_rec_embeddings = torch.stack(self._select(rec_embeddings), dim=1).transpose(-1, -2).flatten(start_dim=1, end_dim=2)

        y_d_rs = self.wd(y_wav_embeddings)
        y_d_gs = self.wd(y_rec_embeddings)

        y_df_hat_r, y_df_hat_g = y_d_rs, y_d_gs

        r_loss = torch.mean((1.0 - y_df_hat_r) ** 2)
        g_loss = torch.mean((y_df_hat_g) ** 2)
        loss_disc_f = r_loss + g_loss

        return loss_disc_f.mean()

    def discriminator_forward(self: WavLMLoss, y_wav: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            wav_16 = self.resample(y_wav)
            wav_embeddings = self.wavlm(input_values=wav_16.squeeze(), output_hidden_states=True).hidden_states
            y_wav_embeddings = torch.stack(self._select(wav_embeddings), dim=1).transpose(-1, -2).flatten(start_dim=1, end_dim=2)

        y_d_rs = self.wd(y_wav_embeddings)

        return y_d_rs

    def loss_from_embeddings(
        self: WavLMLoss,
        wav_embeddings: list[torch.Tensor],
        rec_embeddings: list[torch.Tensor],
    ) -> torch.Tensor:
        floss = torch.tensor(0.0, device=rec_embeddings[0].device)
        for er, eg in zip(self._select(wav_embeddings), self._select(rec_embeddings)):
            floss += torch.mean(torch.abs(er - eg))

        return floss.mean()

    def generator_from_embeddings(
        self: WavLMLoss,
        rec_embeddings: list[torch.Tensor],
    ) -> torch.Tensor:
        y_rec_embeddings = torch.stack(self._select(rec_embeddings), dim=1).transpose(-1, -2).flatten(start_dim=1, end_dim=2)
        y_df_hat_g = self.wd(y_rec_embeddings)
        loss_gen = torch.mean((1.0 - y_df_hat_g) ** 2)

        return loss_gen

    def discriminator_from_embeddings(
        self: WavLMLoss,
        wav_embeddings: list[torch.Tensor],
        rec_embeddings: list[torch.Tensor],
    ) -> torch.Tensor:
        y_wav_embeddings = torch.stack(self._select(wav_embeddings), dim=1).transpose(-1, -2).flatten(start_dim=1, end_dim=2)
        y_rec_embeddings = torch.stack(self._select(rec_embeddings), dim=1).transpose(-1, -2).flatten(start_dim=1, end_dim=2)
        y_d_rs = self.wd(y_wav_embeddings)
        y_d_gs = self.wd(y_rec_embeddings)

        y_df_hat_r, y_df_hat_g = y_d_rs, y_d_gs

        r_loss = torch.mean((1.0 - y_df_hat_r) ** 2)
        g_loss = torch.mean((y_df_hat_g) ** 2)
        loss_disc_f = r_loss + g_loss

        return loss_disc_f.mean()
