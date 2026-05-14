from __future__ import annotations
import torch
from torch import nn


class BatchExpander(nn.Module):
    def __init__(
        self: BatchExpander,
        expansion_factor: int = 2,
        prob_both_uncond: float = 0.04,
        prob_text_uncond: float = 0.01,
        stl_emb_dim: int = 256,
        txt_emb_dim: int = 256,
        init_mean: float = 0.0,
        init_std_dev: float = 1.0,
    ) -> None:
        super().__init__()
        self.e_factor = expansion_factor  # K_e
        self.p_both_uncond = prob_both_uncond
        self.p_text_uncond = prob_text_uncond
        self.mu_0 = init_mean
        self.sigma_0 = init_std_dev
        self.stl_emb_dim = stl_emb_dim
        self.txt_emb_dim = txt_emb_dim
        self.uncond_stl_emb = nn.Parameter(torch.randn(stl_emb_dim))
        self.uncond_txt_emb = nn.Parameter(torch.randn(txt_emb_dim))

    def sample(
        self: BatchExpander,
        z: torch.Tensor,        # (B, C, T)
        txt_emb: torch.Tensor,  # (B, C, T_txt)
        stl_emb: torch.Tensor,  # (B, C, T_stl)
        txt_msk: torch.Tensor,  # (B, 1, T_txt)
        lat_msk: torch.Tensor,  # (B, 1, T)
    ) -> tuple[torch.Tensor, ...]:
        B = z.size(0)
        device = z.device

        if self.e_factor == 1:
            t = torch.rand(B, device=device)
            z_0 = self.mu_0 + self.sigma_0 * torch.randn_like(z)
            return z, z_0, t, txt_emb, stl_emb, txt_msk, lat_msk

        txt_emb_aug = torch.repeat_interleave(txt_emb, self.e_factor, dim=0).to(device)
        stl_emb_aug = torch.repeat_interleave(stl_emb, self.e_factor, dim=0).to(device)
        # Add unconditional samples with probability p_both_uncond
        uncond_sample = torch.rand(B * self.e_factor, device=device)
        m_both_uncond = uncond_sample < self.p_both_uncond
        if m_both_uncond.any():
            # uncond_*emb: (C,) → (1, C, 1) broadcasts to (count, C, T_*)
            txt_emb_aug[m_both_uncond] = self.uncond_txt_emb[None, :, None].to(txt_emb_aug.dtype)
            stl_emb_aug[m_both_uncond] = self.uncond_stl_emb[None, :, None].to(stl_emb_aug.dtype)
        # Expand latent vector
        z_1 = torch.repeat_interleave(z, self.e_factor, dim=0).to(device)
        # Expand masks
        txt_msk_aug = torch.repeat_interleave(txt_msk, self.e_factor, dim=0).to(device)
        lat_msk_aug = torch.repeat_interleave(lat_msk, self.e_factor, dim=0).to(device)
        # Sample time steps and noise
        t = torch.rand(B * self.e_factor, device=device)
        z_0 = self.mu_0 + self.sigma_0 * torch.randn_like(z_1, device=device)
        return z_1, z_0, t, txt_emb_aug, stl_emb_aug, txt_msk_aug, lat_msk_aug
