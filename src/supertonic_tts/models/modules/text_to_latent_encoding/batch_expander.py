from __future__ import annotations
import torch
from torch import nn


class BatchExpander(nn.Module):
    def __init__(
        self: BatchExpander,
        expansion_factor: int = 2,
        prob_both_uncond: float = 0.04,
        prob_text_uncond: float = 0.01,
        lref_embed_dim: int = 256,
        text_embed_dim: int = 256,
        init_mean: float = 0.0,
        init_std_dev: float = 1.0,
    ) -> None:
        super().__init__()
        self.e_factor = expansion_factor  # K_e
        self.p_both_uncond = prob_both_uncond
        self.p_text_uncond = prob_text_uncond
        self.mu_0 = init_mean
        self.sigma_0 = init_std_dev
        self.lref_embed_dim = lref_embed_dim
        self.text_embed_dim = text_embed_dim
        self.uncond_lref_embed = nn.Parameter(torch.randn(lref_embed_dim))
        self.uncond_text_embed = nn.Parameter(torch.randn(text_embed_dim))

    def sample(
        self: BatchExpander,
        z: torch.Tensor,  # (B, T, C)
        lat_mask: torch.Tensor,  # (B, T)
        time_embed: torch.Tensor,  # (B, T_tim, C)
        lref_embed: torch.Tensor,  # (B, T_ref, C)
        text_embed: torch.Tensor,  # (B, T_txt, C)
    ) -> tuple[torch.Tensor, ...]:
        B = z.size(0)
        device = z.device
        # Expand time, style, and text embeddings by repeating each sample e_factor times
        time_embed_aug = torch.repeat_interleave(time_embed, self.e_factor, dim=0).to(
            device
        )
        lref_embed_aug = torch.repeat_interleave(lref_embed, self.e_factor, dim=0).to(
            device
        )
        text_embed_aug = torch.repeat_interleave(text_embed, self.e_factor, dim=0).to(
            device
        )
        # Add unconditional samples with probability p_both_uncond
        uncond_sample = torch.rand(B * self.e_factor, device=device)
        m_both_uncond = uncond_sample < self.p_both_uncond
        if m_both_uncond.any():
            lref_len = lref_embed.size(1)
            text_len = text_embed.size(1)
            lref_embed_aug[m_both_uncond, ...] = self.uncond_lref_embed[
                None, None, :
            ].expand(-1, lref_len, -1)
            text_embed_aug[m_both_uncond, ...] = self.uncond_text_embed[
                None, None, :
            ].expand(-1, text_len, -1)
        # Expand latent vector
        z_1 = torch.repeat_interleave(z, self.e_factor, dim=0).to(device)
        # Epand latent mask
        lat_mask_aug = torch.repeat_interleave(lat_mask, self.e_factor, dim=0).to(
            device
        )
        # Sample time steps and noise
        t = torch.rand((B * self.e_factor, 1, 1), device=device)
        z_0 = self.mu_0 + self.sigma_0 * torch.randn_like(z_1, device=device)
        return z_1, z_0, t, lat_mask_aug, time_embed_aug, lref_embed_aug, text_embed_aug
