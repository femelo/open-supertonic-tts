from __future__ import annotations
import torch
from torch import nn


class BatchExpander(nn.Module):
    def __init__(
        self: BatchExpander,
        expansion_factor: int = 2,
        p_uncond: float = 0.05,
        lref_embed_dim: int = 128,
        text_embed_dim: int = 128,
        init_mean: float = 0.0,
        init_std_dev: float = 1.0,
        sigma_min: float = 1e-8,
    ) -> None:
        super().__init__()
        self.e_factor = expansion_factor  # K_e
        self.p_uncond = p_uncond
        self.mu_0 = init_mean
        self.sigma_0 = init_std_dev
        self.alpha = 1.0 - sigma_min
        self.uncond_lref_embed = nn.Parameter(torch.randn(lref_embed_dim))
        self.uncond_text_embed = nn.Parameter(torch.randn(text_embed_dim))

    def sample(
        self: BatchExpander,
        x: torch.Tensor,  # (B, T, C)
        time_embed: torch.Tensor,  # (B, T_tim, C)
        lref_embed: torch.Tensor,  # (B, T_ref, C)
        text_embed: torch.Tensor,  # (B, T_txt, C)
    ) -> tuple[torch.Tensor, ...]:
        B = x.size(0)
        device = x.device
        time_embed_expanded = torch.repeat_interleave(
            time_embed, self.e_factor, dim=0
        ).to(device)
        lref_embed_expanded = torch.repeat_interleave(
            lref_embed, self.e_factor, dim=0
        ).to(device)
        text_embed_expanded = torch.repeat_interleave(
            text_embed, self.e_factor, dim=0
        ).to(device)
        # Add unconditional samples with probability p_uncond
        m_uncond = torch.rand(B * self.e_factor) < self.p_uncond
        if m_uncond.any():
            n_uncond = int(m_uncond.sum().item())
            lref_len = lref_embed.size(1)
            text_len = text_embed.size(1)
            lref_embed_expanded[m_uncond, ...] = self.uncond_lref_embed[
                None, None, :
            ].expand(n_uncond, lref_len, -1)
            text_embed_expanded[m_uncond, ...] = self.uncond_text_embed[
                None, None, :
            ].expand(n_uncond, text_len, -1)
        t = torch.rand((B * self.e_factor, 1, 1), device=device)
        x_expanded = torch.repeat_interleave(x, self.e_factor, dim=0).to(device)
        x_0 = (self.mu_0 + self.sigma_0 * torch.randn_like(x_expanded)).to(device)
        x_t = (1.0 - self.alpha * t) * x_0 + t * x_expanded
        dx_t = x_t - self.alpha * x_0
        return x_t, dx_t, time_embed_expanded, lref_embed_expanded, text_embed_expanded
