from __future__ import annotations
import torch
from torch import nn


class BatchExpander(nn.Module):
    """Context-sharing batch expansion + CFG condition dropout (paper §3.2.2).

    Each condition is encoded once and shared by ``expansion_factor`` (K_e)
    noise/timestep pairs.  Per expanded sample, with probability
    ``prob_both_uncond`` text and style are both replaced by learned
    unconditional embeddings, and with probability ``prob_text_uncond`` only
    the text is.  Defaults follow tts.json ``ttl.uncond_masker``
    (0.04 / 0.01, one unconditional style vector per style slot, init std 0.1).
    """

    def __init__(
        self: BatchExpander,
        expansion_factor: int = 2,
        prob_both_uncond: float = 0.04,
        prob_text_uncond: float = 0.01,
        stl_emb_dim: int = 256,
        txt_emb_dim: int = 256,
        init_mean: float = 0.0,
        init_std_dev: float = 1.0,
        n_style: int | None = 50,
        uncond_init_std: float = 0.1,
        t_max: float = 1.0,
    ) -> None:
        super().__init__()
        # Time steps are drawn from U(0, t_max).  Below 1 only when training a
        # style encoder through a frozen vector field: near t = 1 the target is
        # unpredictable and a style can lower the L1 loss by damping the field,
        # which oversmooths sampled speech.
        self.t_max = t_max
        self.e_factor = expansion_factor  # K_e
        self.p_both_uncond = prob_both_uncond
        self.p_text_uncond = prob_text_uncond
        self.mu_0 = init_mean          # noise distribution z_0 ~ N(mu_0, sigma_0²)
        self.sigma_0 = init_std_dev
        self.stl_emb_dim = stl_emb_dim
        self.txt_emb_dim = txt_emb_dim
        self.n_style = n_style
        # Unconditional style: one vector per slot (stl_dim, n_style), or a single
        # vector shared by every slot when n_style is None.
        stl_shape = (stl_emb_dim, n_style) if n_style else (stl_emb_dim,)
        self.uncond_stl_emb = nn.Parameter(uncond_init_std * torch.randn(stl_shape))
        self.uncond_txt_emb = nn.Parameter(uncond_init_std * torch.randn(txt_emb_dim))

    def _uncond_stl(self: BatchExpander) -> torch.Tensor:
        """Unconditional style broadcastable to (B, stl_dim, n_style)."""
        u = self.uncond_stl_emb
        return u[None] if u.dim() == 2 else u[None, :, None]

    def sample(
        self: BatchExpander,
        z: torch.Tensor,        # (B, C, T)
        txt_emb: torch.Tensor,  # (B, C, T_txt)
        stl_emb: torch.Tensor,  # (B, C, T_stl)
        txt_msk: torch.Tensor,  # (B, 1, T_txt)
        lat_msk: torch.Tensor,  # (B, 1, T)
    ) -> tuple[torch.Tensor, ...]:
        B = z.size(0)
        e = self.e_factor
        device = z.device

        txt_emb_aug = torch.repeat_interleave(txt_emb, e, dim=0)
        stl_emb_aug = torch.repeat_interleave(stl_emb, e, dim=0)

        # Condition dropout for CFG
        if self.p_both_uncond > 0.0 or self.p_text_uncond > 0.0:
            u = torch.rand(B * e, device=device)
            drop_both = u < self.p_both_uncond
            drop_text = u < self.p_both_uncond + self.p_text_uncond
            uncond_txt = self.uncond_txt_emb[None, :, None].to(txt_emb_aug.dtype)
            uncond_stl = self._uncond_stl().to(stl_emb_aug.dtype)
            txt_emb_aug = torch.where(drop_text[:, None, None], uncond_txt, txt_emb_aug)
            stl_emb_aug = torch.where(drop_both[:, None, None], uncond_stl, stl_emb_aug)

        z_1 = torch.repeat_interleave(z, e, dim=0)
        txt_msk_aug = torch.repeat_interleave(txt_msk, e, dim=0)
        lat_msk_aug = torch.repeat_interleave(lat_msk, e, dim=0)
        # Time steps and noise, one pair per expanded sample
        t = torch.rand(B * e, device=device) * getattr(self, "t_max", 1.0)
        z_0 = self.mu_0 + self.sigma_0 * torch.randn_like(z_1)
        return z_1, z_0, t, txt_emb_aug, stl_emb_aug, txt_msk_aug, lat_msk_aug
