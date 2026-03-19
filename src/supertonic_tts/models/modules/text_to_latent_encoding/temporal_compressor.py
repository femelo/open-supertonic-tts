from __future__ import annotations
import torch
import torch.nn as nn


class TemporalLatentCompressor(nn.Module):
    """Lossless temporal compression / decompression of latent sequences.

    Tensors are channels-first: ``(B, C, T)``.

    ``compress`` is the **exact inverse** of the decoder's codebook
    interleaving step::

        reshape(B, n_ch, n_cb, T) → permute(0,1,3,2) → reshape(B, n_ch, T×n_cb)

    ``decompress`` **is** that interleaving step, so::

        decompress(compress(x)) == x   (up to zero-padding)
        compress(decompress(z)) == z

    Parameters
    ----------
    input_dim:
        Number of channels in the *uncompressed* representation (``n_ch``,
        e.g. 24 = ``lat_channels``).
    output_dim:
        Number of channels in the *compressed* representation
        (``n_ch × n_cb``, e.g. 144).  Must be a multiple of ``input_dim``.
    """

    def __init__(
        self: TemporalLatentCompressor,
        input_dim: int = 24,
        output_dim: int = 144,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        if output_dim % input_dim != 0:
            raise ValueError(
                f"output_dim {output_dim} must be a multiple of input_dim {input_dim}"
            )
        self.c_factor = output_dim // input_dim

    @property
    def compression_factor(self: TemporalLatentCompressor) -> int:
        return self.c_factor

    def get_mask(self: TemporalLatentCompressor, x: torch.Tensor) -> torch.Tensor:
        """``(B, C, T)`` → ``(B, 1, T)`` boolean mask: 1 where any channel is non-zero."""
        return (x != 0).any(dim=1, keepdim=True).float()

    def forward(
        self: TemporalLatentCompressor,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.compress(x)

    def compress(
        self: TemporalLatentCompressor,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact inverse of the decoder's codebook interleaving.

        ``(B, input_dim, T)`` → ``(B, output_dim, T // c_factor)``

        Groups ``c_factor`` consecutive time steps into one compressed token.
        If ``T`` is not divisible by ``c_factor``, the time axis is
        zero-padded on the right before grouping.
        """
        if self.c_factor == 1:
            return x, self.get_mask(x)

        B, C, T = x.shape
        if T % self.c_factor != 0:
            pad = self.c_factor - (T % self.c_factor)
            x = nn.functional.pad(x, (0, pad))

        T_out = x.shape[-1] // self.c_factor
        x = x.reshape(B, C, T_out, self.c_factor)   # (B, C, T_out, K)
        x = x.permute(0, 1, 3, 2)                   # (B, C, K, T_out)
        x = x.reshape(B, C * self.c_factor, T_out)  # (B, C×K, T_out)
        return x, self.get_mask(x)

    def decompress(
        self: TemporalLatentCompressor,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exactly the decoder's codebook interleaving.

        ``(B, output_dim, T_lat)`` → ``(B, input_dim, T_lat × c_factor)``
        """
        if self.c_factor == 1:
            return x, self.get_mask(x)

        B, _, T_lat = x.shape
        C = self.input_dim
        x = x.reshape(B, C, self.c_factor, T_lat)   # (B, C, K, T_lat)
        x = x.permute(0, 1, 3, 2)                   # (B, C, T_lat, K)
        x = x.reshape(B, C, T_lat * self.c_factor)  # (B, C, T_lat×K)
        return x, self.get_mask(x)
