from __future__ import annotations
import torch
import torch.nn as nn


class TemporalLatentCompressor(nn.Module):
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
                f"output_dim {output_dim} must be multiple of input_dim {input_dim}"
            )
        self.c_factor = output_dim // input_dim  # K_c

    @property
    def compression_factor(self: TemporalLatentCompressor) -> int:
        return self.c_factor

    def forward(
        self: TemporalLatentCompressor,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.compress(x)

    def get_mask(self: TemporalLatentCompressor, x: torch.Tensor) -> torch.Tensor:
        return (x != 0).any(dim=-1).float().to(x.device)  # (B, T)

    def compress(
        self: TemporalLatentCompressor,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.c_factor == 1:
            return x, self.get_mask(x)
        _B, T, C = x.size()
        device = x.device
        x = x.flatten(1, 2)  # B, T * C
        if T % self.c_factor != 0:  # pad for exact reshaping
            pad_size = self.c_factor - (T % self.c_factor)
            x = nn.functional.pad(x, (0, pad_size), mode="constant", value=0)
        x = torch.cat(x[:, None, :].split(C * self.c_factor, dim=2), dim=1).to(device)
        return x, self.get_mask(x)

    def decompress(
        self: TemporalLatentCompressor, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.c_factor == 1:
            return x, self.get_mask(x)
        C = x.size(2)
        device = x.device
        x = x.flatten(1, 2)  # B, T * C
        x = torch.cat(x[:, None, :].split(C // self.c_factor, dim=2), dim=1).to(device)
        return x, self.get_mask(x)
