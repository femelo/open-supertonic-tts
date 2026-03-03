import torch
from typing import Optional


@torch.jit.script
def fused_add_tanh_sigmoid_multiply(
    a: torch.Tensor, b: torch.Tensor, n_channels: torch.Tensor
) -> torch.Tensor:
    n_channels_int = n_channels[0]
    in_act = a + b
    t_act = torch.tanh(in_act[:, :n_channels_int, :])
    s_act = torch.sigmoid(in_act[:, n_channels_int:, :])
    acts = t_act * s_act
    return acts


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


def length_to_mask(length: torch.Tensor, max_len: Optional[int] = None) -> torch.Tensor:
    """
    Convert length to binary mask.

    Args:
        length: (B,)
        max_len: int

    Returns:
        mask: (B, max_len, 1)
    """
    max_len = max_len or int(length.max().int().item())
    ids = torch.arange(0, max_len, device=length.device).unsqueeze(0)  # (1, max_len)
    mask = (ids < length.unsqueeze(1)).float()
    return mask.reshape(-1, max_len, 1)


def mag_stft(
    x: torch.Tensor,
    fft_size: int,
    hop_size: int,
    win_length: int,
    window: torch.Tensor | None,
) -> torch.Tensor:
    """Perform STFT and convert to magnitude spectrogram.
    Args:
        x (Tensor): Input signal tensor (B, T).
        fft_size (int): FFT size.
        hop_size (int): Hop size.
        win_length (int): Window length.
        window (tensor): Window.
    Returns:
        Tensor: Magnitude spectrogram (B, #frames, fft_size // 2 + 1).
    """
    x_stft = torch.stft(
        x, fft_size, hop_size, win_length, window, return_complex=True
    )
    # real = x_stft[..., 0]
    # imag = x_stft[..., 1]
    return torch.abs(x_stft).transpose(2, 1)
