from __future__ import annotations
from typing import Optional
from supertonic_tts.models.modules.components import (
    CausalConv1d,
    ConvNeXtBlock,
    DilatedConvNeXtBlock,
)

import torch
from torch import nn

from pathlib import Path


class SpeechEncoder(nn.Module):
    """
    SpeechEncoder encodes speech features using stacked ConvNeXt blocks.

    Args:
        input_channels (int): Input channels for initial conv layer. Default 228.
        hidden_dim (int): Hidden units in intermediate layers. Default 512.
        output_dim (int): Output channels/features. Default 24.
        interm_dim (int): Intermediate dim in ConvNeXt blocks. Default 2048.
        cn_n_layers (int): Number of ConvNeXt blocks. Default 10.
        scale_init_value (Optional[float]): Initial value for layer scaling.

    Attributes:
        input_channels (int): Number of input channels.
        embed (nn.Conv1d): Initial conv embedding layer.
        ada_norm (bool): Whether adaptive normalization is used.
        norm (nn.Module): Normalization layer.
        cn_layers (nn.ModuleList): List of ConvNeXt blocks.
        linear_layer (nn.Linear): Projects hidden features to output dim.
        final_layer_norm (nn.LayerNorm): Final layer normalization.

    Methods:
        forward(x, **kwargs): Forward pass. Expects input tensor `x` and
            optional `bandwidth_id` for conditional normalization.
        _init_weights(m): Initializes Conv1d and Linear weights.
    """

    def __init__(
        self: SpeechEncoder,
        input_channels: int = 228,
        hidden_dim: int = 512,
        output_dim: int = 24,
        interm_dim: int = 2048,
        cn_n_layers: int = 10,
        scale_init_value: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.conv = nn.Conv1d(input_channels, hidden_dim, kernel_size=7, padding=3)
        self.norm = nn.BatchNorm1d(hidden_dim, eps=1e-6)
        scale_init_value = scale_init_value or 1 / cn_n_layers
        self.cn_layers = nn.ModuleList(
            [
                ConvNeXtBlock(
                    dim=hidden_dim,
                    intermediate_dim=interm_dim,
                    scale_init_value=scale_init_value,
                )
                for _ in range(cn_n_layers)
            ]
        )
        self.linear_layer = nn.Linear(hidden_dim, output_dim)
        self.final_layer_norm = nn.LayerNorm(output_dim, eps=1e-6)
        self.apply(self._init_weights)

    def _init_weights(self: SpeechEncoder, m: nn.Module) -> None:
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self: SpeechEncoder, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.norm(x)
        for conv_block in self.cn_layers:
            x = conv_block(x)
        x = self.linear_layer(x)
        x = self.final_layer_norm(x)
        return x

    def encode(self: SpeechEncoder, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self(x)

    def save(self: SpeechEncoder, path: Path | str) -> None:
        torch.save(self, path)

    @staticmethod
    def load(path: Path | str) -> SpeechEncoder:
        return torch.load(path)


class SpeechDecoder(nn.Module):
    """
    SpeechDecoder decodes speech representations using causal and dilated
    convolutions, normalization, and optional adaptive normalization.

    Args:
        input_channels (int, optional): Input channels. Default 24.
        hidden_dim (int, optional): Hidden units in conv layers. Default 512.
        output_dim (int, optional): Output feature dim. Default 512.
        interm_dim (int, optional): Intermediate feature dim. Default 2048.
        cn_dilations (tuple[int, ...], optional): Dilations for
            DilatedConvNeXtBlock layers. Default (1, 2, 4, 1, 2, 4, 1, 1, 1, 1).
        scale_init_value (Optional[float], optional): Initial value for
            layer scale. If None, set to 1/cn_n_layers.

    Attributes:
        input_channels (int): Number of input channels.
        conv1 (CausalConv1d): Initial causal conv layer.
        ada_norm (bool): If adaptive normalization is used.
        norm1 (nn.Module): First normalization layer.
        cn_layers (nn.ModuleList): DilatedConvNeXtBlock layers.
        norm2 (nn.BatchNorm1d): Second normalization layer.
        conv2 (CausalConv1d): Second causal conv layer.
        prelu (nn.PReLU): PReLU activation.
        linear_layer (nn.Linear): Final linear layer.

    Methods:
        forward(x: torch.Tensor, **kwargs) -> torch.Tensor:
            Forward pass. If adaptive normalization is enabled, expects
            `bandwidth_id` in kwargs. Returns decoded tensor.
    """

    def __init__(
        self: SpeechDecoder,
        input_channels: int = 24,
        hidden_dim: int = 512,
        output_dim: int = 512,
        interm_dim: int = 2048,
        cn_dilations: tuple[int, ...] = (1, 2, 4, 1, 2, 4, 1, 1, 1, 1),
        scale_init_value: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.conv1 = CausalConv1d(input_channels, hidden_dim, kernel_size=7)
        self.norm1 = nn.BatchNorm1d(hidden_dim, eps=1e-6)
        cn_n_layers = len(cn_dilations)
        scale_init_value = scale_init_value or 1 / cn_n_layers
        self.dl_cn_layers = nn.ModuleList(
            [
                DilatedConvNeXtBlock(
                    dim=hidden_dim,
                    intermediate_dim=interm_dim,
                    dilation=dilation,
                    scale_init_value=scale_init_value,
                    causal=True,
                )
                for dilation in cn_dilations
            ]
        )
        self.norm2 = nn.BatchNorm1d(hidden_dim, eps=1e-6)
        self.conv2 = CausalConv1d(hidden_dim, interm_dim, kernel_size=3)
        self.prelu = nn.PReLU()
        self.linear_layer = nn.Linear(interm_dim, output_dim)
        self.apply(self._init_weights)

    def _init_weights(self: SpeechDecoder, m: nn.Module) -> None:
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self: SpeechDecoder, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.norm1(x)
        for conv_block in self.dl_cn_layers:
            x = conv_block(x)
        x = self.norm2(x)
        x = self.conv2(x)
        x = self.prelu(x)
        x = self.linear_layer(x)
        batch_size = x.shape[0]
        x = x.transpose(1, 2)
        waveform = x.reshape(batch_size, 1, -1)
        return waveform

    def decode(self: SpeechDecoder, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self(x)

    def save(self: SpeechDecoder, path: Path | str) -> None:
        torch.save(self, path)

    @staticmethod
    def load(path: Path | str) -> SpeechDecoder:
        return torch.load(path)
