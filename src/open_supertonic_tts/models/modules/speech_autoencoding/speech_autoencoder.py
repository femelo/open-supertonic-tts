from __future__ import annotations

from typing import Any

import onnx
import torch
import torch.utils.checkpoint
from torch import nn
import numpy as np
from onnx import numpy_helper
from librosa.filters import mel as librosa_mel_fn

from open_supertonic_tts.models.modules.components import (
    ConvNextBlock,
)


class SpeechPreprocessor(nn.Module):
    """
    Computes log-mel spectrograms from raw waveforms.

    Input:  (B, T) waveform, values in [-1, 1]
    Output: (B, n_mels, T') normalized log-mel spectrogram
    """

    def __init__(
        self: SpeechPreprocessor,
        n_fft: int = 2048,
        win_length: int = 2048,
        hop_length: int = 512,
        n_mels: int = 228,
        sample_rate: int = 44100,
        eps: float = 1e-5,
        norm_mean: float = 0.0,
        norm_std: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.eps = eps
        self.norm_mean = norm_mean
        self.norm_std = norm_std

        mel = librosa_mel_fn(
            sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=0.0, fmax=None
        )
        self.register_buffer("mel_basis", torch.from_numpy(mel).float())
        self.register_buffer("window", torch.hann_window(win_length))

    def forward(self: SpeechPreprocessor, waveform: torch.Tensor) -> torch.Tensor:
        """(B, T) → (B, n_mels, T')"""
        # STFT expects (B, T); pad so the output length equals ceil(T / hop_length)
        pad = (self.n_fft - self.hop_length) // 2
        x = nn.functional.pad(waveform.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)

        stft = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,  # type: ignore[arg-type]
            center=False,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        magnitude = stft.abs()  # (B, n_fft/2+1, T')

        mel = torch.matmul(self.mel_basis, magnitude)  # type: ignore[arg-type]  # (B, n_mels, T')
        log_mel = torch.log(torch.clamp(mel, min=self.eps))

        if self.norm_std != 1.0 or self.norm_mean != 0.0:
            log_mel = (log_mel - self.norm_mean) / self.norm_std

        return log_mel


class SpeechEncoder(nn.Module):
    """
    SpeechEncoder encodes speech features using stacked ConvNext blocks.
    """

    def __init__(
        self: SpeechEncoder,
        input_channels: int = 228,
        hidden_dim: int = 512,
        output_dim: int = 24,
        interm_dim: int = 2048,
        cn_n_layers: int = 10,
        scale: float | None = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing
        self.input_channels = input_channels
        self.pad = ((7 - 1) * 1 // 2, (7 - 1) * 1 // 2)
        self.conv = nn.Conv1d(
            input_channels,
            hidden_dim,
            kernel_size=7,
            padding=0,
            dilation=1,
        )
        self.norm = nn.BatchNorm1d(hidden_dim, eps=1e-6)
        self.cn_layers = nn.ModuleList(
            [
                ConvNextBlock(
                    dim=hidden_dim,
                    interm_dim=interm_dim,
                    scale=scale or 1.0,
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
        """mel spectrogram: (B, 228, T) → latent: (B, output_dim, T)"""
        x = nn.functional.pad(x, self.pad, mode="replicate")
        x = self.conv(x)                  # (B, hidden_dim, T)
        x = self.norm(x)
        for conv_block in self.cn_layers:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(conv_block, x, use_reentrant=False)
            else:
                x = conv_block(x)         # (B, hidden_dim, T)
        x = x.transpose(1, 2)            # (B, T, hidden_dim)
        x = self.linear_layer(x)         # (B, T, output_dim)
        x = self.final_layer_norm(x)     # (B, T, output_dim)
        x = x.transpose(1, 2)            # (B, output_dim, T)
        return x

    def encode(self: SpeechEncoder, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self(x)

    def save(self: SpeechEncoder, path: str) -> None:
        torch.save(self, path)

    @staticmethod
    def load(path: str, map_location: str = "cpu") -> SpeechEncoder:
        return torch.load(path, weights_only=False, map_location=map_location)


class SpeechDecoder(nn.Module):
    """
    SpeechDecoder decodes speech representations using causal and dilated
    convolutions, normalization, and optional adaptive normalization.
    """

    def __init__(
        self: SpeechDecoder,
        lat_channels: int = 24,
        hidden_dim: int = 512,
        output_dim: int = 512,
        interm_dim: int = 2048,
        n_codebooks: int = 6,
        cn_dilations: tuple[int, ...] = (1, 2, 4, 1, 2, 4, 1, 1, 1, 1),
        scale: float | None = None,
    ) -> None:
        super().__init__()
        self.n_codebooks = n_codebooks
        self.lat_channels = lat_channels

        # Pre-scaling and denormalization buffers
        self.register_buffer("norm_scale", torch.tensor(0.25))
        self.register_buffer("lat_std", torch.ones(1, lat_channels, 1))
        self.register_buffer("lat_mean", torch.zeros(1, lat_channels, 1))

        # Embed: causal Conv1d(24 → 512, k=7)
        self.embd_pad = ((7 - 1) * 1, 0)
        self.embed = nn.Conv1d(
            lat_channels,
            hidden_dim,
            kernel_size=7,
            padding=0,
            dilation=1,
        )

        # ConvNeXt stack
        self.convnext = nn.ModuleList(
            [
                ConvNextBlock(
                    hidden_dim,
                    interm_dim,
                    kernel_size=7,
                    dilation=dilation,
                    scale=scale or 1.0,
                    causal=True,
                )
                for dilation in cn_dilations
            ]
        )

        # Final BatchNorm
        self.final_norm = nn.BatchNorm1d(hidden_dim, eps=1e-5, momentum=0.1)

        # Head
        self.head_pad = ((3 - 1) * 1, 0)
        self.head_layer1 = nn.Conv1d(  # causal convolution
            hidden_dim,
            interm_dim,
            kernel_size=3,
            padding=0,
            dilation=1,
        )
        self.head_prelu = nn.PReLU(num_parameters=1)
        self.head_layer2 = nn.Conv1d(interm_dim, output_dim, kernel_size=1, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self: SpeechDecoder, m: nn.Module) -> None:
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self: SpeechDecoder, latent: torch.Tensor) -> torch.Tensor:
        """latent: (B, 144, T) → wav: (B, T * 6 * 512)"""
        B, _, T = latent.shape
        n_ch = self.lat_channels
        n_cb = self.n_codebooks

        # Pre-scale
        x = latent / self.norm_scale  # (B, 144, T)  # type: ignore

        # Interleave codebooks into time: (B, 144, T) → (B, 24, T * 6)
        x = x.reshape(B, n_ch, n_cb, T)  # (B, 24, 6, T)
        x = x.permute(0, 1, 3, 2)  # (B, 24, T, 6)
        x = x.reshape(B, n_ch, T * n_cb)  # (B, 24, T * 6)

        # Denormalize
        x = x * self.lat_std + self.lat_mean  # type: ignore

        # Embed
        x = nn.functional.pad(x, self.embd_pad, mode="replicate")
        x = self.embed(x)  # (B, 512, T * 6)

        # ConvNext stack
        for block in self.convnext:
            x = block(x)

        # BatchNorm
        x = self.final_norm(x)

        # Head
        x = nn.functional.pad(x, self.head_pad, mode="replicate")
        x = self.head_layer1(x)
        x = self.head_prelu(x)
        x = self.head_layer2(x)  # (B, 512, T * 6)

        # Flatten to waveform
        x = x.transpose(1, 2)  # (B, T * 6, 512)
        x = x.reshape(B, -1)  # (B, T * 6 * 512)
        return x

    def decode(self: SpeechDecoder, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self(x)

    def save(self: SpeechDecoder, path: str) -> None:
        torch.save(self, path)

    @staticmethod
    def load(path: str, map_location: str = "cpu") -> SpeechDecoder:
        return torch.load(path, weights_only=False, map_location=map_location)

    @staticmethod
    def load_from_onnx(onnx_path: str, training: bool = False) -> SpeechDecoder:
        model_onnx = onnx.load(onnx_path)
        w = {
            init.name: torch.from_numpy(np.array(numpy_helper.to_array(init)))
            for init in model_onnx.graph.initializer
        }

        vocoder = SpeechDecoder()
        sd = vocoder.state_dict()

        def cp(onnx_key: str, pt_key: str, transform: Any = None) -> None:
            val = w[onnx_key]
            if transform is not None:
                val = transform(val)
            sd[pt_key] = val

        dec = "tts.ae.decoder."

        # Scalar buffers
        cp("tts.ttl.normalizer.scale", "norm_scale")
        cp("tts.ae.latent_std", "lat_std")
        cp("tts.ae.latent_mean", "lat_mean")

        # Embed (anonymous ONNX keys)
        cp("onnx::Conv_1440", "embed.weight")
        cp("onnx::Conv_1441", "embed.bias")

        # ConvNeXt blocks
        for i in range(10):
            b = f"convnext.{i}."
            ob = f"{dec}convnext.{i}."
            cp(ob + "dwconv.net.weight", b + "dwconv.weight")
            cp(ob + "dwconv.net.bias", b + "dwconv.bias")
            cp(ob + "norm.norm.weight", b + "norm.weight")
            cp(ob + "norm.norm.bias", b + "norm.bias")
            cp(ob + "pwconv1.weight", b + "pwconv1.weight")
            cp(ob + "pwconv1.bias", b + "pwconv1.bias")
            cp(ob + "pwconv2.weight", b + "pwconv2.weight")
            cp(ob + "pwconv2.bias", b + "pwconv2.bias")
            cp(ob + "gamma", b + "gamma")

        # Final BatchNorm
        fn = dec + "final_norm.norm."
        cp(fn + "weight", "final_norm.weight")
        cp(fn + "bias", "final_norm.bias")
        cp(fn + "running_mean", "final_norm.running_mean")
        cp(fn + "running_var", "final_norm.running_var")
        sd["final_norm.num_batches_tracked"] = torch.tensor(0)

        # Head
        cp(dec + "head.layer1.net.weight", "head_layer1.weight")
        cp(dec + "head.layer1.net.bias", "head_layer1.bias")
        cp(dec + "head.layer2.weight", "head_layer2.weight")
        cp(
            "onnx::PRelu_1505", "head_prelu.weight", lambda x: x.reshape(1)
        )  # ONNX stores (1,1), PReLU expects (1,)

        vocoder.load_state_dict(sd, strict=True)
        if not training:
            vocoder.eval()
        return vocoder
