from __future__ import annotations
from typing import Any
import math

import torch
from torch import nn
from torch.nn.utils import remove_weight_norm, weight_norm
from einops import rearrange
from supertonic_tts.models.modules.helpers import fused_add_tanh_sigmoid_multiply


class LayerNorm(nn.Module):
    def __init__(self: LayerNorm, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.channels = channels
        self.eps = eps

        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self: LayerNorm, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, -1)
        x = nn.functional.layer_norm(
            x, (self.channels,), self.weight, self.bias, self.eps
        )
        return x.transpose(1, -1)


class LayerNormWrapper(nn.Module):
    def __init__(self: LayerNormWrapper, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.Module()
        self.norm.norm = nn.LayerNorm(dim, eps=eps)

    def forward(self: LayerNormWrapper, x: torch.Tensor) -> torch.Tensor:
        return self.norm.norm(x)  # type: ignore


class LinearLayerWrapper(nn.Module):
    def __init__(self: LinearLayerWrapper, in_dim: int, out_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(self: LinearLayerWrapper, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class NetLayerWrapper(nn.Module):
    def __init__(self: NetLayerWrapper, in_dim: int, out_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.net = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(self: NetLayerWrapper, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvNextLayerList(nn.Module):
    def __init__(self: ConvNextLayerList, layers: list[nn.Module]) -> None:
        super().__init__()
        self.convnext = nn.ModuleList(layers)

    def __getitem__(self: ConvNextLayerList, idx: int) -> nn.Module:
        return self.convnext[idx]

    def __len__(self: ConvNextLayerList) -> int:
        return len(self.convnext)

    def forward(self: ConvNextLayerList, x: torch.Tensor) -> torch.Tensor:
        for layer in self.convnext:
            x = layer(x)
        return x


class CausalConv1d(nn.Module):
    def __init__(
        self: CausalConv1d,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        **kwargs: Any,
    ) -> None:
        super(CausalConv1d, self).__init__()
        self.causal_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            **kwargs,
        )

    def forward(self: CausalConv1d, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, C, L)
        # Pad the left side: (padding_left, padding_right)
        x = nn.functional.pad(x, (self.causal_padding, 0))
        return self.conv(x)


class ConvReluNorm(nn.Module):
    def __init__(
        self: ConvReluNorm,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        kernel_size: int,
        n_layers: int,
        p_dropout: float,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.n_layers = n_layers
        self.p_dropout = p_dropout
        assert n_layers > 1, "Number of layers should be larger than 0."

        self.conv_layers = nn.ModuleList()
        self.norm_layers = nn.ModuleList()
        self.conv_layers.append(
            nn.Conv1d(
                in_channels, hidden_channels, kernel_size, padding=kernel_size // 2
            )
        )
        self.norm_layers.append(LayerNorm(hidden_channels))
        self.relu_drop = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(p_dropout if self.training else 0.0),
        )
        for _ in range(n_layers - 1):
            self.conv_layers.append(
                nn.Conv1d(
                    hidden_channels,
                    hidden_channels,
                    kernel_size,
                    padding=kernel_size // 2,
                )
            )
            self.norm_layers.append(LayerNorm(hidden_channels))
        self.proj = nn.Conv1d(hidden_channels, out_channels, 1)
        self.proj.weight.data.zero_()
        if self.proj.bias is not None:
            self.proj.bias.data.zero_()

    def forward(
        self: ConvReluNorm, x: torch.Tensor, x_mask: torch.Tensor
    ) -> torch.Tensor:
        x_org = x
        for i in range(self.n_layers):
            x = self.conv_layers[i](x * x_mask)
            x = self.norm_layers[i](x)
            x = self.relu_drop(x)
        x = x_org + self.proj(x)
        return x * x_mask


class DDSConv(nn.Module):
    """
    Dilated and Depth-Separable Convolution
    """

    def __init__(
        self: DDSConv,
        channels: int,
        kernel_size: int,
        n_layers: int,
        p_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.n_layers = n_layers
        self.p_dropout = p_dropout

        self.drop = nn.Dropout(p_dropout if self.training else 0.0)
        self.convs_sep = nn.ModuleList()
        self.convs_1x1 = nn.ModuleList()
        self.norms_1 = nn.ModuleList()
        self.norms_2 = nn.ModuleList()
        for i in range(n_layers):
            dilation = kernel_size**i
            padding = (kernel_size * dilation - dilation) // 2
            self.convs_sep.append(
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    groups=channels,
                    dilation=dilation,
                    padding=padding,
                )
            )
            self.convs_1x1.append(nn.Conv1d(channels, channels, 1))
            self.norms_1.append(LayerNorm(channels))
            self.norms_2.append(LayerNorm(channels))

    def forward(
        self: DDSConv,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        g: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if g is not None:
            x = x + g
        for i in range(self.n_layers):
            y = self.convs_sep[i](x * x_mask)
            y = self.norms_1[i](y)
            y = nn.functional.gelu(y)
            y = self.convs_1x1[i](y)
            y = self.norms_2[i](y)
            y = nn.functional.gelu(y)
            y = self.drop(y)
            x = x + y
        return x * x_mask


class WN(nn.Module):
    def __init__(
        self: WN,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        gin_channels: int = 0,
        p_dropout: float = 0,
    ) -> None:
        super().__init__()
        assert kernel_size % 2 == 1
        self.hidden_channels = hidden_channels
        self.kernel_size = (kernel_size,)
        self.dilation_rate = dilation_rate
        self.n_layers = n_layers
        self.gin_channels = gin_channels
        self.p_dropout = p_dropout

        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()
        self.drop = nn.Dropout(p_dropout if self.training else 0.0)

        if gin_channels != 0:
            cond_layer = torch.nn.Conv1d(
                gin_channels, 2 * hidden_channels * n_layers, 1
            )
            self.cond_layer = weight_norm(cond_layer, name="weight")

        for i in range(n_layers):
            dilation = dilation_rate**i
            padding = int((kernel_size * dilation - dilation) / 2)
            in_layer = torch.nn.Conv1d(
                hidden_channels,
                2 * hidden_channels,
                kernel_size,
                dilation=dilation,
                padding=padding,
            )
            in_layer = weight_norm(in_layer, name="weight")
            self.in_layers.append(in_layer)

            # last one is not necessary
            if i < n_layers - 1:
                res_skip_channels = 2 * hidden_channels
            else:
                res_skip_channels = hidden_channels

            res_skip_layer = nn.Conv1d(hidden_channels, res_skip_channels, 1)
            res_skip_layer = weight_norm(res_skip_layer, name="weight")
            self.res_skip_layers.append(res_skip_layer)

    def forward(
        self: WN,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        g: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        output = torch.zeros_like(x)
        n_channels_tensor = torch.IntTensor([self.hidden_channels])

        if g is not None:
            g = self.cond_layer(g)

        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            if g is not None:
                cond_offset = i * 2 * self.hidden_channels
                g_l = g[:, cond_offset : cond_offset + 2 * self.hidden_channels, :]
            else:
                g_l = torch.zeros_like(x_in)

            acts = fused_add_tanh_sigmoid_multiply(x_in, g_l, n_channels_tensor)
            acts = self.drop(acts)

            res_skip_acts = self.res_skip_layers[i](acts)
            if i < self.n_layers - 1:
                res_acts = res_skip_acts[:, : self.hidden_channels, :]
                x = (x + res_acts) * x_mask
                output = output + res_skip_acts[:, self.hidden_channels :, :]
            else:
                output = output + res_skip_acts
        return output * x_mask

    def remove_weight_norm(self: WN) -> None:
        if self.gin_channels != 0:
            remove_weight_norm(self.cond_layer)
        for layer in self.in_layers:
            remove_weight_norm(layer)
        for layer in self.res_skip_layers:
            remove_weight_norm(layer)


class ConvNeXtBlock(nn.Module):
    """ConvNeXt Block adapted from https://github.com/facebookresearch/ConvNeXt
    to 1D audio signal.

    Args:
        dim (int): Number of input channels.
        intermediate_dim (int): Dimensionality of the intermediate layer.
        scale_init_value (float, optional): Initial value for the layer
            scale. None means no scaling. Defaults to None.
    """

    def __init__(
        self: ConvNeXtBlock,
        dim: int,
        intermediate_dim: int,
        kernel_size: int = 5,
        dilation: int = 1,
        scale_init_value: float = 1e-6,
    ) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) * dilation // 2,
            dilation=dilation,
            groups=dim,
            padding_mode="replicate",
        )  # depthwise conv
        self.norm = LayerNormWrapper(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(
            dim, intermediate_dim
        )  # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(
            scale_init_value * torch.ones(dim), requires_grad=True
        )

    def forward(
        self: ConvNeXtBlock,
        x: torch.Tensor,
    ) -> torch.Tensor:
        residual = x  # (B, T, C)
        x = x.transpose(1, 2)  # (B, T, C) -> (B, C, T)
        x = self.dwconv(x)
        x = x.transpose(1, 2)  # (B, C, T) -> (B, T, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = self.gamma.view(1, 1, -1) * x
        x = residual + x  # (B, T, C)
        return x


class DilatedConvNeXtBlock(nn.Module):
    """DilatedConvNeXt Block.

    Args:
        dim (int): Number of input channels.
        intermediate_dim (int): Dimensionality of the intermediate layer.
        dilation (int): Dilation rate for the depthwise convolution.
        scale_init_value (float, optional): Initial value for the layer scale.
            None means no scaling. Defaults to None.
    """

    def __init__(
        self: DilatedConvNeXtBlock,
        dim: int,
        intermediate_dim: int,
        kernel_size: int = 7,
        dilation: int = 1,
        scale_init_value: float = 1e-6,
        causal: bool = False,
    ) -> None:
        super().__init__()
        if causal:
            conv = CausalConv1d(
                dim,
                dim,
                kernel_size=kernel_size,
                padding=(kernel_size - 1) * dilation // 2,
                dilation=dilation,
                groups=dim,
                padding_mode="replicate",
            )
        else:
            conv = nn.Conv1d(
                dim,
                dim,
                kernel_size=kernel_size,
                padding=(kernel_size - 1) * dilation // 2,
                dilation=dilation,
                groups=dim,
                padding_mode="replicate",
            )

        # Match ONNX nesting: dwconv.net.weight
        self.dwconv = nn.Module()
        self.dwconv.net = conv

        self.norm = LayerNormWrapper(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(
            dim, intermediate_dim
        )  # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(
            scale_init_value * torch.ones(dim), requires_grad=True
        )

    def forward(
        self: DilatedConvNeXtBlock,
        x: torch.Tensor,
    ) -> torch.Tensor:
        residual = x  # (B, T, C)
        x = x.transpose(1, 2)  # (B, T, C) -> (B, C, T)
        x = self.dwconv.net(x)  # type: ignore
        x = x.transpose(1, 2)  # (B, C, T) -> (B, T, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = self.gamma.view(1, 1, -1) * x
        x = residual + x  # (B, T, C)
        return x


class RelativeMultiHeadAttention(nn.Module):
    def __init__(
        self: RelativeMultiHeadAttention,
        dim: int,
        out_dim: int | None = None,
        n_heads: int = 2,
        dropout_p: float = 0.0,
        window_size: int = 4,
        rel_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = n_heads
        self.internal_dim = out_dim or dim
        self.head_dim = self.internal_dim // n_heads
        self.window_size = window_size
        rel_dim = rel_dim or self.head_dim

        self.conv_q = nn.Conv1d(dim, self.internal_dim, 1)
        self.conv_k = nn.Conv1d(dim, self.internal_dim, 1)
        self.conv_v = nn.Conv1d(dim, self.internal_dim, 1)
        self.conv_o = nn.Conv1d(self.internal_dim, dim, 1)

        self.emb_rel_k = nn.Parameter(torch.randn(1, 2 * window_size + 1, rel_dim))
        self.emb_rel_v = nn.Parameter(torch.randn(1, 2 * window_size + 1, rel_dim))

        self.dropout = nn.Dropout(dropout_p if self.training else 0.0)

    def forward(
        self: RelativeMultiHeadAttention,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (B, T, C)
        B, T, C = x.shape
        x_conv = x.transpose(1, 2)  # (B, C, T)

        q = self.conv_q(x_conv).view(B, self.num_heads, self.head_dim, T).transpose(2, 3)
        k = self.conv_k(x_conv).view(B, self.num_heads, self.head_dim, T).transpose(2, 3)
        v = self.conv_v(x_conv).view(B, self.num_heads, self.head_dim, T).transpose(2, 3)

        # q, k, v: (B, num_heads, T, head_dim)

        # Calculate relative position indices clipped to window_size
        range_vec = torch.arange(T, device=x.device)
        rel_indices = range_vec[None, :] - range_vec[:, None]
        rel_indices = torch.clamp(rel_indices, -self.window_size, self.window_size)
        rel_indices = rel_indices + self.window_size  # map to [0, 2*window_size]

        # Relative key bias
        rel_k = self.emb_rel_k[:, rel_indices]  # (1, T, T, rel_dim)
        attn_rel = torch.einsum("bnth,tkh->bntk", q, rel_k.squeeze(0))
        attn_bias = attn_rel / math.sqrt(self.head_dim)

        if key_padding_mask is not None:
            # key_padding_mask: (B, T) float mask, 1.0 is valid, 0.0 is padding.
            # Convert to additive bias for SDPA (0.0 for valid, -inf for padding).
            padding_bias = torch.zeros_like(key_padding_mask[:, None, None, :]).masked_fill(
                key_padding_mask[:, None, None, :] == 0, float("-inf")
            )
            attn_bias = attn_bias + padding_bias

        # 1. Main attention using SDPA
        out = nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=False,
        )

        # 2. Add relative positional encoding for values
        # Compute weights manually for rel_v part. Redundant but necessary for SDPA interface.
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = torch.softmax(attn_scores + attn_bias, dim=-1)
        attn_weights = self.dropout(attn_weights)

        rel_v = self.emb_rel_v[:, rel_indices]
        out_rel = torch.einsum("bntt,tth->bnth", attn_weights, rel_v.squeeze(0))
        out = out + out_rel

        out = out.transpose(2, 3).contiguous().view(B, self.internal_dim, T)
        out = self.conv_o(out)
        out = out.transpose(1, 2)  # (B, T, C)
        if key_padding_mask is not None:
            out = out * key_padding_mask.unsqueeze(2)  # (B, T, C)

        return out


class SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self: SinusoidalPositionalEmbedding, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(
        self: SinusoidalPositionalEmbedding, x: torch.Tensor
    ) -> torch.Tensor:
        # x is (B, T, 1) or (B, 1, 1)
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x * emb[None, None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class TimeEncoder(nn.Module):
    def __init__(self: TimeEncoder, embed_dim: int = 64, hidden_dim: int = 256) -> None:
        super().__init__()
        # In VectorFieldEstimator, ONNX shows mlp.2.linear.weight as (64, 256)
        # regardless of the hidden_dim (512) used elsewhere.
        self.sinusoidal = SinusoidalPositionalEmbedding(embed_dim)
        self.mlp = nn.Sequential(
            LinearLayerWrapper(embed_dim, hidden_dim),
            nn.Mish(),
            LinearLayerWrapper(hidden_dim, embed_dim),
        )

    def forward(self: TimeEncoder, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.sinusoidal(t))


class CrossAttentionBlock(nn.Module):
    def __init__(
        self: CrossAttentionBlock,
        dim: int,
        output_dim: int | None = None,
        k_dim: int | None = None,
        v_dim: int | None = None,
        q_dim: int | None = None,
        dropout_p: float = 0.0,
        layer_norm: bool = False,
        n_heads: int = 1,
        use_residual: bool = True,
        use_pos_embed: bool = False,
        rotary_base: int = 10000,
        rotary_scale: float = 1.0,  # Usually a float for scaling
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.use_residual = use_residual
        self.use_pos_embed = use_pos_embed
        self.head_dim = dim // n_heads

        # Projections
        self.W_query = LinearLayerWrapper(q_dim or dim, dim, bias=True)
        self.W_key = LinearLayerWrapper(k_dim or dim, dim, bias=True)
        self.W_value = LinearLayerWrapper(v_dim or dim, dim, bias=True)
        self.out_fc = LinearLayerWrapper(dim, output_dim or dim, bias=True)

        # RoPE parameters
        self.rotary_base = rotary_base
        self.rotary_scale = rotary_scale
        # Precompute inverse frequencies or register theta/increments
        if self.use_pos_embed:
            self.theta = nn.Parameter(torch.randn(1, 1, self.head_dim // 2))
            self.increments = nn.Parameter(torch.randn(1, 1000, 1))
            inv_freq = 1.0 / (
                rotary_base
                ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim)
            )
            self.register_buffer("inv_freq", inv_freq)
        else:
            self.inv_freq = torch.empty(0)

        self.dropout_p = dropout_p
        self.norm = nn.LayerNorm(output_dim or dim) if layer_norm else None

    def _apply_rope(
        self: CrossAttentionBlock,
        x: torch.Tensor,
        seq_len: int,
        attn_mask: torch.Tensor | None = None,
    ):
        # x shape: (batch, n_heads, seq_len, head_dim)
        if hasattr(self, "theta") and hasattr(self, "increments"):
            t = self.increments[:, :seq_len, :].clone()  # (1, seq_len, 1)

            if attn_mask is not None:
                # attn_mask shape: (batch, seq_len) or (batch, 1, 1, seq_len)
                # We need to calculate the sequence length for each item in the batch.
                # If attn_mask is boolean (True for padding/mask), sum(~mask)
                # If attn_mask is float (0 for padding, 1 for valid), sum(mask)

                # Handling standard attention masks (B, T) or (B, 1, 1, T)
                if attn_mask.dtype == torch.bool:
                    # In PyTorch SDPA, True usually means mask out. We want valid length.
                    lengths = (~attn_mask).float().sum(dim=-1).view(-1, 1, 1)
                else:
                    # Assuming float mask where 1 is valid, 0 is masked
                    lengths = attn_mask.float().sum(dim=-1).view(-1, 1, 1)

                # Avoid division by zero
                lengths = torch.clamp(lengths, min=1.0)
                t = t / lengths  # (B, seq_len, 1)

            freqs = torch.matmul(t, self.theta)  # (B, seq_len, head_dim / 2)
        else:
            t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
            t = t * self.rotary_scale
            freqs = torch.einsum("i,j->ij", t, self.inv_freq)  # (seq_len, head_dim / 2)
            freqs = freqs[None, :, :]  # (1, seq_len, head_dim / 2)

        emb = torch.cat((freqs, freqs), dim=-1)  # (B, seq_len, head_dim)

        # Broadcast to (B, 1, seq_len, head_dim)
        cos = emb.cos()[:, None, :, :]
        sin = emb.sin()[:, None, :, :]

        # Standard RoPE rotation: x * cos + rotate_half(x) * sin
        x1 = x[..., : self.head_dim // 2]
        x2 = x[..., self.head_dim // 2 :]
        x_half = torch.cat((-x2, x1), dim=-1)

        return (x * cos) + (x_half * sin)

    def forward(
        self: CrossAttentionBlock,
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        B, T_q, _ = q.shape
        T_kv = k.shape[1]
        residual = q

        # 1. Projections & Multi-head split
        # Reshape to (B, n_heads, T, head_dim)
        q_proj = rearrange(self.W_query(q), "B T (H C) -> B H T C", H=self.n_heads)
        k_proj = rearrange(self.W_key(k), "B T (H C) -> B H T C", H=self.n_heads)
        v_proj = rearrange(self.W_value(v), "B T (H C) -> B H T C", H=self.n_heads)

        # 2. Apply RoPE
        if self.use_pos_embed:
            q_proj = self._apply_rope(q_proj, T_q, attn_mask=attn_mask)
            k_proj = self._apply_rope(k_proj, T_kv, attn_mask=attn_mask)

        # Reshape mask
        attn_mask_bool: torch.Tensor | None = None
        if attn_mask is not None:
            attn_mask_bool = attn_mask[:, None, :, None] != 0  # (B, 1, T_q, 1)

        # 3. Scaled Dot Product Attention
        # Note: SDPA expects (B, H, T, C)
        attn_out = nn.functional.scaled_dot_product_attention(
            q_proj,
            k_proj,
            v_proj,
            attn_mask=attn_mask_bool,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
            **kwargs,
        )

        # 4. Recombine heads and output
        attn_out = rearrange(attn_out, "B H T C -> B T (H C)")
        attn_out = self.out_fc(attn_out)

        if attn_mask is not None:
            # Mask the output if needed
            attn_out *= attn_mask.unsqueeze(2)  # (B, T, C)

        # 5. Residual and Norm
        if self.use_residual:
            attn_out = attn_out + residual

        if self.norm is not None:
            attn_out = self.norm(attn_out)

        return attn_out


class FFNBlock(nn.Module):
    def __init__(self: FFNBlock, dim: int, intermediate_dim: int) -> None:
        super().__init__()
        self.conv_1 = nn.Conv1d(dim, intermediate_dim, 1)
        self.conv_2 = nn.Conv1d(intermediate_dim, dim, 1)

    def forward(self: FFNBlock, x: torch.Tensor) -> torch.Tensor:
        # x is (B, C, T)
        x = self.conv_1(x)
        x = torch.nn.functional.gelu(x)
        x = self.conv_2(x)
        return x


class TransformerAttnEncoder(nn.Module):
    def __init__(
        self: TransformerAttnEncoder,
        dim: int,
        intermediate_dim: int,
        n_layers: int,
        n_heads: int,
        rel_dim: int | None = None,
        internal_dim: int | None = None,
        p_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.attn_layers = nn.ModuleList(
            [
                RelativeMultiHeadAttention(
                    dim,
                    out_dim=internal_dim,
                    n_heads=n_heads,
                    dropout_p=p_dropout if self.training else 0.0,
                    rel_dim=rel_dim,
                )
                # nn.TransformerEncoderLayer(
                #     d_model=dim,
                #     nhead=2,
                #     dim_feedforward=intermediate_dim,
                #     batch_first=True,
                #     dropout=p_dropout if self.training else 0.0,
                # )
                for _ in range(n_layers)
            ]
        )

        self.norm_layers_1 = nn.ModuleList(
            [LayerNormWrapper(dim) for _ in range(n_layers)]
        )
        self.ffn_layers = nn.ModuleList(
            [FFNBlock(dim, intermediate_dim) for _ in range(n_layers)]
        )
        self.norm_layers_2 = nn.ModuleList(
            [LayerNormWrapper(dim) for _ in range(n_layers)]
        )

    def forward(
        self: TransformerAttnEncoder,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for i in range(len(self.attn_layers)):
            res = x
            x = self.attn_layers[i](x, key_padding_mask=key_padding_mask)
            x = self.norm_layers_1[i](x + res)

            res = x
            x = x.transpose(1, 2)  # (B, T, C) -> (B, C, T)
            x = self.ffn_layers[i](x)
            x = x.transpose(1, 2)  # (B, C, T) -> (B, T, C)
            x = self.norm_layers_2[i](x + res)
        return x
