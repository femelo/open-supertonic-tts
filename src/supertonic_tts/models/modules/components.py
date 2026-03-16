from __future__ import annotations
from typing import Any
import math

import torch
from torch import nn
from torch.nn.utils import remove_weight_norm, weight_norm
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


# ---------------------------------------------------------------------------
# ConvNext block
# ---------------------------------------------------------------------------


class ConvNextBlock(nn.Module):
    """ConvNeXt Block adapted from https://github.com/facebookresearch/ConvNeXt
    to 1D audio signal.

    Args:
        dim (int): Number of input channels.
        intermediate_dim (int): Dimensionality of the intermediate layer.
        scale_init_value (float, optional): Initial value for the layer
            scale. None means no scaling. Defaults to None.
    """

    def __init__(
        self: ConvNextBlock,
        dim: int,
        interm_dim: int,
        kernel_size: int = 5,
        padding: int = 0,
        dilation: int = 1,
        scale: float = 1.0,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=dim,
        )  # depthwise conv
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        # Pointwise/1x1 convs
        self.pwconv1 = nn.Conv1d(dim, interm_dim, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv1d(interm_dim, dim, kernel_size=1)
        self.gamma = nn.Parameter(scale * torch.ones(1, dim, 1))
        if causal:
            self.pad = (
                (kernel_size - 1) * dilation,
                0,
            )
        else:
            self.pad = (
                (kernel_size - 1) * dilation // 2,
                (kernel_size - 1) * dilation // 2,
            )

    def forward(
        self: ConvNextBlock,
        x: torch.Tensor,
        msk: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (B, C, T)
        if msk is not None:
            x = x * msk
        residual = x
        # Edge (replicate) padding before depthwise conv
        x = nn.functional.pad(
            x,
            self.pad,
            mode="replicate",
        )
        x = self.dwconv(x)
        if msk is not None:
            x = x * msk
        # LayerNorm on last dim (channel-last)
        x = x.transpose(1, 2)  # (B, T, C)
        x = self.norm(x)
        x = x.transpose(1, 2)  # (B, C, T)
        x = self.pwconv1(x)
        # GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
        x = self.act(x)
        x = self.pwconv2(x)
        x = self.gamma * x
        x = residual + x
        if msk is not None:
            x = x * msk
        return x


# ---------------------------------------------------------------------------
# Relative-position multi-head self-attention  (VITS-style)
# ---------------------------------------------------------------------------


class MultiHeadRelativeAttention(nn.Module):
    """
    Multi-head self-attention with relative position embeddings.
    window_size = 4 → 2 * window_size + 1 = 9 relative position buckets.
    """

    def __init__(
        self: MultiHeadRelativeAttention,
        channels: int = 64,
        n_heads: int = 2,
        window_size: int = 4,
    ) -> None:
        super().__init__()
        assert channels % n_heads == 0
        self.channels = channels
        self.n_heads = n_heads
        self.k_channels = channels // n_heads  # 32
        self.window_size = window_size

        n_buckets = 2 * window_size + 1  # 9
        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(channels, channels, 1)
        self.emb_rel_k = nn.Parameter(torch.randn(1, n_buckets, self.k_channels))
        self.emb_rel_v = nn.Parameter(torch.randn(1, n_buckets, self.k_channels))

    # -- helpers -------------------------------------------------------------

    def _get_relative_embeddings(
        self: MultiHeadRelativeAttention, emb: torch.Tensor, length: int
    ) -> torch.Tensor:
        """
        emb: (1, 2*W+1, D)
        returns: (1, 2*length-1, D)  -- slice / pad to match current length
        """
        ws = self.window_size
        pad_len = max(length - (ws + 1), 0)
        start_pos = max((ws + 1) - length, 0)
        end_pos = start_pos + 2 * length - 1
        if pad_len > 0:
            emb = nn.functional.pad(emb, [0, 0, pad_len, pad_len])
        return emb[:, start_pos:end_pos]

    @staticmethod
    def _rel_to_abs(x: torch.Tensor) -> torch.Tensor:
        """(B, H, T, 2T-1) → (B, H, T, T)"""
        B, H, T, _ = x.shape
        x = nn.functional.pad(x, [0, 1])
        x = x.reshape(B, H, -1)
        x = nn.functional.pad(x, [0, T - 1])
        x = x.reshape(B, H, T + 1, 2 * T - 1)
        return x[:, :, :T, T - 1 :]

    @staticmethod
    def _abs_to_rel(x: torch.Tensor) -> torch.Tensor:
        """(B, H, T, T) → (B, H, T, 2T-1)"""
        B, H, T, _ = x.shape
        x = nn.functional.pad(x, [0, T - 1])  # (B, H, T, 2T-1)
        x = x.reshape(B, H, T * (2 * T - 1))  # flatten last two dims
        x = nn.functional.pad(x, [T, 0])  # (B, H, T*(2T-1)+T)
        x = x.reshape(B, H, T, 2 * T)  # (B, H, T, 2T)
        return x[:, :, :, 1:]  # (B, H, T, 2T-1)

    def forward(
        self: MultiHeadRelativeAttention,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        x: (B, C, T)
        attn_mask: (B, 1, T, T) float, 0 for masked positions
        returns: (B, C, T)
        """
        B, C, T = x.shape
        H, D = self.n_heads, self.k_channels
        scale = math.sqrt(D)

        q = self.conv_q(x).reshape(B, H, D, T)  # (B, H, D, T)
        k = self.conv_k(x).reshape(B, H, D, T)
        v = self.conv_v(x).reshape(B, H, D, T)

        # Transpose to (B, H, T, D)
        q_t = q.transpose(2, 3) / scale  # scale before matmul
        v_t = v.transpose(2, 3)

        # Content scores: (B, H, T, T)
        scores = torch.matmul(q_t, k)  # (B, H, T, D) @ (B, H, D, T) → (B, H, T, T)

        # Relative-key scores
        rel_emb_k = self._get_relative_embeddings(self.emb_rel_k, T)  # (1, 2T-1, D)
        # q_t @ rel_emb_k.T → (B, H, T, 2T-1)
        rel_logits = torch.matmul(q_t, rel_emb_k.transpose(-2, -1))
        scores = scores + self._rel_to_abs(rel_logits)

        # Attention mask
        if attn_mask is not None:
            scores = scores + (1.0 - attn_mask) * -1e4

        p_attn = nn.functional.softmax(scores, dim=-1)  # (B, H, T, T)

        # Content-value output
        output = torch.matmul(p_attn, v_t)  # (B, H, T, D)

        # Relative-value output
        rel_emb_v = self._get_relative_embeddings(self.emb_rel_v, T)  # (1, 2T-1, D)
        rel_weights = self._abs_to_rel(p_attn)  # (B, H, T, 2T-1)
        output = output + torch.matmul(rel_weights, rel_emb_v)  # (B, H, T, D)

        # Back to (B, C, T)
        output = output.transpose(2, 3).reshape(B, C, T)
        return self.conv_o(output)


# ---------------------------------------------------------------------------
# Style Cross-Attention block
# ---------------------------------------------------------------------------


class StyleCrossAttention(nn.Module):
    """
    Text queries attend over style keys/values (2-head split-concat mechanism).
    Keys are derived via tanh from a learnable parameter (learnable_query).
    Values come from style.
    """

    def __init__(
        self: StyleCrossAttention,
        dim: int = 256,
        stl_dim: int = 256,
        n_style: int = 50,
        n_heads: int = 2,
        use_learnable_query: bool = False,
    ) -> None:
        super().__init__()
        self.Dh = dim // n_heads  # 128 per head
        self.scale = torch.sqrt(torch.tensor(dim, dtype=torch.float32))

        # Learnable projections (loaded from unnamed ONNX weights)
        self.W_key = nn.Linear(dim, stl_dim)
        self.W_value = nn.Linear(dim, stl_dim)
        self.W_query = nn.Linear(stl_dim, stl_dim)
        self.out_fc = nn.Linear(dim, dim)

        # Learnable query (pre-tanh), shape (1, n_style, stl_dim).
        # The effective keys are tanh(query).
        self.use_learnable_key = use_learnable_query
        self.query: nn.Parameter | None = None
        if use_learnable_query:
            self.query = nn.Parameter(torch.zeros(1, n_style, stl_dim))

    def compute_delta(
        self: StyleCrossAttention,
        kv: torch.Tensor,
        q: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute attention output delta (without residual add).
        x:       (B, T, dim)
        returns: (B, 50, dim)  — attention projection
        """
        Dh = self.Dh

        # Keys from latent: (B, T, 256) → split → stack → (2, B, T, 128)
        k = self.W_key(kv)
        k0, k1 = k.split(Dh, dim=-1)
        k_stack = torch.cat([k0.unsqueeze(0), k1.unsqueeze(0)], dim=0).transpose(
            2, 3
        )  # (2, B, 128, T)

        # Values from latent: (B, T, 256) → split → stack → (2, B, T, 128)
        v = self.W_value(kv)
        v0, v1 = v.split(Dh, dim=-1)
        v_stack = torch.cat([v0.unsqueeze(0), v1.unsqueeze(0)], dim=0)  # (2, B, T, 128)

        # Query
        if q is None:
            if self.query is None:
                raise ValueError("Either input query or learnable query must be set.")
            q = self.query  # (1, 50, 256)

        q0, q1 = self.W_query(q).split(Dh, dim=-1)
        q_stack = torch.cat(
            [q0.unsqueeze(0), q1.unsqueeze(0)], dim=0
        )  # (2, 1, 50, 128)
        q_stack = torch.tanh(q_stack)

        # Attention scores: (2, 1, 50, 128) @ (2, B, 128, T) → (2, B, 50, T)
        scores = torch.matmul(q_stack, k_stack) / self.scale

        # Softmax over style frames
        attn_w = nn.functional.softmax(scores, dim=-1)  # (2, B, 50, T)

        # Weighted sum over style: (2, B, 50, T) @ (2, B, T, 128) → (2, B, 50, 128)
        out = torch.matmul(attn_w, v_stack)

        # Merge 2 heads: (2, B, 50, 128) → split dim 0 → concat dim 3 → (1, B, 50, 256) → squeeze
        o0, o1 = out.split(1, dim=0)  # each (1, B, 50, 128)
        out = torch.cat([o0, o1], dim=-1).squeeze(0)  # (B, 50, 256)

        # Output projection + gate by text mask
        out = self.out_fc(out)
        return out, q  # (B, 50, 256), (1, 50, 256)

    def forward(
        self: StyleCrossAttention,
        x: torch.Tensor,
    ) -> torch.Tensor:
        x, q = self.compute_delta(x)
        return x + q


# ---------------------------------------------------------------------------
# Style Encoder Cross-Attention (2 cross-attention blocks + LayerNorm)
# ---------------------------------------------------------------------------


class StyleEncoderCrossAttention(nn.Module):
    def __init__(
        self: StyleEncoderCrossAttention,
        dim: int = 64,
        stl_dim: int = 16,
        n_style: int = 8,
        n_heads: int = 2,
    ) -> None:
        super().__init__()
        self.attention1 = StyleCrossAttention(
            dim=dim,
            stl_dim=stl_dim,
            n_heads=n_heads,
            n_style=n_style,
            use_learnable_query=True,
        )
        self.attention2 = StyleCrossAttention(
            dim=dim,
            stl_dim=stl_dim,
            n_heads=n_heads,
            n_style=n_style,
        )
        self.norm = nn.LayerNorm(stl_dim, eps=1e-6)

    def forward(self: StyleEncoderCrossAttention, x: torch.Tensor) -> torch.Tensor:
        """
        x:         (B, 64, T)   — latent encoder hidden layer (channel-first)
        returns:   (B, 16, 8)

        ONNX structure: both attention blocks add to the ORIGINAL text encoder output.
        - Add_output_0  = text_enc_orig + attention1.delta(text_enc_orig)
        - Add_1_output_0 = text_enc_orig + attention2.delta(Add_output_0)
        attention2 queries from attn1's output but residual is always the original.
        """
        x_0 = x.transpose(1, 2)  # (B, T, 64) — original

        # attention1: key/value from x_0
        x = self.attention1(x_0)

        # attention2: key/value from x_1
        x_t, _ = self.attention2.compute_delta(x_0, q=x)

        x_t = self.norm(x_t)

        # Transpose back and apply mask
        return x_t.transpose(1, 2)  # (B, 16, 8)


# ---------------------------------------------------------------------------
# Speech-Prompted Cross-Attention block
# ---------------------------------------------------------------------------


class SpeechPromptedCrossAttention(nn.Module):
    """
    Text queries attend over style keys/values (2-head split-concat mechanism).
    Keys are derived via tanh from a learnable parameter (learnable_query).
    Values come from style.
    """

    def __init__(
        self: SpeechPromptedCrossAttention,
        txt_dim=256,
        stl_dim=256,
        n_style: int = 50,
        n_heads=2,
    ) -> None:
        super().__init__()
        self.Dh = stl_dim // n_heads  # 128 per head
        self.scale = torch.sqrt(torch.tensor(stl_dim, dtype=torch.float32))

        # Learnable projections (loaded from unnamed ONNX weights)
        self.W_query = nn.Linear(txt_dim, stl_dim)
        self.W_value = nn.Linear(txt_dim, stl_dim)
        self.out_fc = nn.Linear(stl_dim, stl_dim)

        # Learnable key prototypes (pre-tanh), shape (2, 1, 128, n_style).
        # The effective keys are tanh(key).
        # Loaded from ONNX via atanh of the constant-folded post-tanh values.
        self.key = nn.Parameter(torch.zeros(n_heads, 1, self.Dh, n_style))

    def compute_delta(
        self: SpeechPromptedCrossAttention,
        x: torch.Tensor,
        stl_emb: torch.Tensor,
        txt_msk: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute attention output delta (without residual add).
        x:         (B, T, dim)
        style:     (B, n_style, dim)
        text_mask: (B, 1, T)
        returns:   (B, T, dim)  — masked attention projection
        """
        Dh = self.Dh

        # Values from style: (B, 50, 256) → split → stack → (2, B, 50, 128)
        v = self.W_value(stl_emb)
        v0, v1 = v.split(Dh, dim=-1)
        v_stack = torch.cat(
            [v0.unsqueeze(0), v1.unsqueeze(0)], dim=0
        )  # (2, B, 50, 128)

        # Queries from x: (B, T, 256) → split → stack → (2, B, T, 128)
        q = self.W_query(x)
        q0, q1 = q.split(Dh, dim=-1)
        q_stack = torch.cat([q0.unsqueeze(0), q1.unsqueeze(0)], dim=0)  # (2, B, T, 128)

        # Key
        key = torch.tanh(self.key)  # (2, 1, 128, 50)

        # Attention scores: (2, B, T, 128) @ (2, 1, 128, 50) → (2, B, T, 50)
        scores = torch.matmul(q_stack, key) / self.scale

        # Softmax over style frames
        attn_w = nn.functional.softmax(scores, dim=-1)  # (2, B, T, 50)

        # Zero out padded text positions
        mask_cond = txt_msk.permute(0, 2, 1).unsqueeze(0) == 0.0
        attn_w = torch.where(mask_cond, torch.zeros_like(attn_w), attn_w)

        # Weighted sum over style: (2, B, T, 50) @ (2, B, 50, 128) → (2, B, T, 128)
        out = torch.matmul(attn_w, v_stack)

        # Merge 2 heads: (2, B, T, 128) → split dim 0 → concat dim 3 → (1, B, T, 256) → squeeze
        o0, o1 = out.split(1, dim=0)  # each (1, B, T, 128)
        out = torch.cat([o0, o1], dim=-1).squeeze(0)  # (B, T, 256)

        # Output projection + gate by text mask
        out = self.out_fc(out)
        return out * txt_msk.permute(0, 2, 1)  # (B, T, 1) broadcast

    def forward(
        self: SpeechPromptedCrossAttention,
        x: torch.Tensor,
        stl_emb: torch.Tensor,
        txt_msk: torch.Tensor,
    ) -> torch.Tensor:
        return x + self.compute_delta(x, stl_emb, txt_msk)


# ---------------------------------------------------------------------------
# Speech-Prompted Text Encoder (2 cross-attention blocks + LayerNorm)
# ---------------------------------------------------------------------------


class SpeechPromptedTextEncoder(nn.Module):
    def __init__(
        self: SpeechPromptedTextEncoder,
        txt_dim: int = 256,
        stl_dim: int = 256,
        n_style: int = 50,
        n_heads: int = 2,
    ) -> None:
        super().__init__()
        self.attention1 = SpeechPromptedCrossAttention(
            txt_dim=txt_dim,
            stl_dim=stl_dim,
            n_style=n_style,
            n_heads=n_heads,
        )
        self.attention2 = SpeechPromptedCrossAttention(
            txt_dim=txt_dim,
            stl_dim=stl_dim,
            n_style=n_style,
            n_heads=n_heads,
        )
        self.norm = nn.LayerNorm(txt_dim, eps=1e-6)

    def forward(
        self,
        x: torch.Tensor,
        stl_emb: torch.Tensor,
        txt_msk: torch.Tensor,
    ) -> torch.Tensor:
        """
        x:         (B, 256, T)  — text encoder output (channel-first)
        stl_emb:   (B, 50, 256) — speech style
        txt_msk:   (B, 1, T)
        returns:   (B, 256, T)

        ONNX structure: both attention blocks add to the ORIGINAL text encoder output.
        - Add_output_0  = text_enc_orig + attention1.delta(text_enc_orig)
        - Add_1_output_0 = text_enc_orig + attention2.delta(Add_output_0)
        attention2 queries from attn1's output but residual is always the original.
        """
        x_0 = x.transpose(1, 2)  # (B, T, 256) — original

        # attention1: query + residual both from x_0
        delta_1 = self.attention1.compute_delta(x_0, stl_emb, txt_msk)
        x_1 = x_0 + delta_1  # Add_output_0

        # attention2: query from x_1, residual from x_0
        delta_2 = self.attention2.compute_delta(x_1, stl_emb, txt_msk)
        x_t = x_0 + delta_2  # Add_1_output_0

        x_t = self.norm(x_t)

        # Transpose back and apply mask
        return x_t.transpose(1, 2) * txt_msk  # (B, 256, T)


# ---------------------------------------------------------------------------
# Feed-forward block (used inside the attention encoder)
# ---------------------------------------------------------------------------


class FeedForwardBlock(nn.Module):
    def __init__(
        self: FeedForwardBlock, dim: int = 64, intermediate_dim: int = 256
    ) -> None:
        super().__init__()
        self.conv_1 = nn.Conv1d(dim, intermediate_dim, 1)
        self.conv_2 = nn.Conv1d(intermediate_dim, dim, 1)

    def forward(
        self: FeedForwardBlock,
        x: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        x = self.conv_1(x * mask)
        x = torch.nn.functional.relu(x)
        x = self.conv_2(x * mask)
        return x * mask
