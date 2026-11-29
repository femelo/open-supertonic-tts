from __future__ import annotations
from typing import Any, Literal
import torch
import onnx
from torch import nn
import numpy as np
from open_supertonic_tts.models.modules.components import (
    ConvNextBlock,
)


# ---------------------------------------------------------------------------
# Time Encoder
# ---------------------------------------------------------------------------


class VFTimeEncoder(nn.Module):
    """
    Encodes t = current_step / total_step into a (B, 64, 1) conditioning vector.

    Sinusoidal: angle = t * 1000.0 * freq, embed = cat(sin, cos) → (B, 64)
    MLP: Linear(64→256) → Mish → Linear(256→64)
    """

    def __init__(
        self: VFTimeEncoder,
        n_freqs: int = 32,
        mlp_hidden: int = 256,
        mlp_out: int = 64,
        scale: float = 1000.0,
    ) -> None:
        super().__init__()
        self.scale = scale
        # Frequencies stored as buffer (loaded from ONNX constant)
        self.register_buffer("freqs", torch.zeros(1, n_freqs))  # (1, 32)
        # MLP: input dim = 2 * n_freqs = 64
        self.linear1 = nn.Linear(2 * n_freqs, mlp_hidden)
        self.linear2 = nn.Linear(mlp_hidden, mlp_out)

    def forward(self: VFTimeEncoder, t: torch.Tensor) -> torch.Tensor:
        """t: (B,) fractional step in [0, 1)"""
        # Sinusoidal embedding
        t = t.unsqueeze(1)  # (B, 1)
        angles = t * self.scale * self.freqs  # (B, 32)  # type: ignore
        embed = torch.cat([angles.sin(), angles.cos()], dim=-1)  # (B, 64)
        # MLP with Mish activation: x * tanh(softplus(x))
        h = self.linear1(embed)  # (B, 256)
        h = h * torch.tanh(nn.functional.softplus(h))  # Mish
        h = self.linear2(h)  # (B, 64)
        return h.unsqueeze(-1)  # (B, 64, 1)


# ---------------------------------------------------------------------------
# Text Cross-Attention with RoPE
# ---------------------------------------------------------------------------


class VFTextCrossAttention(nn.Module):
    """
    4-head cross-attention from latent queries to text_emb keys/values.
    Uses fractional RoPE (position / sequence_length * theta).

    latent:   (B, 512, L)  — channel-first
    text_emb: (B, 256, T)  — channel-first
    """

    def __init__(
        self: VFTextCrossAttention,
        lat_dim: int = 512,
        txt_dim: int = 256,
        n_heads: int = 4,
        head_dim: int = 64,
        max_positions: int = 1000,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        proj_dim = n_heads * head_dim  # 256
        self.scale = torch.sqrt(torch.tensor(proj_dim, dtype=torch.float32))

        # Projections (weights loaded transposed from ONNX MatMul)
        self.W_query = nn.Linear(lat_dim, proj_dim)
        self.W_key = nn.Linear(txt_dim, proj_dim)
        self.W_value = nn.Linear(txt_dim, proj_dim)
        self.out_fc = nn.Linear(proj_dim, lat_dim)
        self.norm = nn.LayerNorm(lat_dim, eps=1e-6)

        # RoPE buffers
        self.register_buffer(
            "increments",
            torch.arange(max_positions).reshape(1, max_positions, 1).long(),
        )
        self.register_buffer("theta", torch.zeros(1, 1, head_dim // 2))  # (1, 1, 32)

    def _rope(
        self: VFTextCrossAttention, x: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply RoPE to x: (H, B, L, D) using positions: (B, L, D // 2).
        positions = (idx / length) * theta  already computed.
        """
        cos_ = positions.cos().unsqueeze(0)  # (1, B, L, 32)
        sin_ = positions.sin().unsqueeze(0)  # (1, B, L, 32)
        x1 = x[..., : self.head_dim // 2]  # (H, B, L, 32)
        x2 = x[..., self.head_dim // 2 :]  # (H, B, L, 32)
        return torch.cat(
            [
                x1 * cos_ - x2 * sin_,
                x1 * sin_ + x2 * cos_,
            ],
            dim=-1,
        )

    def forward(
        self: VFTextCrossAttention,
        latent: torch.Tensor,
        txt_emb: torch.Tensor,
        lat_msk: torch.Tensor,
        txt_msk: torch.Tensor,
    ) -> torch.Tensor:
        """
        latent:     (B, 512, L)
        text_emb:   (B, 256, T)
        latent_mask:(B, 1, L)
        text_mask:  (B, 1, T)
        """
        B, _, L = latent.shape
        T = txt_emb.shape[2]
        _H, D = self.n_heads, self.head_dim

        # Convert to sequence-major
        x_seq = latent.transpose(1, 2)  # (B, L, 512)
        txt_seq = txt_emb.transpose(1, 2)  # (B, T, 256)

        # Linear projections
        q = self.W_query(x_seq)  # (B, L, 256)
        k = self.W_key(txt_seq)  # (B, T, 256)
        v = self.W_value(txt_seq)  # (B, T, 256)

        # Split into H heads: (H, B, L/T, D)
        def split_heads(t):
            _B, S, _ = t.shape
            parts = t.split(D, dim=-1)  # H tensors of (B, S, D)
            return torch.stack(parts, dim=0)  # (H, B, S, D)

        q_h = split_heads(q)  # (H, B, L, 64)
        k_h = split_heads(k)  # (H, B, T, 64)
        v_h = split_heads(v)  # (H, B, T, 64)

        # RoPE: fractional positions = idx / actual_length
        lat_len = lat_msk.sum(dim=[1, 2]).reshape(B, 1, 1)  # (B, 1, 1) actual lengths
        txt_len = txt_msk.sum(dim=[1, 2]).reshape(B, 1, 1)  # (B, 1, 1)

        pos_q = (
            self.increments[:, :L] / lat_len * self.theta  # type: ignore
        )  # (B, L, 32)
        pos_k = (
            self.increments[:, :T] / txt_len * self.theta  # type: ignore
        )  # (B, T, 32)

        q_rot = self._rope(q_h, pos_q)  # (H, B, L, 64)
        k_rot = self._rope(k_h, pos_k)  # (H, B, T, 64)

        # Attention: (H, B, L, T)
        scores = torch.matmul(q_rot, k_rot.transpose(-2, -1)) / self.scale

        # Mask out padded text positions with -inf
        # text_mask (B, 1, T) → (1, B, 1, T)
        t_mask = txt_msk.unsqueeze(0) == 0.0
        scores = scores.masked_fill(t_mask, float("-inf"))

        attn_w = nn.functional.softmax(scores, dim=-1)

        # Zero out padded latent positions
        # latent_mask (B, 1, L) → transpose → (B, L, 1) → unsqueeze → (1, B, L, 1)
        l_mask = lat_msk.permute(0, 2, 1).unsqueeze(0) == 0.0
        attn_w = attn_w.masked_fill(l_mask, 0.0)

        out = torch.matmul(attn_w, v_h)  # (H, B, L, 64)

        # Merge heads: (H, B, L, 64) → cat along last dim → (B, L, 256)
        out = torch.cat(out.unbind(0), dim=-1)  # (B, L, 256)

        # Output projection + residual + norm
        out = self.out_fc(out)  # (B, L, 512)
        out = out * lat_msk.permute(0, 2, 1)  # mask output

        x_seq = x_seq + out  # residual
        x_seq = self.norm(x_seq)

        return x_seq.transpose(1, 2) * lat_msk  # (B, 512, L)


# ---------------------------------------------------------------------------
# Style Cross-Attention (fixed key prototypes from constant tile)
# ---------------------------------------------------------------------------


class VFStyleCrossAttention(nn.Module):
    """
    2-head cross-attention from latent queries to style_ttl values.
    Keys are derived from a constant prototype tensor (tanh of W_key applied to
    a fixed reference tensor), values come from style_ttl.

    ONNX structure:
      - W_key applied to a constant (1, 50, 256) tile → tanh → key_protos (2, 1, 128, 50)
      - W_value applied to style_ttl (B, 50, 256) → values
      - W_query applied to latent (B, L, 512) → queries
    """

    def __init__(
        self: VFStyleCrossAttention,
        lat_dim: int = 512,
        stl_dim: int = 256,
        n_style: int = 50,
        head_dim: int = 128,
        n_heads=2,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        proj_dim = n_heads * head_dim  # 256
        self.scale = torch.sqrt(torch.tensor(proj_dim, dtype=torch.float32))

        self.W_query = nn.Linear(lat_dim, proj_dim)
        self.W_key = nn.Linear(stl_dim, proj_dim)
        self.W_value = nn.Linear(stl_dim, proj_dim)
        self.out_fc = nn.Linear(proj_dim, lat_dim)
        self.norm = nn.LayerNorm(lat_dim, eps=1e-6)

        # Constant prototype input for keys: (1, n_style, style_dim)
        self.key = nn.Parameter(torch.zeros(1, n_style, stl_dim))

    def forward(
        self: VFStyleCrossAttention,
        latent: torch.Tensor,
        stl_emb: torch.Tensor,
        lat_msk: torch.Tensor,
    ) -> torch.Tensor:
        """
        latent:     (B, 512, L)
        stl_emb:    (B, 50, 256)
        lat_msk:    (B, 1, L)
        """
        B, _, L = latent.shape
        _H, Dh = self.n_heads, self.head_dim

        x_seq = latent.transpose(1, 2)  # (B, L, 512)

        # Values from style
        v = self.W_value(stl_emb)  # (B, 50, 256)
        v0, v1 = v.split(Dh, dim=-1)
        v_stack = torch.stack([v0, v1], dim=0)  # (2, B, 50, 128)

        # Queries from latent
        q = self.W_query(x_seq)  # (B, L, 256)
        q0, q1 = q.split(Dh, dim=-1)
        q_stack = torch.stack([q0, q1], dim=0)  # (2, B, L, 128)

        # (1, 50, 256) → W_key → (1, 50, 256) → split 2 × (1, 50, 128)
        k = self.W_key(self.key)  # (1, 50, 256)
        k0, k1 = k.split(self.head_dim, dim=-1)
        # (2, 1, 50, 128) → transpose → (2, 1, 128, 50) → tanh
        k_stack = torch.stack([k0, k1], dim=0)  # (2, 1, 50, 128)
        k_stack = torch.tanh(k_stack.transpose(-2, -1))  # (2, 1, 128, 50)

        # Scores: (2, B, L, 128) @ (2, 1, 128, 50) → (2, B, L, 50)
        scores = torch.matmul(q_stack, k_stack) / self.scale

        attn_w = nn.functional.softmax(scores, dim=-1)

        # Zero out padded latent positions
        l_mask = lat_msk.permute(0, 2, 1).unsqueeze(0) == 0.0  # (1, B, L, 1)
        attn_w = attn_w.masked_fill(l_mask, 0.0)

        out = torch.matmul(attn_w, v_stack)  # (2, B, L, 128)
        # Merge heads
        out = torch.cat(out.unbind(0), dim=-1)  # (B, L, 256)

        out = self.out_fc(out)  # (B, L, 512)
        out = out * lat_msk.permute(0, 2, 1)  # mask

        x_seq = x_seq + out  # residual
        x_seq = self.norm(x_seq)

        return x_seq.transpose(1, 2) * lat_msk  # (B, 512, L)


# ---------------------------------------------------------------------------
# Vector Field Estimator (full model)
# ---------------------------------------------------------------------------


class VectorFieldEstimator(nn.Module):
    """
    Conditional flow matching vector field estimator.

    Produces a one-step ODE update:
        denoised = (noisy_latent + v(noisy_latent, t) / total_step) * latent_mask
    """

    def __init__(
        self: VectorFieldEstimator,
        latent_dim: int = 144,
        hidden_dim: int = 512,
        interm_dim: int = 1024,
        txt_dim: int = 256,
        n_groups: int = 4,
        n_cn_layers: int = 4,
        time_emb_dim: int = 64,
        solver: Literal["euler", "midpoint"] = "euler",
    ) -> None:
        super().__init__()
        if solver not in ("euler", "midpoint"):
            raise ValueError(f"Invalid solver: {solver}")
        self.solver = solver
        # Input projection
        self.proj_in = nn.Conv1d(latent_dim, hidden_dim, kernel_size=1)

        # Time encoder
        self.time_encoder = VFTimeEncoder(
            n_freqs=32,
            mlp_hidden=256,
            mlp_out=time_emb_dim,
            scale=1000.0,
        )

        # 4 groups × 6 blocks = 24 main blocks
        # Each group: 4×ConvNext, TimeLinear, ConvNext, TextAttn, ConvNext, StyleAttn
        self.n_groups = n_groups
        self.big_convnext = nn.ModuleList()  # blocks 0, 6, 12, 18: 4×ConvNext each
        self.time_linears = nn.ModuleList()  # blocks 1, 7, 13, 19: Linear(64→512)
        self.small_convnext1 = nn.ModuleList()  # blocks 2, 8, 14, 20: 1×ConvNext
        self.text_attn = nn.ModuleList()  # blocks 3, 9, 15, 21: TextCrossAttn
        self.small_convnext2 = nn.ModuleList()  # blocks 4, 10, 16, 22: 1×ConvNext
        self.style_attn = nn.ModuleList()  # blocks 5, 11, 17, 23: StyleCrossAttn

        for _ in range(n_groups):
            self.big_convnext.append(
                nn.ModuleList(
                    [
                        ConvNextBlock(
                            dim=hidden_dim,
                            interm_dim=interm_dim,
                            dilation=2**j,
                        )
                        for j in range(n_cn_layers)
                    ]
                )
            )
            self.time_linears.append(nn.Linear(time_emb_dim, hidden_dim))
            self.small_convnext1.append(
                ConvNextBlock(
                    dim=hidden_dim,
                    interm_dim=interm_dim,
                )
            )
            self.text_attn.append(VFTextCrossAttention(txt_dim=txt_dim))
            self.small_convnext2.append(
                ConvNextBlock(
                    dim=hidden_dim,
                    interm_dim=interm_dim,
                )
            )
            self.style_attn.append(VFStyleCrossAttention())

        # Final ConvNext stack
        self.last_convnext = nn.ModuleList(
            [
                ConvNextBlock(
                    dim=hidden_dim,
                    interm_dim=interm_dim,
                )
                for _ in range(n_cn_layers)
            ]
        )

        # Output projection
        self.proj_out = nn.Conv1d(hidden_dim, latent_dim, kernel_size=1)

    def compute_velocity(
        self: VectorFieldEstimator,
        z_t: torch.Tensor,
        txt_emb: torch.Tensor,
        stl_emb: torch.Tensor,
        lat_msk: torch.Tensor,
        txt_msk: torch.Tensor | None,
        t: torch.Tensor,
    ) -> torch.Tensor:
        # Time embedding
        time_emb = self.time_encoder(t)  # (B, 64, 1)

        # Input projection
        x = self.proj_in(z_t) * lat_msk  # (B, 512, L)

        # Main blocks (4 groups)
        for g in range(self.n_groups):
            # 4× ConvNext
            for block in self.big_convnext[g]:  # type: ignore
                x = block(x, lat_msk)

            # Time conditioning: Linear(64→512) output broadcast-added to latent
            t_cond = self.time_linears[g](time_emb.squeeze(-1)).unsqueeze(
                -1
            )  # (B, 512, 1)
            x = (x + t_cond) * lat_msk

            # 1× ConvNext
            x = self.small_convnext1[g](x, lat_msk)

            # Text cross-attention
            x = self.text_attn[g](x, txt_emb, lat_msk, txt_msk)

            # 1× ConvNext
            x = self.small_convnext2[g](x, lat_msk)

            # Style cross-attention
            x = self.style_attn[g](x, stl_emb, lat_msk)

        # Last ConvNext stack
        for block in self.last_convnext:
            x = block(x, lat_msk)

        # Output projection
        v = self.proj_out(x) * lat_msk  # (B, 144, L) velocity field
        return v

    def solve(
        self: VectorFieldEstimator,
        z_t: torch.Tensor,
        txt_emb: torch.Tensor,
        stl_emb: torch.Tensor,
        lat_msk: torch.Tensor,
        txt_msk: torch.Tensor | None,
        t: torch.Tensor,
        dt: torch.Tensor,
    ) -> torch.Tensor:

        # Calculate midpoint velocity
        v_t = self.compute_velocity(
            z_t,
            txt_emb,
            stl_emb,
            lat_msk,
            txt_msk,
            t,
        )
        if self.solver == "euler":
            # Euler ODE integration step
            v = v_t
        else:
            # Midpoint ODE integration step
            v = self.compute_velocity(
                z_t + v_t * dt[:, None, None] / 2,
                txt_emb,
                stl_emb,
                lat_msk,
                txt_msk,
                t + dt / 2,
            )

        z = (z_t + v * dt[:, None, None]) * lat_msk

        return z

    def forward(
        self: VectorFieldEstimator,
        z_t: torch.Tensor,
        txt_emb: torch.Tensor,
        stl_emb: torch.Tensor,
        lat_msk: torch.Tensor,
        txt_msk: torch.Tensor,
        t: torch.Tensor,
        dt: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.training:
            return self.compute_velocity(
                z_t,
                txt_emb,
                stl_emb,
                lat_msk,
                txt_msk,
                t,  # (B,) in [0, 1)
            )
        elif dt is not None:
            return self.solve(
                z_t,
                txt_emb,
                stl_emb,
                lat_msk,
                txt_msk,
                t,
                dt,
            )
        else:
            raise ValueError("The time step 'dt' cannot be None during inference.")

    @staticmethod
    def load_from_onnx(onnx_path: str, training: bool = False) -> VectorFieldEstimator:
        model = onnx.load(onnx_path)
        w = {
            init.name: torch.from_numpy(np.array(onnx.numpy_helper.to_array(init)))
            for init in model.graph.initializer
        }

        ve = VectorFieldEstimator()
        sd = ve.state_dict()

        def cp(onnx_key: str, pt_key: str, transform: Any = None) -> None:
            val = w[onnx_key]
            if transform is not None:
                val = transform(val)
            sd[pt_key] = val

        prefix = "tts.ttl.vector_field."

        # ---------- proj_in (no bias — zero it out) ----------
        cp(prefix + "proj_in.net.weight", "proj_in.weight")
        sd["proj_in.bias"] = torch.zeros(512)

        # ---------- time_encoder ----------
        cp(
            "/vector_field/time_encoder/sinusoidal/Constant_3_output_0",
            "time_encoder.freqs",
        )
        # Gemm weights load directly (transB=1 default → same as PyTorch Linear)
        cp(prefix + "time_encoder.mlp.0.linear.weight", "time_encoder.linear1.weight")
        cp(prefix + "time_encoder.mlp.0.linear.bias", "time_encoder.linear1.bias")
        cp(prefix + "time_encoder.mlp.2.linear.weight", "time_encoder.linear2.weight")
        cp(prefix + "time_encoder.mlp.2.linear.bias", "time_encoder.linear2.bias")

        # ---------- main blocks (4 groups) ----------
        # Anonymous MatMul indices per group:
        # Group 0: time=3095, q=3101,k=3102,v=3103,o=3110, sq=3116,sk=3117,sv=3118,so=3119
        # Group 1: time=3140, q=3146,k=3147,v=3148,o=3155, sq=3161,sk=3162,sv=3163,so=3164
        # Group 2: time=3185, q=3191,k=3192,v=3193,o=3200, sq=3206,sk=3207,sv=3208,so=3209
        # Group 3: time=3230, q=3236,k=3237,v=3238,o=3245, sq=3251,sk=3252,sv=3253,so=3254
        attn_block_ids = [3, 9, 15, 21]
        style_block_ids = [5, 11, 17, 23]
        anon = {
            0: dict(
                time=3095,
                q=3101,
                k=3102,
                v=3103,
                o=3110,
                sq=3116,
                sk=3117,
                sv=3118,
                so=3119,
            ),
            1: dict(
                time=3140,
                q=3146,
                k=3147,
                v=3148,
                o=3155,
                sq=3161,
                sk=3162,
                sv=3163,
                so=3164,
            ),
            2: dict(
                time=3185,
                q=3191,
                k=3192,
                v=3193,
                o=3200,
                sq=3206,
                sk=3207,
                sv=3208,
                so=3209,
            ),
            3: dict(
                time=3230,
                q=3236,
                k=3237,
                v=3238,
                o=3245,
                sq=3251,
                sk=3252,
                sv=3253,
                so=3254,
            ),
        }

        # ConvNext block indices in main_blocks:
        # Group g: big = {0,6,12,18}[g], with 4 sub-blocks each
        #          small1 = {2,8,14,20}[g], small2 = {4,10,16,22}[g]
        big_idx = [0, 6, 12, 18]
        small1_idx = [2, 8, 14, 20]
        small2_idx = [4, 10, 16, 22]

        def cp_convnext(onnx_base, pt_base):
            cp(onnx_base + "dwconv.weight", pt_base + "dwconv.weight")
            cp(onnx_base + "dwconv.bias", pt_base + "dwconv.bias")
            cp(onnx_base + "norm.norm.weight", pt_base + "norm.weight")
            cp(onnx_base + "norm.norm.bias", pt_base + "norm.bias")
            cp(onnx_base + "pwconv1.weight", pt_base + "pwconv1.weight")
            cp(onnx_base + "pwconv1.bias", pt_base + "pwconv1.bias")
            cp(onnx_base + "pwconv2.weight", pt_base + "pwconv2.weight")
            cp(onnx_base + "pwconv2.bias", pt_base + "pwconv2.bias")
            cp(onnx_base + "gamma", pt_base + "gamma")

        for g in range(4):
            ids = anon[g]

            # Big ConvNext (4 sub-blocks)
            bi = big_idx[g]
            for j in range(4):
                cp_convnext(
                    f"{prefix}main_blocks.{bi}.convnext.{j}.", f"big_convnext.{g}.{j}."
                )

            # Time linear (ONNX MatMul: x @ W, so W_pt = W.T)
            cp(f"onnx::MatMul_{ids['time']}", f"time_linears.{g}.weight", lambda x: x.T)
            cp(
                f"{prefix}main_blocks.{attn_block_ids[g]}.attn.W_query.linear.bias",
                f"time_linears.{g}.bias",
            )
            # Wait — the bias for time_linear is main_blocks.{1,7,13,19}.linear.linear.bias
            # Fix: use the correct named bias
            sd[f"time_linears.{g}.bias"] = w[
                f"{prefix}main_blocks.{[1, 7, 13, 19][g]}.linear.linear.bias"
            ]

            # Small ConvNext 1
            cp_convnext(
                f"{prefix}main_blocks.{small1_idx[g]}.convnext.0.",
                f"small_convnext1.{g}.",
            )

            # Text cross-attention (block 3/9/15/21)
            abn = attn_block_ids[g]
            apt = f"text_attn.{g}."
            cp(f"onnx::MatMul_{ids['q']}", apt + "W_query.weight", lambda x: x.T)
            cp(
                f"{prefix}main_blocks.{abn}.attn.W_query.linear.bias",
                apt + "W_query.bias",
            )
            cp(f"onnx::MatMul_{ids['k']}", apt + "W_key.weight", lambda x: x.T)
            cp(f"{prefix}main_blocks.{abn}.attn.W_key.linear.bias", apt + "W_key.bias")
            cp(f"onnx::MatMul_{ids['v']}", apt + "W_value.weight", lambda x: x.T)
            cp(
                f"{prefix}main_blocks.{abn}.attn.W_value.linear.bias",
                apt + "W_value.bias",
            )
            cp(f"onnx::MatMul_{ids['o']}", apt + "out_fc.weight", lambda x: x.T)
            cp(
                f"{prefix}main_blocks.{abn}.attn.out_fc.linear.bias",
                apt + "out_fc.bias",
            )
            cp(f"{prefix}main_blocks.{abn}.norm.norm.weight", apt + "norm.weight")
            cp(f"{prefix}main_blocks.{abn}.norm.norm.bias", apt + "norm.bias")
            # RoPE buffers (same for all groups — shared from block 3)
            cp("tts.ttl.vector_field.main_blocks.3.attn.theta", apt + "theta")
            cp("tts.ttl.vector_field.main_blocks.3.attn.increments", apt + "increments")

            # Small ConvNext 2
            cp_convnext(
                f"{prefix}main_blocks.{small2_idx[g]}.convnext.0.",
                f"small_convnext2.{g}.",
            )

            # Style cross-attention (block 5/11/17/23)
            sbn = style_block_ids[g]
            spt = f"style_attn.{g}."
            cp(f"onnx::MatMul_{ids['sq']}", spt + "W_query.weight", lambda x: x.T)
            cp(
                f"{prefix}main_blocks.{sbn}.attention.W_query.linear.bias",
                spt + "W_query.bias",
            )
            cp(f"onnx::MatMul_{ids['sk']}", spt + "W_key.weight", lambda x: x.T)
            cp(
                f"{prefix}main_blocks.{sbn}.attention.W_key.linear.bias",
                spt + "W_key.bias",
            )
            cp(f"onnx::MatMul_{ids['sv']}", spt + "W_value.weight", lambda x: x.T)
            cp(
                f"{prefix}main_blocks.{sbn}.attention.W_value.linear.bias",
                spt + "W_value.bias",
            )
            cp(f"onnx::MatMul_{ids['so']}", spt + "out_fc.weight", lambda x: x.T)
            cp(
                f"{prefix}main_blocks.{sbn}.attention.out_fc.linear.bias",
                spt + "out_fc.bias",
            )
            cp(f"{prefix}main_blocks.{sbn}.norm.norm.weight", spt + "norm.weight")
            cp(f"{prefix}main_blocks.{sbn}.norm.norm.bias", spt + "norm.bias")
            # Constant prototype for keys
            cp("/Expand_output_0", spt + "key")

        # ---------- last_convnext ----------
        for j in range(4):
            cp_convnext(f"{prefix}last_convnext.convnext.{j}.", f"last_convnext.{j}.")

        # ---------- proj_out (no bias — zero it out) ----------
        cp(prefix + "proj_out.net.weight", "proj_out.weight")
        sd["proj_out.bias"] = torch.zeros(144)

        ve.load_state_dict(sd, strict=True)
        if not training:
            ve.eval()
        return ve

    def save(self: VectorFieldEstimator, path: str) -> None:
        torch.save(self, path)

    @staticmethod
    def load(path: str, map_location: str = "cpu") -> "VectorFieldEstimator":
        return torch.load(path, weights_only=False, map_location=map_location)
