from __future__ import annotations
from typing import Any
import torch
from torch import nn
import numpy as np
import onnx
from open_supertonic_tts.models.modules.components import (
    ConvNextBlock,
    MultiHeadRelativeAttention,
    FeedForwardBlock,
    StyleEncoderCrossAttention,
    SpeechPromptedTextEncoder,
)


# ---------------------------------------------------------------------------
# Text-to-latent Predictor Style Encoder
# ---------------------------------------------------------------------------


class TTLStyleEncoder(nn.Module):
    def __init__(
        self: TTLStyleEncoder,
        input_dim: int = 144,
        embed_dim: int = 256,
        ffnet_dim: int = 1024,
        n_style: int = 50,
        stl_dim: int = 256,
        n_cn_layers: int = 6,
        cn_scale: float | None = None,
    ) -> None:
        """Defaults follow tts.json ``ttl.style_encoder`` (144→256, 6 ConvNeXt
        blocks of width 1024, 50 prototypes, all attention sizes 256)."""
        super().__init__()
        self.proj_in = nn.Linear(input_dim, embed_dim)

        # ConvNext stack
        self.convnext = nn.ModuleList(
            [
                ConvNextBlock(
                    dim=embed_dim,
                    interm_dim=ffnet_dim,
                    scale=cn_scale or 1.0,
                    per_item_edge=True,
                )
                for _ in range(n_cn_layers)
            ]
        )

        self.style_token_layer = StyleEncoderCrossAttention(
            dim=embed_dim,
            stl_dim=stl_dim,
            n_style=n_style,
            n_heads=2,
        )

    @property
    def prototypes(self: TTLStyleEncoder) -> torch.Tensor:
        """Learnable query prototypes P, shape (1, n_style, prototype_dim)."""
        return self.style_token_layer.attention1.query

    def tie_prototypes(
        self: TTLStyleEncoder,
        prototypes: torch.Tensor,
        trainable: bool = False,
    ) -> None:
        """Use the downstream style prototypes P as this encoder's queries.

        Supertone keeps one table of 50 prototypes per model: the reference
        encoder's learnable queries, which the text encoder and VF estimator
        also turn into their style keys (tanh(W_key·P)).  When those modules
        are frozen, copying P here makes style slot *i* written by this
        encoder the slot that key *i* reads downstream.  P is frozen unless
        ``trainable``.
        """
        query = self.style_token_layer.attention1.query
        if query is None or query.shape != prototypes.shape:
            raise ValueError(
                f"prototype shape {tuple(prototypes.shape)} does not match the "
                f"encoder queries {None if query is None else tuple(query.shape)}"
            )
        with torch.no_grad():
            query.copy_(prototypes.to(query))
        query.requires_grad_(trainable)

    def forward(
        self: TTLStyleEncoder,
        x: torch.Tensor,
        msk: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (B, C, T) channels-first; msk: (B, 1, T) valid-frame mask or None
        if msk is not None:
            msk = msk.to(x.dtype)
        x = self.proj_in(x.transpose(1, 2)).transpose(1, 2)  # (B, embed_dim, T)
        for block in self.convnext:
            x = block(x, msk)
        return self.style_token_layer(x, msk)  # (B, T_y=50, C_y=256)

    def save(self: TTLStyleEncoder, path: str) -> None:
        torch.save(self, path)

    @staticmethod
    def load(path: str, map_location: str = "cpu") -> "TTLStyleEncoder":
        return torch.load(path, weights_only=False, map_location=map_location)


def load_ttl_prototypes(source: str | nn.Module) -> torch.Tensor:
    """Style prototypes P (1, n_style, stl_dim) of a VectorFieldEstimator.

    ``source`` is a VectorFieldEstimator, a ``vector_estimator.pt`` file, or a
    directory containing one.  P is the constant (``/Expand_output_0`` in the
    ONNX) that every VF style-attention block turns into its keys; the PT port
    stores it as ``style_attn.<g>.key``.
    """
    import os

    vf = source
    if isinstance(source, str):
        path = os.path.join(source, "vector_estimator.pt") if os.path.isdir(source) else source
        vf = torch.load(path, weights_only=False, map_location="cpu")
    keys = [blk.key.detach() for blk in vf.style_attn]
    if any(not torch.equal(keys[0], k) for k in keys[1:]):
        raise ValueError("VF style-attention blocks do not share one prototype table")
    return keys[0].clone()


# ---------------------------------------------------------------------------
# Text-to-latent Text Pre-Encoder
# ---------------------------------------------------------------------------


class TTLTextPreEncoder(nn.Module):
    def __init__(
        self: TTLTextPreEncoder,
        vocab_size=163,
        embed_dim=256,
        ffnet_dim=1024,
        n_cn_layers=6,
        n_attn_layers=4,
        n_heads=4,
        window_size=4,
        cn_scale: float | None = None,
    ) -> None:
        super().__init__()
        self.char_embedder = nn.Embedding(vocab_size, embed_dim)

        self.convnext = nn.ModuleList(
            [
                ConvNextBlock(
                    dim=embed_dim,
                    interm_dim=ffnet_dim,
                    scale=cn_scale or 1.0,
                )
                for _ in range(n_cn_layers)
            ]
        )

        self.attn_layers = nn.ModuleList(
            [
                MultiHeadRelativeAttention(
                    channels=embed_dim,
                    n_heads=n_heads,
                    window_size=window_size,
                )
                for _ in range(n_attn_layers)
            ]
        )
        self.norm_layers_1 = nn.ModuleList(
            [nn.LayerNorm(embed_dim, eps=1e-6) for _ in range(n_attn_layers)]
        )
        self.ffn_layers = nn.ModuleList(
            [FeedForwardBlock(embed_dim, ffnet_dim) for _ in range(n_attn_layers)]
        )
        self.norm_layers_2 = nn.ModuleList(
            [nn.LayerNorm(embed_dim, eps=1e-6) for _ in range(n_attn_layers)]
        )

    def _apply_layer_norm(
        self: TTLTextPreEncoder,
        norm: nn.Module,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Apply LayerNorm to a (B, C, T) tensor."""
        return norm(x.transpose(1, 2)).transpose(1, 2)

    def forward(
        self: TTLTextPreEncoder,
        txt_ids: torch.Tensor,
        txt_msk: torch.Tensor,
    ) -> torch.Tensor:
        """
        txt_ids: (B, T)                    int64
        txt_msk: (B, 1, T)                 float32

        returns txt_emb: (B, embed_dim, T) float32
        """
        # Character embeddings
        x = self.char_embedder(txt_ids).transpose(1, 2)  # (B, 256, T)
        x = x * txt_msk

        # ConvNext stack
        for block in self.convnext:
            x = block(x) * txt_msk

        convnext_out = x

        # Attention mask: (B, 1, T, T)
        attn_mask = txt_msk.unsqueeze(2) * txt_msk.unsqueeze(-1)

        # 4-layer POST-NORM transformer
        x = x * txt_msk
        for attn, norm1, ffn, norm2 in zip(
            self.attn_layers, self.norm_layers_1, self.ffn_layers, self.norm_layers_2
        ):
            x = self._apply_layer_norm(norm1, x + attn(x, attn_mask))
            x = self._apply_layer_norm(norm2, x + ffn(x, txt_msk))

        # Big skip + final mask
        x = (x * txt_msk + convnext_out) * txt_msk
        return x


# ---------------------------------------------------------------------------
# Text-to-latent Text Encoder
# ---------------------------------------------------------------------------


class TTLTextEncoder(nn.Module):
    def __init__(
        self: TTLTextEncoder,
        vocab_size: int = 163,
        embed_dim: int = 256,
        ffnet_dim: int = 1024,
        n_cn_layers: int = 6,
        n_attn_layers: int = 4,
        n_heads: int = 4,
        window_size=4,
        txt_dim: int = 256,
        stl_dim: int = 256,
        n_style: int = 50,
    ) -> None:
        super().__init__()
        self.text_encoder = TTLTextPreEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            ffnet_dim=ffnet_dim,
            n_cn_layers=n_cn_layers,
            n_attn_layers=n_attn_layers,
            n_heads=n_heads,
            window_size=window_size,
        )
        self.speech_prompted_text_encoder = SpeechPromptedTextEncoder(
            txt_dim=txt_dim,
            stl_dim=stl_dim,
            n_style=n_style,
            n_heads=2,
        )

    def forward(
        self: TTLTextEncoder,
        txt_ids: torch.Tensor,
        stl_emb: torch.Tensor,
        txt_msk: torch.Tensor,
    ) -> torch.Tensor:
        """
        txt_ids:         (B, T)       int64
        stl_emb:         (B, 50, 256) float32
        txt_msk:         (B, 1, T)    float32
        returns txt_emb: (B, 256, T)  float32
        """
        x = self.text_encoder(txt_ids, txt_msk)
        return self.speech_prompted_text_encoder(x, stl_emb, txt_msk)

    @staticmethod
    def load_from_onnx(onnx_path: str, training: bool = False) -> TTLTextEncoder:
        """Load a TextEncoderModel with weights extracted from the ONNX model."""
        model = onnx.load(onnx_path)
        w = {
            init.name: torch.from_numpy(np.array(onnx.numpy_helper.to_array(init)))
            for init in model.graph.initializer
        }

        te = TTLTextEncoder()
        sd = te.state_dict()

        def cp(onnx_key: str, pt_key: str, transform: Any = None) -> None:
            val = w[onnx_key]
            if transform is not None:
                val = transform(val)
            sd[pt_key] = val

        prefix = "tts.ttl."

        # ---- text_encoder ---------------------------------------------------
        enc = "text_encoder."
        cp(
            prefix + "text_encoder.text_embedder.char_embedder.weight",
            enc + "char_embedder.weight",
        )

        for i in range(6):
            p = f"{prefix}text_encoder.convnext.convnext.{i}."
            sp = f"{enc}convnext.{i}."
            cp(p + "dwconv.weight", sp + "dwconv.weight")
            cp(p + "dwconv.bias", sp + "dwconv.bias")
            cp(p + "norm.norm.weight", sp + "norm.weight")
            cp(p + "norm.norm.bias", sp + "norm.bias")
            cp(p + "pwconv1.weight", sp + "pwconv1.weight")
            cp(p + "pwconv1.bias", sp + "pwconv1.bias")
            cp(p + "pwconv2.weight", sp + "pwconv2.weight")
            cp(p + "pwconv2.bias", sp + "pwconv2.bias")
            cp(p + "gamma", sp + "gamma")

        for i in range(4):
            p = f"{prefix}text_encoder.attn_encoder."
            sp_attn = f"{enc}attn_layers.{i}."

            cp(p + f"attn_layers.{i}.conv_q.weight", sp_attn + "conv_q.weight")
            cp(p + f"attn_layers.{i}.conv_q.bias", sp_attn + "conv_q.bias")
            cp(p + f"attn_layers.{i}.conv_k.weight", sp_attn + "conv_k.weight")
            cp(p + f"attn_layers.{i}.conv_k.bias", sp_attn + "conv_k.bias")
            cp(p + f"attn_layers.{i}.conv_v.weight", sp_attn + "conv_v.weight")
            cp(p + f"attn_layers.{i}.conv_v.bias", sp_attn + "conv_v.bias")
            cp(p + f"attn_layers.{i}.conv_o.weight", sp_attn + "conv_o.weight")
            cp(p + f"attn_layers.{i}.conv_o.bias", sp_attn + "conv_o.bias")
            cp(p + f"attn_layers.{i}.emb_rel_k", sp_attn + "emb_rel_k")
            cp(p + f"attn_layers.{i}.emb_rel_v", sp_attn + "emb_rel_v")

            cp(p + f"norm_layers_1.{i}.norm.weight", f"{enc}norm_layers_1.{i}.weight")
            cp(p + f"norm_layers_1.{i}.norm.bias", f"{enc}norm_layers_1.{i}.bias")
            cp(
                p + f"ffn_layers.{i}.conv_1.weight",
                f"{enc}ffn_layers.{i}.conv_1.weight",
            )
            cp(p + f"ffn_layers.{i}.conv_1.bias", f"{enc}ffn_layers.{i}.conv_1.bias")
            cp(
                p + f"ffn_layers.{i}.conv_2.weight",
                f"{enc}ffn_layers.{i}.conv_2.weight",
            )
            cp(p + f"ffn_layers.{i}.conv_2.bias", f"{enc}ffn_layers.{i}.conv_2.bias")
            cp(p + f"norm_layers_2.{i}.norm.weight", f"{enc}norm_layers_2.{i}.weight")
            cp(p + f"norm_layers_2.{i}.norm.bias", f"{enc}norm_layers_2.{i}.bias")

        # ---- speech_prompted_text_encoder -----------------------------------
        # ONNX MatMul: y = x @ W  →  PyTorch Linear: y = x @ W_pt.T
        # so W_pt = W.T  →  load transposed
        spe = "speech_prompted_text_encoder."

        for i, (wq, wv, wo, attn_name) in enumerate(
            [
                (
                    "onnx::MatMul_3678",
                    "onnx::MatMul_3680",
                    "onnx::MatMul_3681",
                    "attention1",
                ),
                (
                    "onnx::MatMul_3682",
                    "onnx::MatMul_3684",
                    "onnx::MatMul_3685",
                    "attention2",
                ),
            ]
        ):
            a = f"{spe}{attn_name}."
            cp(wq, a + "W_query.weight", lambda x: x.T)
            cp(
                f"tts.ttl.speech_prompted_text_encoder.{attn_name}.W_query.linear.bias",
                a + "W_query.bias",
            )

            cp(wv, a + "W_value.weight", lambda x: x.T)
            cp(
                f"tts.ttl.speech_prompted_text_encoder.{attn_name}.W_value.linear.bias",
                a + "W_value.bias",
            )

            cp(wo, a + "out_fc.weight", lambda x: x.T)
            cp(
                f"tts.ttl.speech_prompted_text_encoder.{attn_name}.out_fc.linear.bias",
                a + "out_fc.bias",
            )

            # Key prototypes: ONNX stores post-tanh values; recover pre-tanh via atanh
            cp(
                f"/speech_prompted_text_encoder/{attn_name}/tanh/Tanh_output_0",
                a + "key",
                lambda x: torch.atanh(x.clamp(-1 + 1e-8, 1 - 1e-8)),
            )

        cp("tts.ttl.speech_prompted_text_encoder.norm.norm.weight", spe + "norm.weight")
        cp("tts.ttl.speech_prompted_text_encoder.norm.norm.bias", spe + "norm.bias")

        te.load_state_dict(sd, strict=True)
        if not training:
            te.eval()
        return te

    def save(self: TTLTextEncoder, path: str) -> None:
        torch.save(self, path)

    @staticmethod
    def load(path: str, map_location: str = "cpu") -> "TTLTextEncoder":
        return torch.load(path, weights_only=False, map_location=map_location)
