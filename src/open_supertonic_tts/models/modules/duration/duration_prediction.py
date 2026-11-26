from __future__ import annotations
import os
import torch
from torch import nn
import numpy as np
from typing import Any

import onnx
from open_supertonic_tts.models.modules.duration.encoders import (
    DPStyleEncoder,
    DPTextEncoder,
)

# ---------------------------------------------------------------------------
# Duration Predictor
# ---------------------------------------------------------------------------


class DurationPredictor(nn.Module):
    def __init__(
        self: DurationPredictor,
        txt_vocab_size: int = 163,
        txt_hidden_dim: int = 64,
        txt_interm_dim: int = 256,
        txt_attn_layers: int = 2,
        txt_attn_heads: int = 2,
        txt_window_size: int = 4,
        txt_cn_layers: int = 6,
        stl_embed_dim: int = 128,  # Output dim of DPReferenceEncoder (8 * 16)
        utt_embed_dim: int = 64,  # Output dim of DPTextEncoder
        out_hidden_dim: int = 128,  # Hidden dim of output head
    ) -> None:
        super().__init__()
        self.sentence_encoder = DPTextEncoder(
            vocab_size=txt_vocab_size,
            embed_dim=txt_hidden_dim,
            ffnet_dim=txt_interm_dim,
            n_cn_layers=txt_cn_layers,
            n_attn_layers=txt_attn_layers,
            n_heads=txt_attn_heads,
            window_size=txt_window_size,
        )
        # MLP head
        self.layers = nn.ModuleList(
            [
                nn.Linear(stl_embed_dim + utt_embed_dim, out_hidden_dim),
                nn.Linear(out_hidden_dim, 1),
            ]
        )
        self.activation = nn.PReLU(num_parameters=1)

    def forward(
        self: DurationPredictor,
        txt_ids: torch.Tensor,  # (B, T)
        stl_emb: torch.Tensor,  # (B, T_stl, D)
        txt_msk: torch.Tensor | None,  # (B, 1, T)
    ) -> torch.Tensor:
        """
        txt_ids:  (B, T)     int64
        stl_emb:  (B, 8, 16) float32
        txt_msk:  (B, 1, T)  float32

        returns duration: (B,) float32
        """
        B = txt_ids.shape[0]

        utt_emb = self.sentence_encoder(txt_ids, txt_msk=txt_msk)  # (B, D_utt)
        stl_emb = stl_emb.reshape(B, -1)  # (B, T_stl * D) = (B, D_stl)

        x = torch.cat([utt_emb, stl_emb], dim=1)  # (B, D_stl + D_utt) = (B, 192)
        x = self.layers[0](x)  # (B, H) = (B, 128)
        x = self.activation(x)
        x = self.layers[1](x)  # (B, 1)
        x = torch.exp(x)
        return x.squeeze(1)  # (B,)

    @staticmethod
    def load_from_onnx(onnx_path: str, training: bool = False) -> DurationPredictor:
        """Load a DurationPredictor with weights extracted from the ONNX model."""
        model = onnx.load(onnx_path)
        w = {
            init.name: torch.from_numpy(np.array(onnx.numpy_helper.to_array(init)))
            for init in model.graph.initializer
        }

        dp = DurationPredictor()
        sd = dp.state_dict()

        def cp(onnx_key: str, pt_key: str, transform: Any = None) -> None:
            val = w[onnx_key]
            if transform is not None:
                val = transform(val)
            sd[pt_key] = val

        prefix = "tts.dp."

        # ---- sentence encoder ------------------------------------------------
        se = "sentence_encoder."
        cp(
            prefix + "sentence_encoder.text_embedder.char_embedder.weight",
            se + "char_embedder.weight",
        )
        cp(prefix + "sentence_encoder.sentence_token", se + "sentence_token")

        # ConvNext blocks
        for i in range(6):
            p = f"{prefix}sentence_encoder.convnext.convnext.{i}."
            sp = f"{se}convnext.{i}."
            cp(p + "dwconv.weight", sp + "dwconv.weight")
            cp(p + "dwconv.bias", sp + "dwconv.bias")
            cp(p + "norm.norm.weight", sp + "norm.weight")
            cp(p + "norm.norm.bias", sp + "norm.bias")
            cp(p + "pwconv1.weight", sp + "pwconv1.weight")
            cp(p + "pwconv1.bias", sp + "pwconv1.bias")
            cp(p + "pwconv2.weight", sp + "pwconv2.weight")
            cp(p + "pwconv2.bias", sp + "pwconv2.bias")
            cp(p + "gamma", sp + "gamma")

        # Attention encoder
        for i in range(2):
            p = f"{prefix}sentence_encoder.attn_encoder."
            sp = f"{se}attn_layers.{i}."

            cp(p + f"attn_layers.{i}.conv_q.weight", sp + "conv_q.weight")
            cp(p + f"attn_layers.{i}.conv_q.bias", sp + "conv_q.bias")
            cp(p + f"attn_layers.{i}.conv_k.weight", sp + "conv_k.weight")
            cp(p + f"attn_layers.{i}.conv_k.bias", sp + "conv_k.bias")
            cp(p + f"attn_layers.{i}.conv_v.weight", sp + "conv_v.weight")
            cp(p + f"attn_layers.{i}.conv_v.bias", sp + "conv_v.bias")
            cp(p + f"attn_layers.{i}.conv_o.weight", sp + "conv_o.weight")
            cp(p + f"attn_layers.{i}.conv_o.bias", sp + "conv_o.bias")
            cp(p + f"attn_layers.{i}.emb_rel_k", sp + "emb_rel_k")
            cp(p + f"attn_layers.{i}.emb_rel_v", sp + "emb_rel_v")

            cp(p + f"norm_layers_1.{i}.norm.weight", f"{se}norm_layers_1.{i}.weight")
            cp(p + f"norm_layers_1.{i}.norm.bias", f"{se}norm_layers_1.{i}.bias")
            cp(p + f"ffn_layers.{i}.conv_1.weight", f"{se}ffn_layers.{i}.conv_1.weight")
            cp(p + f"ffn_layers.{i}.conv_1.bias", f"{se}ffn_layers.{i}.conv_1.bias")
            cp(p + f"ffn_layers.{i}.conv_2.weight", f"{se}ffn_layers.{i}.conv_2.weight")
            cp(p + f"ffn_layers.{i}.conv_2.bias", f"{se}ffn_layers.{i}.conv_2.bias")
            cp(p + f"norm_layers_2.{i}.norm.weight", f"{se}norm_layers_2.{i}.weight")
            cp(p + f"norm_layers_2.{i}.norm.bias", f"{se}norm_layers_2.{i}.bias")

        cp(prefix + "sentence_encoder.proj_out.net.weight", se + "proj_out.weight")

        # ---- predictor -------------------------------------------------------
        # Linear weights in ONNX are stored transposed relative to PyTorch nn.Linear
        cp(prefix + "predictor.layers.0.weight", "layers.0.weight")
        cp(prefix + "predictor.layers.0.bias", "layers.0.bias")
        cp(prefix + "predictor.layers.1.weight", "layers.1.weight")
        cp(prefix + "predictor.layers.1.bias", "layers.1.bias")
        cp(prefix + "predictor.activation.weight", "activation.weight")

        dp.load_state_dict(sd, strict=True)
        if not training:
            dp.eval()
        return dp

    def save(self: DurationPredictor, path: str) -> None:
        torch.save(self, path)

    @staticmethod
    def load(path: str, map_location: str = "cpu") -> "DurationPredictor":
        return torch.load(path, weights_only=False, map_location=map_location)


class DurationPredictorWrapper(nn.Module):
    DP_ONNX_FILE: str = "duration_predictor.onnx"

    def __init__(
        self: DurationPredictorWrapper,
        stl_enc_input_dim: int = 144,
        stl_enc_embed_dim: int = 64,
        stl_enc_ffnet_dim: int = 256,
        stl_enc_n_style: int = 8,
        stl_enc_dim: int = 16,
        stl_enc_cn_layers: int = 4,
        stl_enc_cn_scale: float | None = None,
        dur_prd_txt_vocab_size: int = 163,
        dur_prd_txt_hidden_dim: int = 64,
        dur_prd_txt_interm_dim: int = 256,
        dur_prd_attn_layers: int = 2,
        dur_prd_attn_heads: int = 2,
        dur_prd_window_size: int = 4,
        dur_prd_cn_layers: int = 6,
        dur_prd_stl_emb_dim: int = 128,  # Output dim of DPReferenceEncoder (8 * 16)
        dur_prd_utt_emb_dim: int = 64,  # Output dim of DPTextEncoder
        dur_prd_out_hidden_dim: int = 128,  # Hidden dim of output head
    ) -> None:
        super().__init__()
        self.style_encoder = DPStyleEncoder(
            input_dim=stl_enc_input_dim,
            embed_dim=stl_enc_embed_dim,
            ffnet_dim=stl_enc_ffnet_dim,
            n_style=stl_enc_n_style,
            stl_dim=stl_enc_dim,
            n_cn_layers=stl_enc_cn_layers,
            cn_scale=stl_enc_cn_scale,
        )
        self.duration_predictor = DurationPredictor(
            txt_vocab_size=dur_prd_txt_vocab_size,
            txt_hidden_dim=dur_prd_txt_hidden_dim,
            txt_interm_dim=dur_prd_txt_interm_dim,
            txt_attn_layers=dur_prd_attn_layers,
            txt_attn_heads=dur_prd_attn_heads,
            txt_window_size=dur_prd_window_size,
            txt_cn_layers=dur_prd_cn_layers,
            stl_embed_dim=dur_prd_stl_emb_dim,  # Output dim of DPReferenceEncoder (8 * 16)
            utt_embed_dim=dur_prd_utt_emb_dim,  # Output dim of DPTextEncoder
            out_hidden_dim=dur_prd_out_hidden_dim,  # Hidden dim of output head
        )

    def load_from_onnx(
        self: DurationPredictorWrapper,
        onnx_dir: str,
        training: bool = False,
    ) -> None:
        try:
            self.duration_predictor = DurationPredictor.load_from_onnx(
                os.path.join(onnx_dir, self.DP_ONNX_FILE),
                training=training,
            )
        except Exception as e:
            raise IOError(f"Could not load duration predictor: {e}")

    def load_from_pt(
        self: DurationPredictorWrapper,
        pt_dir: str,
        training: bool = False,
    ) -> None:
        self.duration_predictor = DurationPredictor.load(
            os.path.join(pt_dir, "duration_predictor.pt")
        )
        if not training:
            self.duration_predictor.eval()

    def forward(
        self: DurationPredictorWrapper,
        txt_ids: torch.Tensor,
        lat_emb: torch.Tensor,
        txt_msk: torch.Tensor | None = None,
        lat_msk: torch.Tensor | None = None,
    ) -> torch.Tensor:
        stl_emb = self.style_encoder(lat_emb, lat_msk)
        return self.predict(txt_ids, stl_emb, txt_msk)

    def predict(
        self: DurationPredictorWrapper,
        txt_ids: torch.Tensor,
        stl_emb: torch.Tensor,
        txt_msk: torch.Tensor | None = None,
    ) -> torch.Tensor:
        duration = self.duration_predictor(txt_ids, stl_emb, txt_msk)
        return duration

    def save(self: DurationPredictorWrapper, path: str) -> None:
        torch.save(self, path)

    @staticmethod
    def load(path: str, map_location: str = "cpu") -> "DurationPredictorWrapper":
        return torch.load(path, weights_only=False, map_location=map_location)
