from __future__ import annotations
import torch
import torch.nn as nn
import onnx
from onnx import numpy_helper
from pathlib import Path


def load_onnx_weights(
    model: nn.Module, onnx_path: str | Path, prefix: str = ""
) -> None:
    """Loads weights from an ONNX file into a PyTorch model.

    Args:
        model: The PyTorch model to load weights into.
        onnx_path: Path to the .onnx file.
        prefix: Optional prefix to prepend to PyTorch names to match ONNX.
    """
    onnx_model = onnx.load(str(onnx_path))
    initializers = {
        i.name: numpy_helper.to_array(i) for i in onnx_model.graph.initializer
    }

    state_dict = model.state_dict()
    loaded_keys = []

    # Generic MatMul search for anonymous weights
    matmul_inits = [
        i.name for i in onnx_model.graph.initializer if "onnx::MatMul" in i.name
    ]
    matmul_inits.sort()

    # Collect all linear/conv weights that might be mapped to MatMuls
    target_weights = [
        k
        for k in state_dict.keys()
        if any(
            x in k
            for x in [
                ".linear.weight",
                ".net.weight",
                ".W_query.linear.weight",
                ".W_key.linear.weight",
                ".W_value.linear.weight",
                ".out_fc.linear.weight",
            ]
        )
    ]
    target_weights.sort()

    for name, param in state_dict.items():
        # Direct mapping
        onnx_name = f"{prefix}{name}"

        # Norm layer wrapper fix
        if onnx_name not in initializers:
            if ".norm.weight" in onnx_name:
                alt = onnx_name.replace(".norm.weight", ".norm.norm.weight")
                if alt in initializers:
                    onnx_name = alt
            elif ".norm.bias" in onnx_name:
                alt = onnx_name.replace(".norm.bias", ".norm.norm.bias")
                if alt in initializers:
                    onnx_name = alt

        weight = None
        if onnx_name in initializers:
            weight = initializers[onnx_name]
        elif name in target_weights:
            # Positional fallback for anonymous MatMul nodes
            try:
                idx = target_weights.index(name)
                if idx < len(matmul_inits):
                    weight = initializers[matmul_inits[idx]]
            except ValueError:
                pass

        if weight is None:
            continue

        # Handle dimension mismatches
        if weight.shape != param.shape:
            while weight.ndim > param.ndim and (
                weight.shape[0] == 1 or weight.shape[-1] == 1
            ):
                weight = weight.squeeze()

            if weight.ndim < param.ndim:
                if "emb_rel" in onnx_name and param.ndim == 3:
                    weight = weight[None, ...]
                else:
                    for _ in range(param.ndim - weight.ndim):
                        weight = weight[None, ...]

            if weight.ndim == 3 and weight.shape[2] == 1:
                weight = weight.squeeze(2)
            elif weight.ndim == 4 and weight.shape[2] == 1 and weight.shape[3] == 1:
                weight = weight.squeeze(3).squeeze(2)

            if weight.T.shape == param.shape:
                weight = weight.T

        if weight.shape == param.shape:
            param.copy_(torch.from_numpy(weight))
            loaded_keys.append(name)
        else:
            print(
                f"Shape mismatch for {name} ({onnx_name}): ONNX {weight.shape} vs PyTorch {param.shape}"
            )

    print(
        f"Loaded {len(loaded_keys)} / {len(state_dict)} parameters from {Path(onnx_path).name}"
    )


def load_speech_generator_from_onnx(
    model: nn.Module, onnx_dir: str | Path, prefix: str = "tts.ttl."
) -> None:
    """Specialized loader for SpeechGenerator using multiple ONNX files."""
    onnx_dir = Path(onnx_dir)

    # TTL Components
    if hasattr(model, "lat_encoder"):
        load_onnx_weights(
            model.lat_encoder,  # type: ignore
            onnx_dir / "text_encoder.onnx",
            prefix=prefix,
        )
        load_onnx_weights(
            model.lat_encoder,  # type: ignore
            onnx_dir / "vector_estimator.onnx",
            prefix=prefix,
        )

    # Duration Predictor
    if hasattr(model, "dur_predictor"):
        load_onnx_weights(
            model.dur_predictor,  # type: ignore
            onnx_dir / "duration_predictor.onnx",
            prefix="tts.dp.",
        )

    # Vocoder / SpeechDecoder
    if hasattr(model, "vocoder"):
        load_onnx_weights(
            model.vocoder,  # type: ignore
            onnx_dir / "vocoder.onnx",
            prefix="tts.ae.decoder.",
        )


def load_speech_decoder_from_onnx(
    model: nn.Module, onnx_dir: str | Path,
) -> None:
    """Specialized loader for SpeechDecoder using an ONNX file."""
    onnx_dir = Path(onnx_dir)

    # Vocoder / SpeechDecoder
    if hasattr(model, "vocoder"):
        load_onnx_weights(
            model.vocoder,  # type: ignore
            onnx_dir / "vocoder.onnx",
            prefix="tts.ae.decoder.",
        )
