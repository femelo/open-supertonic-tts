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

    # Map Linear layer weights that were exported as onnx::MatMul
    # This is a heuristic based on observed patterns in the vector estimator
    matmul_map = {}
    if "vector_estimator" in str(onnx_path):
        # Specific mappings for VectorFieldEstimator based on inspection
        matmul_map = {
            "time_encoder.mlp.0.linear.weight": "onnx::MatMul_3102",  # Example from previous log
            "time_encoder.mlp.2.linear.weight": "onnx::MatMul_3103",
            "main_blocks.3.W_query.linear.weight": "onnx::MatMul_3101",
            "main_blocks.3.W_key.linear.weight": "onnx::MatMul_3102",  # reused? no, check logs
            "main_blocks.3.W_value.linear.weight": "onnx::MatMul_3103",
            "main_blocks.3.out_fc.linear.weight": "onnx::MatMul_3110",
        }
        # Generic MatMul search if direct mapping is too hard
        matmuls = [
            i.name for i in onnx_model.graph.initializer if "onnx::MatMul" in i.name
        ]
        matmuls.sort()  # Ensure consistent order

    state_dict = model.state_dict()
    loaded_keys = []

    # For MatMul mapping in VectorField, we'll try a positional matching for Linear weights
    vf_linear_weights = [
        k
        for k in state_dict.keys()
        if k.endswith(".linear.weight") or k.endswith(".net.weight")
    ]
    matmul_inits = [
        i.name for i in onnx_model.graph.initializer if "onnx::MatMul" in i.name
    ]
    # Filter out small ones that might be something else
    matmul_inits = [m for m in matmul_inits if initializers[m].ndim == 2]
    matmul_inits.sort()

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

        if onnx_name in initializers:
            weight = initializers[onnx_name]
        elif name in matmul_map:
            weight = initializers[matmul_map[name]]
        else:
            # Positional fallback for MatMul nodes in VectorField
            if "vector_field" in prefix and (
                ".linear.weight" in name or ".net.weight" in name
            ):
                try:
                    idx = vf_linear_weights.index(name)
                    if idx < len(matmul_inits):
                        weight = initializers[matmul_inits[idx]]
                    else:
                        continue
                except ValueError:
                    continue
            else:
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
            model.lat_encoder, onnx_dir / "text_encoder.onnx", prefix=prefix
        )
        load_onnx_weights(
            model.lat_encoder, onnx_dir / "vector_estimator.onnx", prefix=prefix
        )

    # Duration Predictor
    if hasattr(model, "dur_predictor"):
        load_onnx_weights(
            model.dur_predictor, onnx_dir / "duration_predictor.onnx", prefix="tts.dp."
        )
