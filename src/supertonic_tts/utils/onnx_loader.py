from __future__ import annotations
import torch
import torch.nn as nn
import onnx
from onnx import numpy_helper
from pathlib import Path
from itertools import permutations


def load_onnx_weights(
    model: nn.Module,
    onnx_path: str | Path,
    prefix: str = "",
    filter_prefix: str | None = None,
) -> None:
    """Loads weights from an ONNX file into a PyTorch model.

    Args:
        model: The PyTorch model to load weights into.
        onnx_path: Path to the .onnx file.
        prefix: Optional prefix to prepend to PyTorch names to match ONNX.
        filter_prefix: Optional prefix to filter PyTorch keys that should be considered for this file.
    """
    onnx_model = onnx.load(str(onnx_path))
    initializers = {
        i.name: numpy_helper.to_array(i) for i in onnx_model.graph.initializer
    }

    # Map weight names from node names for anonymous weights
    node_weight_map = {}
    for node in onnx_model.graph.node:
        if node.op_type in ["MatMul", "Conv"]:
            # node.name is often /path/to/layer/MatMul
            # node.input[1] is the weight name (often onnx::MatMul_xxxx)
            weight_name = node.input[1]
            if weight_name in initializers:
                # Clean node name to match PyTorch style
                clean_node_name = node.name.replace("/", ".").strip(".")
                # Remove common suffixes to match state_dict keys
                for suffix in ["MatMul", "Conv", "linear"]:
                    if clean_node_name.endswith(f".{suffix}"):
                        clean_node_name = clean_node_name[: -(len(suffix) + 1)]

                node_weight_map[clean_node_name] = weight_name

    state_dict = model.state_dict()
    loaded_keys = []

    for name, param in state_dict.items():
        if filter_prefix and not name.startswith(filter_prefix):
            continue

        # Direct mapping
        onnx_name = f"{prefix}{name}"

        # Handle naming variants: 'attn' vs 'attention', 'estimator' vs 'predictor'
        def get_possible_names(n):
            # Replace variants iteratively to catch combinations
            current_names = [n]

            variants = [
                (".attn.", ".attention."),
                (".attention.", ".attn."),
                (".estimator.", ".predictor."),
                (".predictor.", ".estimator."),
            ]

            for old, new in variants:
                next_names = []
                for name_variant in current_names:
                    if old in name_variant:
                        next_names.append(name_variant.replace(old, new))
                current_names.extend(next_names)

            # Remove duplicates
            current_names = list(set(current_names))

            # Add norm layer wrapper fixes for each name
            final_names = []
            for name_variant in current_names:
                final_names.append(name_variant)
                # Fix for LayerNormWrapper: PyTorch has .norm.norm.weight, ONNX might have .norm.weight
                if ".norm.norm." in name_variant:
                    final_names.append(name_variant.replace(".norm.norm.", ".norm."))
                # Reverse fix just in case
                elif ".norm." in name_variant:
                    final_names.append(name_variant.replace(".norm.", ".norm.norm."))
            return final_names

        possible_onnx_names = get_possible_names(onnx_name)

        weight = None
        for n in possible_onnx_names:
            if n in initializers:
                weight = initializers[n]
                onnx_name = n
                break

        if weight is None:
            # Try matching via node names
            search_names = []
            # Base name variants for node matching
            variants_to_check = [onnx_name]
            if ".attn." in onnx_name:
                variants_to_check.append(onnx_name.replace(".attn.", ".attention."))
            if ".attention." in onnx_name:
                variants_to_check.append(onnx_name.replace(".attention.", ".attn."))
            if ".estimator." in onnx_name:
                variants_to_check.append(
                    onnx_name.replace(".estimator.", ".predictor.")
                )
            if ".predictor." in onnx_name:
                variants_to_check.append(
                    onnx_name.replace(".predictor.", ".estimator.")
                )

            for v in list(set(variants_to_check)):
                s = v
                if s.endswith(".weight"):
                    s = s[:-7]
                if s.endswith(".net"):
                    s = s[:-4]
                search_names.append(s)

            for s in search_names:
                if s in node_weight_map:
                    weight = initializers[node_weight_map[s]]
                    break
                else:
                    # Try fallback prefixes
                    for p in ["", "tts.ttl.", "tts.dp.", "tts.ae.decoder."]:
                        s_strip = s
                        if s_strip.startswith(p):
                            s_strip = s_strip[len(p) :]
                        if s_strip in node_weight_map:
                            weight = initializers[node_weight_map[s_strip]]
                            break
                        # Also try with the full path from ONNX
                        s_alt = s_strip.replace(".", "/")
                        for k, v_name in node_weight_map.items():
                            k_alt = k.replace(".", "/")
                            if s_alt in k_alt:
                                weight = initializers[v_name]
                                break
                        if weight is not None:
                            break
                if weight is not None:
                    break

        if weight is None:
            continue

        # Handle dimension mismatches
        if weight.shape != param.shape:
            while weight.ndim > param.ndim and (
                weight.shape[0] == 1 or weight.shape[-1] == 1
            ):
                weight = weight.squeeze()

            if weight.ndim < param.ndim:
                if ("emb_rel" in onnx_name or "theta" in onnx_name) and param.ndim == 3:
                    weight = weight[None, ...]
                else:
                    for _ in range(param.ndim - weight.ndim):
                        weight = weight[None, ...]

            if weight.ndim == 3 and weight.shape[2] == 1 and param.ndim == 2:
                weight = weight.squeeze(2)
            elif weight.ndim == 4 and weight.shape[2] == 1 and weight.shape[3] == 1:
                weight = weight.squeeze(3).squeeze(2)

            if weight.T.shape == param.shape:
                weight = weight.T

        if weight.shape == param.shape:
            param.copy_(torch.from_numpy(weight))
            loaded_keys.append(name)
        else:
            if len(weight.shape) == len(param.shape):
                for p in permutations(range(len(weight.shape))):
                    if p == weight.shape:
                        param.copy_(torch.from_numpy(weight.transpose(*p)))
                        break
                loaded_keys.append(name)
            elif weight.ndim >= 2 and weight.T.shape == param.shape:
                param.copy_(torch.from_numpy(weight.T))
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
        # Load TextEncoder weights from text_encoder.onnx
        load_onnx_weights(
            model.lat_encoder,  # type: ignore
            onnx_dir / "text_encoder.onnx",
            prefix=prefix,
            filter_prefix="text_encoder.",
        )
        # Load SpeechPromptedTextEncoder weights from text_encoder.onnx
        load_onnx_weights(
            model.lat_encoder,  # type: ignore
            onnx_dir / "text_encoder.onnx",
            prefix=prefix,
            filter_prefix="speech_prompted_text_encoder.",
        )
        # Load VectorFieldEstimator weights from vector_estimator.onnx
        load_onnx_weights(
            model.lat_encoder,  # type: ignore
            onnx_dir / "vector_estimator.onnx",
            prefix=prefix,
            filter_prefix="vector_field.",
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
    model: nn.Module,
    onnx_dir: str | Path,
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
