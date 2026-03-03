from __future__ import annotations
import torch
import torch.nn as nn
import onnx
from onnx import numpy_helper
from pathlib import Path


def load_onnx_weights(model: nn.Module, onnx_path: str | Path, prefix: str = "") -> None:
    """Loads weights from an ONNX file into a PyTorch model.
    
    Args:
        model: The PyTorch model to load weights into.
        onnx_path: Path to the .onnx file.
        prefix: Optional prefix to prepend to PyTorch names to match ONNX.
    """
    onnx_model = onnx.load(str(onnx_path))
    initializers = {i.name: numpy_helper.to_array(i) for i in onnx_model.graph.initializer}
    
    state_dict = model.state_dict()
    loaded_keys = []
    
    for name, param in state_dict.items():
        # Heuristic mapping
        onnx_name = f"{prefix}{name}"
        
        # Common renames
        onnx_name = onnx_name.replace(".embedding.weight", ".char_embedder.weight")
        onnx_name = onnx_name.replace(".embedder.", ".text_embedder.")
        onnx_name = onnx_name.replace(".cn_layers.", ".convnext.convnext.")
        onnx_name = onnx_name.replace(".dl_cn_layers.", ".convnext.convnext.")
        
        # Vector Field specific renames
        onnx_name = onnx_name.replace(".vector_field.", ".main_blocks.")
        
        # Duration Predictor specific renames
        onnx_name = onnx_name.replace("dur_predictor.ref_encoder.", "style_encoder.")
        onnx_name = onnx_name.replace("dur_predictor.utt_encoder.", "sentence_encoder.")
        onnx_name = onnx_name.replace("dur_predictor.estimator.", "predictor.")
        
        # Add prefix to duration predictor components if needed
        if "sentence_encoder" in onnx_name or "style_encoder" in onnx_name or "predictor" in onnx_name:
            if not onnx_name.startswith("tts.dp."):
                onnx_name = "tts.dp." + onnx_name
        
        # Norm layer fix
        if ".norm." in onnx_name and onnx_name in initializers:
            pass # direct match
        elif ".norm.weight" in onnx_name:
            alt_name = onnx_name.replace(".norm.weight", ".norm.norm.weight")
            if alt_name in initializers: onnx_name = alt_name
        elif ".norm.bias" in onnx_name:
            alt_name = onnx_name.replace(".norm.bias", ".norm.norm.bias")
            if alt_name in initializers: onnx_name = alt_name
            
        if onnx_name in initializers:
            weight = initializers[onnx_name]
            
            # Handle dimension mismatches (e.g. gamma parameters often have extra dims in ONNX)
            if weight.shape != param.shape:
                while weight.ndim > param.ndim and (weight.shape[0] == 1 or weight.shape[-1] == 1):
                    weight = weight.squeeze()
                
                # If squeezed too much, unsqueeze back to target rank if needed (but usually squeeze is what we want)
                if weight.ndim < param.ndim:
                    for _ in range(param.ndim - weight.ndim):
                        weight = weight[None, ...]
                
                # Handle Conv1d vs Linear (ONNX often exports Linear as 1x1 Conv)
                if weight.ndim == 3 and weight.shape[2] == 1:
                    weight = weight.squeeze(2)
                elif weight.ndim == 4 and weight.shape[2] == 1 and weight.shape[3] == 1:
                    weight = weight.squeeze(3).squeeze(2)
                
                # Check for transposed Linear weights
                if weight.T.shape == param.shape:
                    weight = weight.T
            
            if weight.shape == param.shape:
                param.copy_(torch.from_numpy(weight))
                loaded_keys.append(name)
            else:
                print(f"Shape mismatch for {name} ({onnx_name}): ONNX {weight.shape} vs PyTorch {param.shape}")
        # else:
        #     print(f"Not found in ONNX: {onnx_name}")
    
    print(f"Loaded {len(loaded_keys)} / {len(state_dict)} parameters from {Path(onnx_path).name}")


def load_speech_generator_from_onnx(
    model: nn.Module, 
    onnx_dir: str | Path, 
    prefix: str = "tts.ttl."
) -> None:
    """Specialized loader for SpeechGenerator using multiple ONNX files."""
    onnx_dir = Path(onnx_dir)
    
    # Text Encoder
    if hasattr(model, 'lat_encoder') and hasattr(model.lat_encoder, 'txt_encoder'):
        load_onnx_weights(
            model.lat_encoder.txt_encoder, 
            onnx_dir / "text_encoder.onnx", 
            prefix="tts.ttl.text_encoder."
        )
    
    # Vector Estimator
    if hasattr(model, 'lat_encoder') and hasattr(model.lat_encoder, 'vf_estimator'):
        load_onnx_weights(
            model.lat_encoder.vf_estimator, 
            onnx_dir / "vector_estimator.onnx", 
            prefix="tts.ttl.vector_field."
        )
        
    # Duration Predictor
    if hasattr(model, 'dur_predictor'):
        load_onnx_weights(
            model.dur_predictor, 
            onnx_dir / "duration_predictor.onnx", 
            prefix=""
        )
