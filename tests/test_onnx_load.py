import torch
from supertonic_tts.models.speech_generator import SpeechGenerator
from pathlib import Path


def test_loading():
    config_path = "assets/onnx/tts.json"
    onnx_dir = "assets/onnx"

    print(f"Loading model from config: {config_path}")
    model = SpeechGenerator.from_config(config_path)

    print(f"Loading weights from ONNX dir: {onnx_dir}")
    model.load_from_onnx(onnx_dir)

    print("Success!")

    # Check VectorField block 3 (should have theta/increments)
    print("\nVerifying VectorField block 3 (Text Conditioning):")
    sd_vf = model.lat_encoder.state_dict()
    attn3_keys = [k for k in sd_vf.keys() if "vector_field.main_blocks.3.attn" in k]
    for k in sorted(attn3_keys):
        print(f"  {k}: {sd_vf[k].shape}")

    # Check DurationPredictor
    print("\nVerifying DurationPredictor state dict keys (looking for unloaded ones):")
    sd_dp = model.dur_predictor.state_dict()
    # In onnx_loader we print how many were loaded, but we don't know which ones failed here easily
    # unless we add more logging to onnx_loader or check values.
    # For now let's just list the keys to see if anything looks obviously wrong naming-wise.
    dp_keys = sorted(sd_dp.keys())
    print(f"Total DP keys: {len(dp_keys)}")
    # Print a few to check naming
    for k in dp_keys[:10]:
        print(f"  {k}")


if __name__ == "__main__":
    test_loading()
