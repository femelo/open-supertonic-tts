
import torch
from supertonic_tts.models.modules.components import RelativeMultiHeadAttention

def test_relative_attention():
    dim = 64
    n_heads = 4
    window_size = 4
    attn = RelativeMultiHeadAttention(dim=dim, n_heads=n_heads, window_size=window_size)
    attn.eval()

    B, T, C = 2, 10, 64
    x = torch.randn(B, T, C)
    mask = torch.ones(B, T)
    mask[0, 8:] = 0.0  # Padding for first item

    # Test forward pass
    out = attn(x, key_padding_mask=mask)
    print(f"Output shape: {out.shape}")
    assert out.shape == (B, T, C)
    
    # Check if padding is handled (last positions of first item should be different if masked vs not)
    out_no_mask = attn(x)
    diff = (out[0, 8:] - out_no_mask[0, 8:]).abs().sum()
    print(f"Mask difference: {diff.item()}")
    
    print("Success!")

if __name__ == "__main__":
    test_relative_attention()
