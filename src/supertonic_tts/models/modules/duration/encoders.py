from __future__ import annotations
import torch
from torch import nn
from supertonic_tts.models.modules.components import ConvNeXtBlock, CrossAttentionBlock
from supertonic_tts.models.modules.text_embedder import TextEmbedder


class DPReferenceEncoder(nn.Module):
    def __init__(
        self: DPReferenceEncoder,
        input_dim: int = 144,
        hidden_dim: int = 64,
        intermediate_dim: int = 256,
        attn_dim: int = 16,
        n_cn_layers: int = 4,
        cn_scale_init_value: float | None = None,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, hidden_dim)
        cn_scale_init_value = cn_scale_init_value or 1 / n_cn_layers
        self.cn_layers = nn.ModuleList(
            [
                ConvNeXtBlock(
                    dim=hidden_dim,
                    intermediate_dim=intermediate_dim,
                    scale_init_value=cn_scale_init_value,
                    kernel_size=5,
                )
                for _ in range(n_cn_layers)
            ]
        )
        self.cross_attn1 = CrossAttentionBlock(
            dim=attn_dim, k_dim=hidden_dim, v_dim=hidden_dim, learnable_query_size=8
        )
        self.cross_attn2 = CrossAttentionBlock(
            dim=attn_dim, k_dim=hidden_dim, v_dim=hidden_dim, output_dim=attn_dim
        )

    def forward(self: DPReferenceEncoder, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)

        for conv_block in self.cn_layers:
            x = conv_block(x)

        y, q = self.cross_attn1(k=x, v=x, q=None)  # learnable query
        y, _ = self.cross_attn2(k=x, v=x, q=y + q)  # (B, T_y=8, C_y=16)

        # Stack over channel dimension
        y = torch.cat(torch.split(y, split_size_or_sections=1, dim=1), dim=2).squeeze(
            1
        )  # (B, C=128)

        return y


class DPTextEncoder(nn.Module):
    def __init__(
        self: DPTextEncoder,
        vocab_size: int = 256,
        hidden_dim: int = 64,
        intermediate_dim: int = 256,
        attn_dim: int = 256,
        n_cn_layers: int = 6,
        cn_scale_init_value: float | None = None,
    ) -> None:
        super().__init__()
        self.embedder = TextEmbedder(vocab_size=vocab_size, embed_dim=hidden_dim)
        cn_scale_init_value = cn_scale_init_value or 1 / n_cn_layers
        self.cn_layers = nn.ModuleList(
            [
                ConvNeXtBlock(
                    dim=hidden_dim,
                    intermediate_dim=intermediate_dim,
                    scale_init_value=cn_scale_init_value,
                    kernel_size=5,
                )
                for _ in range(n_cn_layers)
            ]
        )
        self.utt_token = nn.Parameter(torch.randn(hidden_dim))
        self.self_attn = nn.MultiheadAttention(
            attn_dim, num_heads=2, kdim=hidden_dim, vdim=hidden_dim, batch_first=True
        )
        self.linear = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(
        self: DPTextEncoder,
        txt_seq: torch.Tensor,  # vectorized text (B, T, C)
        text_mask: torch.Tensor | None = None, # (B, 1, T)
    ) -> torch.Tensor:
        x = self.embedder(txt_seq)

        for conv_block in self.cn_layers:
            x = conv_block(x)
        
        if text_mask is not None:
            x = x * text_mask.transpose(1, 2)

        # Append utterance token
        batch_size = x.size(0)
        utt_token_expanded = self.utt_token.reshape(1, 1, -1).expand(batch_size, -1, -1)
        x = torch.cat((utt_token_expanded, x), dim=1)  # (B, T + 1, D)

        if text_mask is not None:
             # attn_mask should be (B, T_q, T_k)
             # q has T+1 tokens (1 utt token + T text tokens)
             # k has T+1 tokens
             # We want to mask the padding tokens in k.
             # text_mask is (B, 1, T). 1 means valid, 0 means pad.
             # attn_mask expects 0 for valid, -inf (or True for bool mask) for pad.
             
             # Create a mask of size (B, T+1) where the first token is always valid
             # Use float mask for compatibility with SDPA or bool mask for MHA
             full_mask = torch.ones((batch_size, x.size(1)), device=x.device)
             full_mask[:, 1:] = text_mask.squeeze(1)
             
             # MHA attn_mask: (B * num_heads, T_q, T_k) or (B, T_q, T_k)
             # If we want to mask keys, we can use key_padding_mask (B, T_k)
             # or attn_mask (B, T_q, T_k). 
             # Let's use key_padding_mask which is simpler.
             # key_padding_mask: (B, T_k). True means masked.
             key_padding_mask = full_mask == 0
        else:
             key_padding_mask = None

        x, _ = self.self_attn(q=x, k=x, v=x, key_padding_mask=key_padding_mask)
        y = self.linear(x[:, 0, :])  # (B, D=64)

        return y
