"""
AR.I.S — Rotary Positional Embeddings (RoPE)
Purpose:
  Encodes relative token positions by rotating Query and Key vectors in complex space.
  Enables extrapolation to longer context windows and seamless incremental decoding with KV Caches.
"""

from __future__ import annotations
from typing import Tuple
import torch
import torch.nn as nn


class ArisRotaryEmbedding(nn.Module):
    """
    Precomputes and applies rotary position embeddings (Su et al., 2021).
    """

    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        if dim <= 0 or (dim % 2) != 0:
            raise ValueError(f"RoPE dim must be a positive even integer, got {dim}")
        if max_seq_len <= 0:
            raise ValueError(f"RoPE max_seq_len must be positive, got {max_seq_len}")
        if base <= 0:
            raise ValueError(f"RoPE base must be positive, got {base}")
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Inverse frequency: 1.0 / (base ** (2i / dim))
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Precompute cosine and sine tables for max_seq_len
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)  # (max_seq_len, dim // 2)
        emb = torch.cat((freqs, freqs), dim=-1) # (max_seq_len, dim)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def _extend_cache(self, required_len: int, device: torch.device):
        """Dynamically extends the cosine/sine precomputed cache while keeping buffers registered."""
        new_max = max(required_len, self.max_seq_len * 2)
        t = torch.arange(new_max, dtype=torch.float32, device=device)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
        self.max_seq_len = new_max

    def forward(
        self,
        seq_len: int,
        offset: int = 0,
        position_ids: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns cos and sin for [offset : offset + seq_len] or explicit position_ids."""
        if position_ids is not None:
            if position_ids.numel() == 0:
                empty_shape = (*position_ids.shape, self.dim)
                empty = self.cos_cached.new_empty(empty_shape)
                return empty, empty
            if bool((position_ids < 0).any().item()):
                raise ValueError("RoPE position_ids must be non-negative")
            required = int(position_ids.max().item()) + 1
            if required > self.max_seq_len:
                self._extend_cache(required, self.inv_freq.device)
            pos = position_ids.to(self.cos_cached.device)
            return self.cos_cached[pos], self.sin_cached[pos]

        if offset < 0 or seq_len < 0:
            raise ValueError(f"RoPE offset ({offset}) and seq_len ({seq_len}) must be non-negative")
        required = offset + seq_len
        if required > self.max_seq_len:
            self._extend_cache(required, self.inv_freq.device)
        cos = self.cos_cached[offset : offset + seq_len]
        sin = self.sin_cached[offset : offset + seq_len]
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dimensions of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Applies Rotary Position Embedding to Query and Key tensors.
    q: (Batch, Heads, SeqLen, HeadDim)
    k: (Batch, KVHeads, SeqLen, HeadDim)
    cos, sin: (SeqLen, HeadDim) or (Batch, SeqLen, HeadDim)
    """
    if cos.shape != sin.shape:
        raise ValueError(f"RoPE cos and sin shapes must match, got {tuple(cos.shape)} vs {tuple(sin.shape)}")
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    elif cos.dim() == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    else:
        raise ValueError(f"Expected cos/sin with 2 or 3 dims, got {cos.dim()}")
    if cos.shape[-1] != q.shape[-1] or cos.shape[-1] != k.shape[-1]:
        raise ValueError(
            f"RoPE head_dim mismatch: cos/sin={cos.shape[-1]}, q={q.shape[-1]}, k={k.shape[-1]}"
        )
    if (q.shape[-1] % 2) != 0:
        raise ValueError(f"RoPE requires even head_dim, got {q.shape[-1]}")
    if cos.shape[-2] != q.shape[-2] or cos.shape[-2] != k.shape[-2]:
        raise ValueError(
            f"RoPE seq_len mismatch: cos/sin={cos.shape[-2]}, q={q.shape[-2]}, k={k.shape[-2]}"
        )

    # Mixed-precision safety: the cos/sin tables are float32, while under CUDA AMP q and k
    # arrive as bfloat16/float16. Multiplying them directly would silently promote q and k
    # to float32 while v stays in half precision, which makes scaled_dot_product_attention
    # fail with a dtype mismatch (or lose its fused kernels). We therefore rotate in float32
    # for positional accuracy and cast the result back to each input's own dtype.
    q_dtype, k_dtype = q.dtype, k.dtype
    cos = cos.to(torch.float32)
    sin = sin.to(torch.float32)
    q32 = q.to(torch.float32)
    k32 = k.to(torch.float32)
    q_embed = (q32 * cos) + (_rotate_half(q32) * sin)
    k_embed = (k32 * cos) + (_rotate_half(k32) * sin)
    return q_embed.to(q_dtype), k_embed.to(k_dtype)

