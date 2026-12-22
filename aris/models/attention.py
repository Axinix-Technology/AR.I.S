"""
AR.I.S — Grouped-Query Attention (GQA) with KV-Cache
Purpose:
  Modern attention module supporting:
  - Grouped-Query Attention (GQA): Multiple query heads share one KV head.
  - FlashAttention / PyTorch SDPA enable_gqa integration.
  - Efficient dynamic KV Caching for fast, O(1) incremental generation.
"""

from __future__ import annotations
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from .rope import apply_rotary_pos_emb


class ArisGQAWithKVCache(nn.Module):
    """
    Grouped-Query Attention with Rotary Embeddings and dynamic KV Caching.
    """

    def __init__(
        self,
        embed_dim: int,
        num_query_heads: int,
        num_kv_heads: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        if num_query_heads <= 0 or num_kv_heads <= 0:
            raise ValueError(
                f"Attention head counts must be positive, got num_query_heads={num_query_heads}, num_kv_heads={num_kv_heads}"
            )
        if embed_dim <= 0 or embed_dim % num_query_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be positive and divisible by num_query_heads ({num_query_heads})")
        if num_query_heads % num_kv_heads != 0:
            raise ValueError(f"num_query_heads ({num_query_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
        self.embed_dim = embed_dim
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = embed_dim // num_query_heads
        self.num_queries_per_kv = num_query_heads // num_kv_heads
        self.dropout = dropout

        # Projections: Q uses full heads, K and V use reduced KV heads
        self.q_proj = nn.Linear(embed_dim, self.num_query_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        offset: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Args:
            x: Input tensor of shape (Batch, SeqLen, EmbedDim)
            cos, sin: Precomputed rotary embeddings
            kv_cache: Optional tuple of (cached_k, cached_v)
            use_cache: If True, returns updated (k, v) cache
            offset: Optional RoPE offset verified against past KV cache length
            attn_mask: Optional boolean/additive attention mask (e.g. block-diagonal doc mask)
        """
        B, T, _ = x.size()

        # Project Q, K, V
        q = self.q_proj(x).view(B, T, self.num_query_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Verify KV-cache invariants and offset alignment BEFORE applying RoPE
        if kv_cache is not None:
            prev_k, prev_v = kv_cache
            if prev_k.shape != prev_v.shape or prev_k.dim() != 4:
                raise ValueError(
                    f"Invalid kv_cache shapes: expected matching 4D (B, H_kv, L, D), got {tuple(prev_k.shape)} and {tuple(prev_v.shape)}"
                )
            if prev_k.size(0) != B or prev_k.size(1) != self.num_kv_heads or prev_k.size(3) != self.head_dim:
                raise ValueError(
                    f"kv_cache incompatible with input/config: cache={tuple(prev_k.shape)}, expected ({B}, {self.num_kv_heads}, L, {self.head_dim})"
                )
            past_len = prev_k.size(-2)
        else:
            past_len = 0
        if offset is not None and offset != past_len:
            raise AssertionError(f"KV-cache offset mismatch: offset={offset} != past_len={past_len}")

        # Apply RoPE
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # Update or retrieve KV Cache
        if kv_cache is not None:
            prev_k, prev_v = kv_cache
            k = torch.cat([prev_k, k], dim=-2)
            v = torch.cat([prev_v, v], dim=-2)

        new_kv_cache = (k, v) if use_cache else None

        # Repeat KV heads for GQA if needed by PyTorch SDPA
        if self.num_queries_per_kv > 1:
            k_expanded = k.repeat_interleave(self.num_queries_per_kv, dim=1)
            v_expanded = v.repeat_interleave(self.num_queries_per_kv, dim=1)
        else:
            k_expanded = k
            v_expanded = v

        # Maintain strict causality and optional intra-document isolation:
        # - Explicit attn_mask overrides is_causal (caller must include causal mask)
        # - No cache & T > 1: fast is_causal=True
        # - Cached & T > 1 (chunked prefill): explicit (T, past_len + T) causal mask
        # - T == 1: single query token attends to all past_len + 1 keys
        is_causal = False
        total_k_len = past_len + T
        if attn_mask is None:
            is_causal = (T > 1) and (kv_cache is None)
            if (T > 1) and (kv_cache is not None):
                past_mask = torch.ones((T, past_len), dtype=torch.bool, device=q.device)
                cur_mask = torch.tril(torch.ones((T, T), dtype=torch.bool, device=q.device))
                attn_mask = torch.cat([past_mask, cur_mask], dim=-1)
        elif kv_cache is not None:
            if attn_mask.size(-1) != total_k_len:
                raise ValueError(
                    f"attn_mask last dim ({attn_mask.size(-1)}) must equal past_len + T ({total_k_len})"
                )
            if attn_mask.dtype == torch.bool and T > 1:
                past_mask = torch.ones((T, past_len), dtype=torch.bool, device=q.device)
                cur_mask = torch.tril(torch.ones((T, T), dtype=torch.bool, device=q.device))
                causal_mask = torch.cat([past_mask, cur_mask], dim=-1)
                attn_mask = attn_mask & causal_mask

        out = F.scaled_dot_product_attention(
            q, k_expanded, v_expanded,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        # Recombine heads and project
        out = out.transpose(1, 2).contiguous().view(B, T, self.embed_dim)
        return self.out_proj(out), new_kv_cache

