"""
AR.I.S — Causal Autoregressive Language Model (ArisLM 2026)
Architecture Summary:
  - Token Embeddings (with weight tying to LM Head)
  - RoPE (Rotary Position Embeddings)
  - Pre-RMSNorm Layers
  - GQA (Grouped-Query Attention; ratio configured per rung in ArisConfig)
  - SwiGLU Gated Feed-Forward Networks
  - Dynamic KV Cache for O(1) incremental generation
"""

from __future__ import annotations
import math
from typing import Optional, Tuple, List, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..configs.model_config import ArisConfig
from .rope import ArisRotaryEmbedding
from .normalization import ArisRMSNorm
from .transformer_block import ArisTransformerBlock


class ArisLM(nn.Module):
    """
    Modern 2026 Causal Decoder-Only Foundation Language Model.
    """

    def __init__(self, config: Optional[ArisConfig] = None):
        super().__init__()
        self.config = config or ArisConfig()

        # Token Embedding (No absolute positional embeddings — RoPE handles position)
        self.tok_emb = nn.Embedding(self.config.vocab_size, self.config.embed_dim)

        # RoPE embedding provider
        self.rope = ArisRotaryEmbedding(
            dim=self.config.head_dim,
            max_seq_len=self.config.max_seq_len,
            base=self.config.rope_theta,
        )

        # Stack of Transformer Decoder Blocks
        self.blocks = nn.ModuleList([
            ArisTransformerBlock(
                embed_dim=self.config.embed_dim,
                num_query_heads=self.config.num_query_heads,
                num_kv_heads=self.config.num_kv_heads,
                ff_dim=self.config.ff_dim,
                rms_norm_eps=self.config.rms_norm_eps,
                dropout=self.config.dropout,
            )
            for _ in range(self.config.num_layers)
        ])

        # Final RMSNorm & LM Head
        self.norm_f = ArisRMSNorm(self.config.embed_dim, eps=self.config.rms_norm_eps)
        self.lm_head = nn.Linear(self.config.embed_dim, self.config.vocab_size, bias=False)

        # Weight Tying (Embeddings tied to LM Head)
        if getattr(self.config, "tie_word_embeddings", True):
            self.tok_emb.weight = self.lm_head.weight

        # Weight Initialization
        self.apply(self._init_weights)
        self._scale_residual_projections()

        # Config-driven parameter count verification
        expected_params = self.config.expected_param_count()
        if self.num_parameters != expected_params:
            raise ValueError(
                f"Model parameter count mismatch: actual {self.num_parameters} != expected {expected_params}"
            )

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _scale_residual_projections(self) -> None:
        """
        Depth-aware initialization for the two projections that write into the residual stream
        (attention `out_proj` and SwiGLU `w_down`), following GPT-2 / Megatron practice.
        Each block adds two contributions to the residual stream, so after L blocks the variance
        grows roughly with 2L. Shrinking their std to 0.02 / sqrt(2L) keeps the residual stream
        variance stable as depth increases (e.g. 12-layer gen3), reducing early gradient spikes.
        """
        if self.config.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.config.num_layers}")
        residual_std = 0.02 / math.sqrt(2 * self.config.num_layers)
        for block in self.blocks:
            torch.nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=residual_std)
            torch.nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=residual_std)

    @torch.no_grad()
    def encode_hidden(
        self,
        input_ids: torch.Tensor,
        doc_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Returns normalized contextual transformer hidden states (B, T, embed_dim) prior to lm_head."""
        if input_ids.dim() != 2:
            raise ValueError(f"encode_hidden expects 2D (B, T) input_ids, got shape {tuple(input_ids.shape)}")
        _, T = input_ids.size()
        attn_mask = None
        if doc_ids is not None:
            if doc_ids.shape != input_ids.shape:
                raise ValueError(
                    f"doc_ids shape {tuple(doc_ids.shape)} must match input_ids shape {tuple(input_ids.shape)}"
                )
            pos_ids, attn_mask = self._build_doc_positions_and_mask(doc_ids)
            cos, sin = self.rope(seq_len=T, offset=0, position_ids=pos_ids)
        else:
            cos, sin = self.rope(seq_len=T, offset=0)
        x = self.tok_emb(input_ids)
        for block in self.blocks:
            x, _ = block(x, cos=cos, sin=sin, kv_cache=None, use_cache=False, attn_mask=attn_mask)
        return self.norm_f(x)

    @staticmethod
    def _build_doc_positions_and_mask(doc_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        From doc_ids (B, T) (distinct ints per packed document; negative ints for padding),
        builds:
          - position_ids (B, T): reset to 0 at each contiguous document segment boundary
          - attn_mask (B, 1, T, T): strict causal AND same-contiguous-segment boolean mask
            (even if a doc_id integer is accidentally reused non-contiguously, e.g. [0,0,1,1,0,0],
            segment IDs become [0,0,1,1,2,2] so zero cross-document leakage can occur;
            padding tokens attend only to themselves to prevent softmax NaN).
        """
        B, T = doc_ids.size()
        device = doc_ids.device

        positions = torch.zeros((B, T), dtype=torch.long, device=device)
        seg_ids = torch.zeros((B, T), dtype=torch.long, device=device)
        if T > 1:
            is_boundary = doc_ids[:, 1:] != doc_ids[:, :-1]
            seg_ids[:, 1:] = torch.cumsum(is_boundary.to(torch.long), dim=1)
            idx = torch.arange(1, T, device=device).unsqueeze(0).expand(B, T - 1)
            boundary_starts = torch.where(is_boundary, idx, torch.zeros_like(idx))
            doc_starts = torch.cummax(boundary_starts, dim=1).values
            positions[:, 1:] = idx - doc_starts

        tril = torch.tril(torch.ones((T, T), dtype=torch.bool, device=device)).unsqueeze(0)  # (1, T, T)
        same_seg = seg_ids.unsqueeze(2) == seg_ids.unsqueeze(1)  # (B, T, T)
        is_pad = doc_ids < 0
        eye = torch.eye(T, dtype=torch.bool, device=device).unsqueeze(0)
        real_mask = same_seg & tril & (~is_pad.unsqueeze(1)) & (~is_pad.unsqueeze(2))
        pad_self_mask = eye & is_pad.unsqueeze(2)
        attn_mask = (real_mask | pad_self_mask).unsqueeze(1)  # (B, 1, T, T)
        return positions, attn_mask

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        offset: int = 0,
        doc_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        """
        Forward pass with optional KV Cache, targets, and packed-document isolation.
        """
        if input_ids.dim() != 2:
            raise ValueError(f"forward expects 2D (B, T) input_ids, got shape {tuple(input_ids.shape)}")
        B, T = input_ids.size()
        if kv_caches is not None and len(kv_caches) != len(self.blocks):
            raise ValueError(
                f"kv_caches length ({len(kv_caches)}) must match num_layers ({len(self.blocks)})"
            )
        if targets is not None and targets.shape != input_ids.shape:
            raise ValueError(
                f"targets shape {tuple(targets.shape)} must match input_ids shape {tuple(input_ids.shape)}"
            )
        if position_ids is not None:
            if kv_caches is not None:
                raise ValueError(
                    "Explicit position_ids is not supported with pre-populated kv_caches; pass offset=past_len instead."
                )
            if offset != 0:
                raise ValueError(
                    f"Cannot combine non-zero offset ({offset}) with explicit position_ids."
                )
            if position_ids.dim() != 2 or position_ids.size(1) != T or position_ids.size(0) not in (1, B):
                raise ValueError(
                    f"position_ids shape {tuple(position_ids.shape)} incompatible with input_ids shape {tuple(input_ids.shape)}"
                )
        attn_mask = None
        if doc_ids is not None:
            if doc_ids.shape != input_ids.shape:
                raise ValueError(
                    f"doc_ids shape {tuple(doc_ids.shape)} must match input_ids shape {tuple(input_ids.shape)}"
                )
            if kv_caches is not None:
                raise ValueError(
                    "doc_ids isolation is not supported with pre-populated kv_caches (past keys have no stored doc_ids)."
                )
            if offset != 0:
                raise ValueError(
                    f"Cannot combine non-zero offset ({offset}) with doc_ids isolation."
                )
            auto_pos, attn_mask = self._build_doc_positions_and_mask(doc_ids)
            if position_ids is None:
                position_ids = auto_pos

        if position_ids is not None:
            cos, sin = self.rope(seq_len=T, offset=0, position_ids=position_ids)
        else:
            cos, sin = self.rope(seq_len=T, offset=offset)

        x = self.tok_emb(input_ids)

        new_kv_caches = [] if use_cache else None
        verify_offset = offset if (use_cache or kv_caches is not None) else None

        for idx, block in enumerate(self.blocks):
            layer_cache = kv_caches[idx] if kv_caches is not None else None
            x, updated_cache = block(
                x,
                cos=cos,
                sin=sin,
                kv_cache=layer_cache,
                use_cache=use_cache,
                offset=verify_offset,
                attn_mask=attn_mask,
            )
            if use_cache and updated_cache is not None:
                new_kv_caches.append(updated_cache)

        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # Shift so that tokens < n predict n (standard causal next-token prediction)
            shift_logits = logits[..., :-1, :].contiguous()
            shift_targets = targets[..., 1:].contiguous()
            if doc_ids is not None and T > 1:
                cross_doc = (doc_ids[:, 1:] != doc_ids[:, :-1]) | (doc_ids[:, 1:] < 0)
                shift_targets = shift_targets.masked_fill(cross_doc, -100)
            flat_targets = shift_targets.view(-1)
            num_valid = (flat_targets != -100).sum()
            if num_valid == 0:
                loss = torch.nan_to_num(shift_logits, nan=0.0, posinf=0.0, neginf=0.0).sum() * 0.0
            else:
                loss = F.cross_entropy(
                    shift_logits.view(-1, self.config.vocab_size),
                    flat_targets,
                    ignore_index=-100,
                )

        return logits, loss, new_kv_caches

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

