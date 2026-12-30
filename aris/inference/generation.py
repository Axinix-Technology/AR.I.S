"""
AR.I.S — Production Inference Engine with KV Cache
Features:
  - Vectorized KV-Cache generation (O(1) incremental step computation)
  - True batch generation with per-sequence EOS stopping
  - Nucleus (Top-P) and Top-K sampling with temperature control
"""

from __future__ import annotations
import math
from typing import Optional, List
import torch
import torch.nn.functional as F
from ..models.aris_lm import ArisLM


class ArisInferenceEngine:
    """
    High-performance inference runner for ArisLM.
    """

    @classmethod
    @torch.no_grad()
    def generate(
        cls,
        model: ArisLM,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        eos_id: Optional[int] = None,
        pad_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Generates tokens using KV Caching and per-sequence EOS tracking.
        Args:
            input_ids: (Batch, PromptLen) LongTensor
            repetition_penalty: multiplicative penalty for already generated tokens (1.0 = none)
        Returns:
            (Batch, PromptLen + GeneratedLen) LongTensor
        """
        if eos_id is None:
            eos_id = getattr(getattr(model, "config", None), "eos_token_id", None)
        if pad_id is None:
            pad_id = getattr(getattr(model, "config", None), "pad_token_id", None)
        if not isinstance(eos_id, int) or isinstance(eos_id, bool) or eos_id < 0:
            raise ValueError(f"ArisInferenceEngine.generate requires a valid non-negative int eos_id, got {eos_id!r}")
        if not isinstance(pad_id, int) or isinstance(pad_id, bool) or pad_id < 0:
            raise ValueError(f"ArisInferenceEngine.generate requires a valid non-negative int pad_id, got {pad_id!r}")
        vocab_size = getattr(getattr(model, "config", None), "vocab_size", None)
        if isinstance(vocab_size, int) and not isinstance(vocab_size, bool) and vocab_size > 0:
            if eos_id >= vocab_size:
                raise ValueError(f"eos_id ({eos_id}) must be < model vocab_size ({vocab_size}).")
            if pad_id >= vocab_size:
                raise ValueError(f"pad_id ({pad_id}) must be < model vocab_size ({vocab_size}).")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(float(temperature)) or float(temperature) < 0.0:
            raise ValueError(f"temperature must be finite and >= 0.0, got {temperature!r}")
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not math.isfinite(float(top_p)) or not (0.0 <= float(top_p) <= 1.0):
            raise ValueError(f"top_p must be finite and in [0.0, 1.0], got {top_p!r}")
        if isinstance(repetition_penalty, bool) or not isinstance(repetition_penalty, (int, float)) or not math.isfinite(float(repetition_penalty)) or float(repetition_penalty) < 1.0:
            raise ValueError(f"repetition_penalty must be finite and >= 1.0, got {repetition_penalty!r}")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
            raise ValueError(f"top_k must be an integer >= 0, got {top_k!r}")

        if input_ids.dim() != 2 or input_ids.size(0) < 1 or input_ids.size(1) < 1:
            raise ValueError(
                f"ArisInferenceEngine.generate expects non-empty 2D (Batch, PromptLen) input_ids, got shape {tuple(input_ids.shape)}"
            )
        was_training = model.training
        model.eval()

        if max_new_tokens <= 0:
            if was_training:
                model.train()
            return input_ids

        device = input_ids.device
        batch_size, prompt_len = input_ids.shape

        def _apply_rep_penalty(logits_step: torch.Tensor, prev_list: List[torch.Tensor]) -> torch.Tensor:
            if repetition_penalty <= 1.0 or not prev_list:
                return logits_step
            all_prev = torch.cat(prev_list, dim=1)
            for b_idx in range(logits_step.shape[0]):
                uniq = torch.unique(all_prev[b_idx])
                vals = logits_step[b_idx, uniq]
                logits_step[b_idx, uniq] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
            return logits_step

        # Per-sequence finished mask
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        # 1. Prefill Step: Process full prompt and build initial KV Caches
        logits, _, kv_caches = model(
            input_ids=input_ids,
            use_cache=True,
            offset=0,
        )

        step_logits = logits[:, -1, :].clone()

        # Next token from prefill (never penalize prompt input_ids)
        cls._assert_finite_logits(step_logits)
        if temperature < 1e-4:
            next_tokens = torch.argmax(step_logits, dim=-1, keepdim=True)
        else:
            next_token_logits = step_logits / max(temperature, 1e-5)
            next_tokens = cls._sample_next_token(next_token_logits, top_k=top_k, top_p=top_p)

        # Update finished states
        finished = finished | (next_tokens.squeeze(-1) == eos_id)

        generated_only: List[torch.Tensor] = [next_tokens]
        generated_ids = [input_ids, next_tokens]
        current_len = prompt_len

        # 2. Decoding Steps with KV Cache: Process only 1 token per step (O(1) compute)
        for _ in range(max_new_tokens - 1):
            if finished.all():
                break

            current_len += 1
            step_logits, _, kv_caches = model(
                input_ids=next_tokens,
                kv_caches=kv_caches,
                use_cache=True,
                offset=current_len - 1,
            )

            penalized_logits = _apply_rep_penalty(step_logits[:, -1, :].clone(), generated_only)
            cls._assert_finite_logits(penalized_logits)

            if temperature < 1e-4:
                next_tokens = torch.argmax(penalized_logits, dim=-1, keepdim=True)
            else:
                next_token_logits = penalized_logits / max(temperature, 1e-5)
                next_tokens = cls._sample_next_token(next_token_logits, top_k=top_k, top_p=top_p)

            # Mask out tokens for already finished sequences
            next_tokens = torch.where(finished.unsqueeze(-1), torch.full_like(next_tokens, pad_id), next_tokens)
            finished = finished | (next_tokens.squeeze(-1) == eos_id)

            generated_only.append(next_tokens)
            generated_ids.append(next_tokens)

        if was_training:
            model.train()

        return torch.cat(generated_ids, dim=1)

    @staticmethod
    def _assert_finite_logits(logits: torch.Tensor) -> None:
        if torch.isnan(logits).any() or torch.isposinf(logits).any() or (~torch.isfinite(logits)).all(dim=-1).any():
            raise ValueError("Cannot sample from logits containing NaN, +Inf, or all -Inf rows.")

    @classmethod
    def _sample_next_token(cls, logits: torch.Tensor, top_k: int = 40, top_p: float = 0.9) -> torch.Tensor:
        """Applies Top-K and Nucleus (Top-P) sampling with strict non-finite logit checks."""
        cls._assert_finite_logits(logits)

        if top_p == 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)

        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("Inf")

        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            logits[indices_to_remove] = -float("Inf")

        probs = F.softmax(logits, dim=-1)
        if not torch.isfinite(probs).all() or (probs.sum(dim=-1) <= 0).any():
            raise ValueError("Sampling probabilities became non-finite or zero-sum after filtering.")
        return torch.multinomial(probs, num_samples=1)

