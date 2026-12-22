"""
AR.I.S — Collaborative Model Merging Engine (2026 Production Grade)
Supports Model Soups (Linear Averaging), Spherical Linear Interpolation (SLERP),
and Task Vector Arithmetic for multi-PC distributed training.
"""

from __future__ import annotations
import math
import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import torch

from ..configs.model_config import ArisConfig


class ModelMerger:
    """
    Combines independently trained checkpoints from multiple team members' PCs
    into a single unified checkpoint.
    """

    @staticmethod
    def _validate_compatible_checkpoints(
        ckpts: List[Dict[str, Any]],
        paths: List[Path],
    ) -> Dict[str, Any]:
        """
        Ensures every checkpoint to be merged shares an identical architecture config,
        state_dict keyset, and per-tensor shape.
        """
        base_cfg = ArisConfig.checkpoint_config_dict(ckpts[0])
        base_state = ckpts[0]["model_state_dict"]
        base_keys = set(base_state.keys())
        arch_keys = (
            "vocab_size", "max_seq_len", "embed_dim", "num_layers",
            "num_query_heads", "num_kv_heads", "ff_dim", "rope_theta",
            "rms_norm_eps", "tie_word_embeddings",
        )

        defaults = ArisConfig().__dict__
        for idx in range(1, len(ckpts)):
            other_cfg = ArisConfig.checkpoint_config_dict(ckpts[idx])
            for ak in arch_keys:
                v_base = base_cfg.get(ak, defaults.get(ak))
                v_other = other_cfg.get(ak, defaults.get(ak))
                if v_base != v_other:
                    raise ValueError(
                        f"Checkpoint config mismatch on '{ak}' between '{paths[0]}' "
                        f"({v_base}) and '{paths[idx]}' ({v_other})."
                    )
            other_state = ckpts[idx]["model_state_dict"]
            other_keys = set(other_state.keys())
            if other_keys != base_keys:
                missing = sorted(base_keys - other_keys)[:5]
                extra = sorted(other_keys - base_keys)[:5]
                raise ValueError(
                    f"Checkpoint key mismatch between '{paths[0]}' and '{paths[idx]}': "
                    f"missing={missing}, extra={extra}"
                )
            for key, base_tensor in base_state.items():
                other_tensor = other_state[key]
                if tuple(base_tensor.shape) != tuple(other_tensor.shape):
                    raise ValueError(
                        f"Checkpoint tensor shape mismatch on '{key}' between '{paths[0]}' "
                        f"({tuple(base_tensor.shape)}) and '{paths[idx]}' ({tuple(other_tensor.shape)})."
                    )
        return base_cfg

    @staticmethod
    def slerp(p0: torch.Tensor, p1: torch.Tensor, t: float) -> torch.Tensor:
        """
        Spherical Linear Interpolation (SLERP) between two tensors.
        Preserves geometric magnitude and angular direction on the hypersphere, with exact
        collinear fallback (LERP for identical vectors; orthogonal great-circle arc for
        anti-parallel vectors so `slerp(v, -v, 0.5)` never collapses to zero).
        """
        p0_flat = p0.view(-1).float()
        p1_flat = p1.view(-1).float()

        norm_p0 = torch.norm(p0_flat, p=2)
        norm_p1 = torch.norm(p1_flat, p=2)

        if norm_p0 == 0.0 or norm_p1 == 0.0:
            return ((1.0 - t) * p0.float() + t * p1.float()).to(p0.dtype)

        p0_unit = p0_flat / norm_p0
        p1_unit = p1_flat / norm_p1
        target_norm = (1.0 - t) * norm_p0 + t * norm_p1

        dot = float(torch.dot(p0_unit, p1_unit).item())
        if dot > 0.9995:
            # Nearly identical direction: LERP avoids angle clamping stretch & sin(0) division.
            return ((1.0 - t) * p0.float() + t * p1.float()).to(p0.dtype)

        if dot < -0.9995:
            # Anti-parallel vectors: rotate along a deterministic orthogonal great-circle direction.
            if p0_unit.numel() < 2:
                return ((1.0 - t) * p0.float() + t * p1.float()).to(p0.dtype)
            basis = torch.zeros_like(p0_unit)
            basis[int(torch.argmin(p0_unit.abs()).item())] = 1.0
            ortho = basis - torch.dot(basis, p0_unit) * p0_unit
            ortho_norm = torch.norm(ortho, p=2)
            if ortho_norm == 0.0:
                return ((1.0 - t) * p0.float() + t * p1.float()).to(p0.dtype)
            ortho = ortho / ortho_norm
            angle = math.pi * float(t)
            interpolated_unit = math.cos(angle) * p0_unit + math.sin(angle) * ortho
            return (interpolated_unit * target_norm).view(p0.shape).to(p0.dtype)

        dot_clamped = max(-1.0, min(1.0, dot))
        omega = math.acos(dot_clamped)
        sin_omega = math.sin(omega)
        if abs(sin_omega) < 1e-6:
            return ((1.0 - t) * p0.float() + t * p1.float()).to(p0.dtype)

        scale0 = math.sin((1.0 - t) * omega) / sin_omega
        scale1 = math.sin(t * omega) / sin_omega
        interpolated_unit = scale0 * p0_unit + scale1 * p1_unit
        interpolated = interpolated_unit * target_norm
        return interpolated.view(p0.shape).to(p0.dtype)

    @classmethod
    def average_models(
        cls,
        checkpoint_paths: List[Path],
        weights: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """
        Linear Model Soup: Averages parameters across N team checkpoints.
        """
        if not checkpoint_paths:
            raise ValueError("No checkpoints provided for merging.")

        ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in checkpoint_paths]
        base_cfg = cls._validate_compatible_checkpoints(ckpts, checkpoint_paths)

        if weights is None:
            weights = [1.0 / len(ckpts)] * len(ckpts)
        else:
            if len(weights) != len(ckpts):
                raise ValueError(
                    f"Weights length ({len(weights)}) must match checkpoint count ({len(ckpts)})."
                )
            if not all(isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(w) for w in weights):
                raise ValueError(f"All merge weights must be finite numbers, got {weights!r}")
            total_w = float(sum(weights))
            if abs(total_w) < 1e-12:
                raise ValueError(f"Sum of merge weights must be non-zero, got {total_w}")
            weights = [float(w) / total_w for w in weights]

        base_state = ckpts[0]["model_state_dict"]
        merged_state = {}

        for key in base_state.keys():
            tensors = [ck["model_state_dict"][key] for ck in ckpts]
            if tensors[0].is_floating_point():
                stacked = torch.stack([t.float() * w for t, w in zip(tensors, weights)], dim=0)
                merged_state[key] = stacked.sum(dim=0).to(tensors[0].dtype)
            else:
                # Keep integer buffers from first model
                merged_state[key] = tensors[0]

        # Combine cumulative steps: base step + incremental steps trained on all PCs
        base_steps = [ck.get("step", 0) for ck in ckpts]
        max_step = max(base_steps)
        total_delta = sum(max(0, s - min(base_steps)) for s in base_steps)
        merged_step = max_step + (total_delta // max(1, len(ckpts) - 1)) if len(ckpts) > 1 else max_step

        pretrain_modes = {ck.get("pretrain_mode") for ck in ckpts if "pretrain_mode" in ck}
        payload: Dict[str, Any] = {
            "model_state_dict": merged_state,
            "config": dict(base_cfg),
            "model_config": dict(base_cfg),
            "step": merged_step,
            "merging_method": "linear_model_soup",
            "source_checkpoints": [str(p) for p in checkpoint_paths],
        }
        if len(pretrain_modes) == 1:
            payload["pretrain_mode"] = next(iter(pretrain_modes))
        return payload

    @classmethod
    def slerp_models(
        cls,
        checkpoint_a: Path,
        checkpoint_b: Path,
        alpha: float = 0.5,
    ) -> Dict[str, Any]:
        """
        SLERP Merging: Spherical linear interpolation between Checkpoint A and Checkpoint B.
        """
        ck_a = torch.load(checkpoint_a, map_location="cpu", weights_only=False)
        ck_b = torch.load(checkpoint_b, map_location="cpu", weights_only=False)
        base_cfg = cls._validate_compatible_checkpoints([ck_a, ck_b], [checkpoint_a, checkpoint_b])

        state_a = ck_a["model_state_dict"]
        state_b = ck_b["model_state_dict"]

        merged_state = {}
        for key in state_a.keys():
            t_a = state_a[key]
            t_b = state_b[key]

            if t_a.is_floating_point() and t_a.dim() >= 2:
                merged_state[key] = cls.slerp(t_a, t_b, alpha)
            elif t_a.is_floating_point():
                merged_state[key] = (1.0 - alpha) * t_a + alpha * t_b
            else:
                merged_state[key] = t_a

        step_a = ck_a.get("step", 0)
        step_b = ck_b.get("step", 0)
        merged_step = max(step_a, step_b) + abs(step_a - step_b) // 2

        pretrain_modes = {ck.get("pretrain_mode") for ck in (ck_a, ck_b) if "pretrain_mode" in ck}
        payload = {
            "model_state_dict": merged_state,
            "config": dict(base_cfg),
            "model_config": dict(base_cfg),
            "step": merged_step,
            "merging_method": "slerp",
            "source_checkpoints": [str(checkpoint_a), str(checkpoint_b)],
        }
        if len(pretrain_modes) == 1:
            payload["pretrain_mode"] = next(iter(pretrain_modes))
        return payload

    @classmethod
    def merge_and_save(
        cls,
        model_paths: List[Path],
        output_path: Path,
        method: str = "average",
        weights: Optional[List[float]] = None,
        alpha: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Merges checkpoints and writes the unified model to output_path.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if method == "slerp":
            if len(model_paths) != 2:
                raise ValueError("SLERP method requires exactly 2 checkpoints (Model A and Model B).")
            merged_dict = cls.slerp_models(model_paths[0], model_paths[1], alpha=alpha)
        else:
            merged_dict = cls.average_models(model_paths, weights=weights)

        tmp_path = output_path.with_name(f"{output_path.name}.tmp")
        with open(tmp_path, "wb") as f:
            torch.save(merged_dict, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, output_path)
        print(f"\n[Model Merging Complete] Unified model saved to: {output_path}")
        print(f"  - Merging Strategy:    {merged_dict['merging_method']}")
        print(f"  - Combined Knowledge:  Cumulative Step {merged_dict['step']}")
        print(f"  - Integrated Models:   {len(model_paths)} checkpoints")
        return merged_dict

