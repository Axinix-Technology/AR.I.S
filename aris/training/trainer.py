"""
AR.I.S — Unified Neural Model Trainer with Proven Continuous Resumption
Features:
  - Manifest-Driven Streaming: Ingests solely verified corpora via ArisDataPipelineV2.
  - Zero-Slice Truncation: 100% of samples terminate with <|im_end|>; context shrinks to fit responses.
  - Response-Only Loss Masking: Prompts masked with -100; zero double-shift causal alignment.
  - Hardware Efficiency: Automatic Mixed Precision (AMP bfloat16 / float16) + Gradient Accumulation.
  - Dynamic LR Schedule: Linear warmup with cosine decay to min_lr.
  - Milestone Archiving: Preserves checkpoint milestones every 2,500 steps.
  - Cloud Auto-Backup: Automatic mirroring to Google Drive on Google Colab.
"""

from __future__ import annotations
import os
import sys
import math
import time
import queue
import random
import shutil
import threading
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW

from ..config import BASE_DIR, DATA_DIR, MODELS_DIR
from ..configs.model_config import ArisConfig
from ..models.aris_lm import ArisLM
from ..tokenizer.bpe_tokenizer import ArisTokenizer
from ..data.pipeline_v2 import ArisDataPipelineV2, build_or_load_13gram_hashes
from ..data.web_stream import WebTokenPipeline


def _cuda_supports_native_bf16() -> bool:
    """
    Returns True only when CUDA hardware supports native bfloat16 Tensor Cores (SM80+ Ampere/Hopper).
    Avoids PyTorch >=2.4 silently selecting software-emulated bfloat16 on Turing GPUs (e.g. Tesla T4 SM75),
    which are much faster with native float16 Tensor Cores + GradScaler.
    """
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    if major < 8:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def _make_grad_scaler(enabled: bool):
    """Creates a GradScaler compatible with both PyTorch >=2.3 and 2.0-2.2."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _amp_autocast(device_type: str, dtype: torch.dtype, enabled: bool):
    """Creates an autocast context compatible with both PyTorch >=2.3 and 2.0-2.2."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        try:
            return torch.amp.autocast(device_type=device_type, dtype=dtype, enabled=enabled)
        except TypeError:
            pass
    return torch.cuda.amp.autocast(dtype=dtype, enabled=enabled)


def _atomic_torch_save(payload: Dict[str, Any], target_path: Path) -> None:
    """Writes checkpoint atomically via .pt.tmp + fsync + os.replace to prevent corruption on disconnect."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    with open(tmp_path, "wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, target_path)


def _atomic_copy(src: Path, dst: Path) -> None:
    """Copies a file atomically to backup destination."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f"{dst.name}.tmp")
    shutil.copy2(src, tmp_dst)
    os.replace(tmp_dst, dst)


def _build_optimizer_param_groups(model: nn.Module, weight_decay: float = 0.1) -> List[Dict[str, Any]]:
    """Applies weight decay only to 2D+ weight matrices, excluding 1D norm gains and biases."""
    decay_params = []
    no_decay_params = []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


class _AsyncStepPrefetcher:
    """
    Overlaps CPU tokenization/packing/padding with GPU forward/backward using a bounded
    background queue, while capturing exact `pipeline.get_state()` at save boundaries.
    """

    def __init__(
        self,
        pipeline: ArisDataPipelineV2,
        start_step: int,
        total_steps: int,
        batch_size: int,
        accum_steps: int,
        pad_id: int,
        max_seq_len: int,
        save_every: int,
        pin_memory: bool = False,
        queue_size: int = 3,
        async_prefetch: Optional[bool] = None,
    ):
        if save_every < 1:
            raise ValueError(f"save_every must be >= 1, got {save_every}")
        self.pipeline = pipeline
        self.start_step = start_step
        self.total_steps = total_steps
        self.batch_size = batch_size
        self.accum_steps = accum_steps
        self.pad_id = pad_id
        self.max_seq_len = max_seq_len
        self.save_every = save_every
        self.pin_memory = pin_memory
        self.async_prefetch = (sys.platform != "win32") if async_prefetch is None else async_prefetch
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sync_iter = None
        self._sync_step = start_step
        if self.async_prefetch:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        else:
            self._sync_iter = self._make_iter()

    def _make_iter(self):
        if hasattr(self.pipeline, "iter_packed_with_doc_ids"):
            return self.pipeline.iter_packed_with_doc_ids()
        return iter(self.pipeline)

    def _build_step(self, step: int, data_iter):
        micro_batches = []
        step_non_pad = 0
        for _ in range(self.accum_steps):
            padded_inputs = []
            padded_targets = []
            padded_doc_ids = []
            for _ in range(self.batch_size):
                try:
                    item = next(data_iter)
                except StopIteration:
                    data_iter = self._make_iter()
                    try:
                        item = next(data_iter)
                    except StopIteration:
                        return None, data_iter
                if len(item) == 3:
                    inp_t, tgt_t, doc_t = item
                else:
                    inp_t, tgt_t = item
                    doc_t = torch.zeros(len(inp_t), dtype=torch.long)
                cur_len = len(inp_t)
                step_non_pad += min(cur_len, self.max_seq_len)
                if cur_len < self.max_seq_len:
                    pad_len = self.max_seq_len - cur_len
                    p_inp = torch.cat([inp_t, torch.full((pad_len,), self.pad_id, dtype=torch.long)])
                    p_tgt = torch.cat([tgt_t, torch.full((pad_len,), -100, dtype=torch.long)])
                    p_doc = torch.cat([doc_t, torch.full((pad_len,), -1, dtype=torch.long)])
                else:
                    p_inp = inp_t[: self.max_seq_len]
                    p_tgt = tgt_t[: self.max_seq_len]
                    p_doc = doc_t[: self.max_seq_len]
                padded_inputs.append(p_inp)
                padded_targets.append(p_tgt)
                padded_doc_ids.append(p_doc)

            x_cpu = torch.stack(padded_inputs)
            y_cpu = torch.stack(padded_targets)
            d_cpu = torch.stack(padded_doc_ids)
            if self.pin_memory:
                x_cpu = x_cpu.pin_memory()
                y_cpu = y_cpu.pin_memory()
                d_cpu = d_cpu.pin_memory()
            micro_batches.append((x_cpu, y_cpu, d_cpu))

        is_save_step = ((step + 1) % self.save_every == 0) or ((step + 1) == self.total_steps)
        p_state = self.pipeline.get_state() if is_save_step else None
        return (step, micro_batches, step_non_pad, p_state), data_iter

    def _run(self) -> None:
        try:
            data_iter = self._make_iter()
            for step in range(self.start_step, self.total_steps):
                if self._stop_event.is_set():
                    return
                payload, data_iter = self._build_step(step, data_iter)
                if payload is None:
                    break
                while not self._stop_event.is_set():
                    try:
                        self._queue.put(payload, timeout=0.5)
                        break
                    except queue.Full:
                        continue
            self._queue.put(None)
        except BaseException as exc:
            self._queue.put(exc)

    def next_step(self):
        if not self.async_prefetch:
            if self._sync_step >= self.total_steps:
                return None
            payload, self._sync_iter = self._build_step(self._sync_step, self._sync_iter)
            self._sync_step += 1
            return payload
        item = self._queue.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def stop(self) -> None:
        self._stop_event.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)


@dataclass
class LrScheduleBudgetConfig:
    param_count: int
    budget_mult: float
    target_token_budget: int
    tokens_per_step: int
    total_steps: int
    warmup_steps: int
    max_lr: float
    min_lr: float
    tokens_per_param: float
    resumed_step: int = 0
    resumed_tokens: int = 0

    def print_launch_banner(self):
        progress_pct = (self.resumed_tokens / max(1, self.target_token_budget)) * 100.0
        remaining_steps = max(0, self.total_steps - self.resumed_step)
        remaining_tokens = max(0, self.target_token_budget - self.resumed_tokens)
        print("=" * 105)
        print("AR.I.S EXPLICIT LR & TOKEN BUDGET CONFIGURATION")
        print("=" * 105)
        print(f"Model Parameter Count:       {self.param_count:,} parameters")
        chinchilla_ratio = self.tokens_per_param / 20.0
        print(f"Tokens Per Parameter:        {int(self.tokens_per_param)} tokens/param ({chinchilla_ratio:.2f}x of the ~20 tokens/param Chinchilla rule)")
        print(f"Total Target Token Budget:   {self.target_token_budget:,} tokens")
        print(f"Batch Size Geometry:         {self.tokens_per_step:,} tokens/step")
        print(f"Total Optimizer Steps:       {self.total_steps:,} steps")
        print(f"LR Warmup Schedule:          {self.warmup_steps:,} steps warmup -> Cosine decay to min_lr {self.min_lr:.2e} (Peak: {self.max_lr:.2e})")
        if self.resumed_step > 0:
            print(f"Resumption State:            Step {self.resumed_step:,} / {self.total_steps:,} ({self.resumed_tokens:,} tokens done | {progress_pct:.2f}%)")
            print(f"Remaining Steps to Goal:     {remaining_steps:,} steps ({remaining_tokens:,} tokens | {100.0 - progress_pct:.2f}%)")
        else:
            print(f"Resumption State:            Fresh start (0 tokens done | 0.0%)")
        print("-" * 105)
        print("[BUDGET NOTICE FOR USER DECISION]:")
        print(f"  The active schedule is configured for {self.budget_mult:.1f}x budget ({self.total_steps:,} steps, {self.target_token_budget:,} tokens).")
        print("  Existing budget remains active and uncompressed unless explicitly altered via --budget-mult or --steps.")
        print("=" * 105)


_MIN_GRAD_SCALE = 1e-4


def get_cosine_lr(step: int, warmup_steps: int, total_steps: int, max_lr: float, min_lr: float) -> float:
    """Computes learning rate with linear warmup and cosine decay."""
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step > total_steps:
        return min_lr
    decay_ratio = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


class ArisTrainer:
    """
    Unified Production Trainer for Modern ArisLM Architecture.
    """

    def __init__(
        self,
        model: Optional[ArisLM] = None,
        tokenizer: Optional[ArisTokenizer] = None,
        device: Optional[torch.device] = None,
        checkpoint_dir: Optional[Path] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device) if model is not None else None
        self.tokenizer = tokenizer
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else MODELS_DIR
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _set_windows_sleep_state(prevent_sleep: bool):
        """Prevents Windows from entering sleep mode during active training."""
        if sys.platform == "win32":
            try:
                import ctypes
                if prevent_sleep:
                    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
                else:
                    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            except Exception:
                pass

    @classmethod
    def train_proven(
        cls,
        rung: str = "small",
        pilot: bool = False,
        budget_mult: float = 10.0,
        total_steps: Optional[int] = None,
        batch_size: int = 16,
        accum_steps: int = 2,
        lr: float = 6e-4,
        min_lr: float = 6e-5,
        warmup_steps: int = 500,
        grad_clip: float = 1.0,
        log_every: int = 50,
        save_every: int = 500,
        device_name: str = "auto",
        checkpoint_name: Optional[str] = None,
        resume_from: Optional[str] = None,
        resume: bool = True,
        backup_dir: Optional[Path] = None,
        milestone_steps: Optional[List[int]] = None,
        data_dir: Optional[Path] = None,
        strict_manifest: bool = True,
        decontaminate_13gram: bool = True,
        epoch_caps: Optional[Dict[str, int]] = None,
        allow_batch_change: bool = False,
        pretrain: bool = False,
        web_tokens: bool = False,
        web_dir: Optional[Path] = None,
        max_consecutive_nonfinite_steps: int = 50,
    ) -> Path:
        """
        Executes the proven clean training pipeline across all corpora with AMP bfloat16/float16,
        atomic checkpointing, O(1) cursor resumption, paced epoch caps, and 13-gram decontamination.
        """
        cls._set_windows_sleep_state(True)
        try:
            if save_every < 1 or log_every < 1:
                raise ValueError(f"save_every ({save_every}) and log_every ({log_every}) must be >= 1.")
            if max_consecutive_nonfinite_steps < 1:
                raise ValueError(f"max_consecutive_nonfinite_steps must be >= 1, got {max_consecutive_nonfinite_steps}")
            print("=" * 105)
            print("AR.I.S UNIFIED TRAINING ENGINE (PROVEN PIPELINE V2)")
            print("=" * 105)

            # 1. Resolve Device
            if device_name == "auto":
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                device = torch.device(device_name)
            print(f"Compute Device:      {device}")
            if device.type == "cuda":
                gpu_name = torch.cuda.get_device_name(0)
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                print(f"GPU Hardware:        {gpu_name} ({vram_gb:.2f} GB VRAM)")

            # 2. Load Frozen Tokenizer driven by the rung's target vocab_size (V3 for >=16k; V2/V1 for 8k)
            base_cfg = ArisConfig.from_rung(rung=rung)
            if base_cfg.vocab_size >= 16384:
                tok_path = MODELS_DIR / "aris_bpe_tokenizer_v3.json"
                if not tok_path.exists():
                    raise FileNotFoundError(
                        f"Rung '{rung}' requires V3 tokenizer ({base_cfg.vocab_size:,} vocab) at {tok_path} (refusing silent fallback to V2)."
                    )
            elif (MODELS_DIR / "aris_bpe_tokenizer_v2.json").exists():
                tok_path = MODELS_DIR / "aris_bpe_tokenizer_v2.json"
            else:
                tok_path = MODELS_DIR / "aris_bpe_tokenizer.json"
            if not tok_path.exists():
                raise FileNotFoundError(f"Tokenizer artifact not found at {tok_path}")
            tokenizer = ArisTokenizer.load(tok_path)
            print(f"Tokenizer:           {tok_path.name} (Vocab: {tokenizer.vocab_size:,})")

            # 3. Model Architecture Configuration from Rung (single source of truth for max_seq_len)
            cfg = ArisConfig.from_rung(rung=rung, vocab_size=tokenizer.vocab_size, max_seq_len=base_cfg.max_seq_len)
            param_count = cfg.expected_param_count()
            print(f"Model Rung:          {rung.upper()} ({param_count:,} parameters)")

            # 4. Token & Step Budget Calculation
            tokens_per_step = batch_size * cfg.max_seq_len * accum_steps
            b_mult = 1.0 if pilot else budget_mult
            target_token_budget = int(param_count * b_mult)

            if total_steps is None:
                total_steps = math.ceil(target_token_budget / tokens_per_step)

            budget_cfg = LrScheduleBudgetConfig(
                param_count=param_count,
                budget_mult=b_mult,
                target_token_budget=target_token_budget,
                tokens_per_step=tokens_per_step,
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                max_lr=lr,
                min_lr=min_lr,
                tokens_per_param=b_mult,
            )

            # 5. Deterministic Fresh-Start Seed & Model/Optimizer Initialization (resumed runs overwrite state & RNG)
            random.seed(42)
            np.random.seed(42)
            torch.manual_seed(42)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(42)
            model = ArisLM(cfg).to(device)
            param_groups = _build_optimizer_param_groups(model, weight_decay=0.1)
            optimizer = AdamW(param_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)

            # 6. Initialize Data Pipeline (Direct Web Token Pretraining OR Manifest-Driven V2)
            if web_tokens:
                pretrain = True
            resolved_data_dir = Path(data_dir) if data_dir is not None else Path(os.environ.get("ARIS_DATA_DIR", BASE_DIR))
            effective_epoch_caps = epoch_caps if epoch_caps is not None else {"mbpp": 3, "gsm8k": 3, "dolly": 3}
            held_out_13grams = (
                build_or_load_13gram_hashes(data_dir=resolved_data_dir, cache_dir=MODELS_DIR)
                if decontaminate_13gram
                else set()
            )
            if web_tokens:
                pipeline = WebTokenPipeline(
                    tokenizer=tokenizer,
                    max_seq_len=cfg.max_seq_len,
                    data_dir=resolved_data_dir,
                    web_dir=Path(web_dir) if web_dir is not None else None,
                    decontaminate_13gram=decontaminate_13gram,
                    held_out_13grams=held_out_13grams,
                    seed=42,
                )
                print(
                    f"Initializing Direct Web Token Pipeline (mode=WEB_PRETRAIN, "
                    f"shards={len(pipeline.shard_paths)}, "
                    f"eos_id={pipeline.eos_id}, "
                    f"decontam_13gram={decontaminate_13gram} [{len(held_out_13grams):,} hashes])..."
                )
            else:
                print(
                    f"Initializing Data Pipeline V2 (mode={'PRETRAIN' if pretrain else 'SFT'}, "
                    f"data_dir={resolved_data_dir}, "
                    f"decontam_13gram={decontaminate_13gram} [{len(held_out_13grams):,} hashes], "
                    f"epoch_caps={effective_epoch_caps})..."
                )
                pipeline = ArisDataPipelineV2(
                    tokenizer=tokenizer,
                    max_seq_len=cfg.max_seq_len,
                    decontaminate_13gram=decontaminate_13gram,
                    held_out_13grams=held_out_13grams,
                    epoch_caps=effective_epoch_caps,
                    seed=42,
                    data_dir=resolved_data_dir,
                    strict_manifest=strict_manifest,
                    total_target_sequences=total_steps * batch_size * accum_steps,
                    pretrain_mode=pretrain,
                )

            # 7. Checkpoint Resolution
            if checkpoint_name is None:
                mode_tag = "_web_pretrain" if web_tokens else ("_pretrain" if pretrain else "")
                if pilot:
                    ckpt_name = f"aris_lm_clean_{rung}{mode_tag}_pilot.pt"
                else:
                    mult_str = f"{int(b_mult)}" if b_mult.is_integer() else f"{b_mult}"
                    ckpt_name = f"aris_lm_clean_{rung}{mode_tag}_{mult_str}x.pt"
            else:
                ckpt_name = checkpoint_name

            ckpt_path = MODELS_DIR / ckpt_name
            start_step = 0
            tokens_trained = 0
            non_pad_tokens_trained = 0
            loaded_scaler_state = None
            resumed_last_lr: Optional[float] = None
            resumed_total_steps: Optional[int] = None

            load_source = None
            if resume_from:
                candidate = Path(resume_from)
                if not candidate.is_absolute():
                    candidate = BASE_DIR / resume_from if (BASE_DIR / resume_from).exists() else MODELS_DIR / resume_from
                if candidate.exists():
                    load_source = candidate
                else:
                    raise FileNotFoundError(
                        f"Explicit --resume-from checkpoint not found: '{resume_from}' "
                        f"(checked '{candidate}'). Refusing silent fallback to fresh random weights."
                    )

            if load_source is None and resume and ckpt_path.exists():
                load_source = ckpt_path

            if load_source and load_source.exists():
                print(f"Resuming clean training from {load_source}...")
                ckpt = torch.load(load_source, map_location=device, weights_only=False)
                ckpt_cfg = ArisConfig.checkpoint_config_dict(ckpt)
                for key in (
                    "vocab_size", "max_seq_len", "embed_dim", "num_layers",
                    "num_query_heads", "num_kv_heads", "ff_dim", "rope_theta",
                    "rms_norm_eps", "tie_word_embeddings",
                    "pad_token_id", "unk_token_id", "bos_token_id", "eos_token_id",
                ):
                    if key in ckpt_cfg and ckpt_cfg[key] != getattr(cfg, key):
                        raise ValueError(
                            f"Checkpoint config mismatch on '{key}': checkpoint has {ckpt_cfg[key]}, "
                            f"current run has {getattr(cfg, key)}."
                        )

                ckpt_pretrain = ckpt.get("pretrain_mode")
                is_mode_transition = (ckpt_pretrain is not None and ckpt_pretrain != pretrain)
                if is_mode_transition:
                    print(
                        f"  [Mode Transition] Loading weights ONLY from pretrain_mode={ckpt_pretrain} "
                        f"into pretrain_mode={pretrain} (fresh SFT step=0, optimizer, LR schedule, and epoch_caps)."
                    )
                    model.load_state_dict(ckpt["model_state_dict"])
                else:
                    ckpt_tps = ckpt.get("tokens_per_step")
                    if ckpt_tps is not None and ckpt_tps != tokens_per_step:
                        if not allow_batch_change:
                            raise ValueError(
                                f"Checkpoint tokens_per_step={ckpt_tps} differs from current {tokens_per_step}. "
                                "Pass allow_batch_change=True / --allow-batch-change to rescale remaining steps."
                            )
                        prev_tokens = ckpt.get("tokens_trained", ckpt.get("step", 0) * ckpt_tps)
                        remaining_tokens = max(0, target_token_budget - prev_tokens)
                        total_steps = ckpt.get("step", 0) + math.ceil(remaining_tokens / tokens_per_step)
                        budget_cfg.total_steps = total_steps
                        pipeline.total_target_sequences = total_steps * batch_size * accum_steps

                    model.load_state_dict(ckpt["model_state_dict"])
                    if "optimizer_state_dict" in ckpt:
                        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                    loaded_scaler_state = ckpt.get("scaler_state_dict")
                    resumed_last_lr = ckpt.get("last_lr")
                    resumed_total_steps = ckpt.get("total_steps")
                    start_step = ckpt.get("step", 0)
                    tokens_trained = ckpt.get("tokens_trained", start_step * tokens_per_step)
                    non_pad_tokens_trained = ckpt.get("non_pad_tokens_trained", 0)
                    budget_cfg.resumed_step = start_step
                    budget_cfg.resumed_tokens = tokens_trained
                    if "pipeline_state" in ckpt:
                        pipeline.set_state(ckpt["pipeline_state"])
                    if "rng_state" in ckpt and ckpt["rng_state"] is not None:
                        g_rng = ckpt["rng_state"]
                        if isinstance(g_rng, torch.Tensor):
                            g_rng = g_rng.to(device="cpu", dtype=torch.uint8)
                        torch.set_rng_state(g_rng)
                    if torch.cuda.is_available() and ckpt.get("cuda_rng_state") is not None:
                        c_rng = [
                            t.to(device="cpu", dtype=torch.uint8) if isinstance(t, torch.Tensor) else t
                            for t in ckpt["cuda_rng_state"]
                        ]
                        torch.cuda.set_rng_state_all(c_rng)
                    if ckpt.get("python_rng_state") is not None:
                        random.setstate(ckpt["python_rng_state"])
                    if ckpt.get("numpy_rng_state") is not None:
                        np.random.set_state(ckpt["numpy_rng_state"])
                    print(
                        f"  Resumed at Step {start_step:,} "
                        f"({tokens_trained:,} budget tokens / {non_pad_tokens_trained:,} non-pad tokens)"
                    )
                if load_source != ckpt_path:
                    print(f"  Target Save Checkpoint: {ckpt_path.name}")

            # Print Explicit LR & Token Budget Launch Banner
            budget_cfg.print_launch_banner()

            # 8. Mixed Precision Scaler (native bfloat16 on SM80+, native float16 + GradScaler on SM75/T4)
            amp_dtype = torch.bfloat16 if (device.type == "cuda" and _cuda_supports_native_bf16()) else torch.float16
            use_amp = (device.type == "cuda")
            scaler = _make_grad_scaler(enabled=(use_amp and amp_dtype == torch.float16))
            if loaded_scaler_state is not None and scaler.is_enabled():
                scaler.load_state_dict(loaded_scaler_state)
                if not math.isfinite(float(scaler.get_scale())) or float(scaler.get_scale()) <= _MIN_GRAD_SCALE:
                    raise ValueError(
                        f"Checkpoint GradScaler scale ({scaler.get_scale()}) is <= {_MIN_GRAD_SCALE}; refusing to resume with zeroed gradients."
                    )

            if device.type == "cuda":
                cc_major, cc_minor = torch.cuda.get_device_capability(0)
                print(f"Precision:           AMP {amp_dtype} (GPU SM{cc_major}{cc_minor}, GradScaler={scaler.is_enabled()})")
            else:
                print("Precision:           Float32 FP32")
            print("=" * 105)
            print(f"{'Step':8} | {'Loss':8} | {'LR':10} | {'GradNorm':9} | {'Throughput':14} | {'Tokens Done':14} | {'Progress':9} | {'ETA':10}")
            print("-" * 105)

            model.train()
            optimizer.zero_grad()

            # FP16 GradScaler bookkeeping:
            #  - `scaler_initialized` turns True after the first scaler.scale() call (GradScaler creates
            #    its internal scale tensor lazily there; calling update() before that raises).
            #  - `consecutive_nonfinite` counts back-to-back skipped steps so a run whose forward pass
            #    keeps overflowing fails loudly instead of silently skipping forever.
            scaler_initialized = False
            consecutive_nonfinite = 0
            pending_save = False

            t_start = time.time()
            step_window_tokens = 0
            step_window_start = time.time()

            pad_id = int(tokenizer.pad_id)
            if cfg.pad_token_id != pad_id:
                raise ValueError(
                    f"Tokenizer pad_id ({pad_id}) does not match model config pad_token_id ({cfg.pad_token_id})."
                )
            prefetcher = _AsyncStepPrefetcher(
                pipeline=pipeline,
                start_step=start_step,
                total_steps=total_steps,
                batch_size=batch_size,
                accum_steps=accum_steps,
                pad_id=pad_id,
                max_seq_len=cfg.max_seq_len,
                save_every=save_every,
                pin_memory=(device.type == "cuda"),
            )

            try:
                lr_transition_from: Optional[float] = None
                lr_transition_steps = 0
                if (
                    start_step > 0
                    and start_step < total_steps
                    and resumed_last_lr is not None
                    and resumed_total_steps is not None
                    and int(resumed_total_steps) != int(total_steps)
                ):
                    raw_next_lr = get_cosine_lr(start_step, warmup_steps, total_steps, lr, min_lr)
                    if raw_next_lr > float(resumed_last_lr) * 1.10:
                        lr_transition_from = float(resumed_last_lr)
                        lr_transition_steps = min(max(10, warmup_steps // 2), max(1, total_steps - start_step))
                        print(
                            f"  [LR Resume Guard] total_steps changed ({resumed_total_steps} -> {total_steps}); "
                            f"ramping LR smoothly from {lr_transition_from:.2e} over {lr_transition_steps} steps to prevent AdamW shock."
                        )

                for step in range(start_step, total_steps):
                    curr_lr = get_cosine_lr(step, warmup_steps, total_steps, lr, min_lr)
                    if lr_transition_from is not None and step < start_step + lr_transition_steps:
                        alpha = float(step - start_step + 1) / float(lr_transition_steps)
                        curr_lr = lr_transition_from + alpha * (curr_lr - lr_transition_from)
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = curr_lr

                    prefetched = prefetcher.next_step()
                    if prefetched is None:
                        break
                    _, micro_batches, step_non_pad, step_pipeline_state = prefetched

                    accum_loss = 0.0
                    non_finite_micro = False
                    micro_valid_counts = [
                        int((mb[1][..., 1:] != -100).sum().item()) if mb[1].size(-1) > 1 else 0
                        for mb in micro_batches
                    ]
                    total_valid_tokens = sum(micro_valid_counts)
                    if total_valid_tokens == 0:
                        optimizer.zero_grad(set_to_none=True)
                        print(f"  [Empty Target Guard] Step {step + 1} had 0 valid supervised tokens; skipping optimizer update.")
                        if (step + 1) % save_every == 0 or (step + 1) == total_steps:
                            checkpoint_payload = {
                                "step": step + 1,
                                "total_steps": total_steps,
                                "last_lr": curr_lr,
                                "tokens_trained": tokens_trained,
                                "non_pad_tokens_trained": non_pad_tokens_trained,
                                "tokens_per_step": tokens_per_step,
                                "budget_mult": b_mult,
                                "pretrain_mode": pretrain,
                                "web_tokens": web_tokens,
                                "loss": 0.0,
                                "config": cfg.__dict__,
                                "model_config": cfg.__dict__,
                                "model_state_dict": model.state_dict(),
                                "optimizer_state_dict": optimizer.state_dict(),
                                "pipeline_state": step_pipeline_state if step_pipeline_state is not None else pipeline.get_state(),
                                "rng_state": torch.get_rng_state(),
                                "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                                "python_rng_state": random.getstate(),
                                "numpy_rng_state": np.random.get_state(),
                            }
                            if scaler.is_enabled():
                                checkpoint_payload["scaler_state_dict"] = scaler.state_dict()
                            _atomic_torch_save(checkpoint_payload, ckpt_path)
                            print(f"  [Checkpoint Saved] -> {ckpt_path.name} (Step {step + 1:,}, Empty-target skip)")
                        continue

                    for micro_step, mb in enumerate(micro_batches):
                        x_cpu, y_cpu = mb[0], mb[1]
                        d_cpu = mb[2] if len(mb) == 3 else None
                        mb_valid = micro_valid_counts[micro_step]
                        if mb_valid == 0:
                            continue
                        mb_weight = mb_valid / total_valid_tokens
                        x = x_cpu.to(device, non_blocking=(device.type == "cuda"))
                        y = y_cpu.to(device, non_blocking=(device.type == "cuda"))
                        d = d_cpu.to(device, non_blocking=(device.type == "cuda")) if d_cpu is not None else None

                        with _amp_autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            _, loss, _ = model(x, targets=y, doc_ids=d)
                            loss = loss * mb_weight

                        if not torch.isfinite(loss):
                            non_finite_micro = True
                            optimizer.zero_grad(set_to_none=True)
                            print(f"  [NaN/Inf Guard] Non-finite loss detected at step {step + 1}, micro_step {micro_step}. Skipping entire optimizer step.")
                            break

                        if use_amp and amp_dtype == torch.float16:
                            scaler.scale(loss).backward()
                            scaler_initialized = True
                        else:
                            loss.backward()

                        accum_loss += loss.item()
                        step_window_tokens += int(y.numel())

                    if non_finite_micro or not math.isfinite(accum_loss):
                        optimizer.zero_grad(set_to_none=True)
                        consecutive_nonfinite += 1
                        if (step + 1) % save_every == 0 or (step + 1) == total_steps:
                            pending_save = True
                        # A bare scaler.update() here is invalid: no unscale_()/step() ran this iteration,
                        # so GradScaler has no recorded inf checks and raises AssertionError. Instead we
                        # explicitly back the loss scale off by GradScaler's own backoff factor.
                        if scaler.is_enabled() and scaler_initialized:
                            next_scale = float(scaler.get_scale() * scaler.get_backoff_factor())
                            if not math.isfinite(next_scale) or next_scale <= _MIN_GRAD_SCALE:
                                raise RuntimeError(
                                    f"GradScaler scale underflowed to {next_scale} (<= {_MIN_GRAD_SCALE}) at step {step + 1}; "
                                    "aborting instead of silently zeroing gradients."
                                )
                            scaler.update(new_scale=next_scale)
                        if consecutive_nonfinite >= max_consecutive_nonfinite_steps:
                            raise RuntimeError(
                                f"{consecutive_nonfinite} consecutive optimizer steps produced a non-finite loss "
                                f"(last at step {step + 1}). The forward pass itself is diverging; lowering the "
                                "loss scale cannot fix this. Inspect LR, data, or precision before resuming "
                                "from the last saved checkpoint."
                            )
                        continue

                    step_skipped = False
                    if use_amp and amp_dtype == torch.float16:
                        prev_scale = float(scaler.get_scale())
                        if not math.isfinite(prev_scale) or prev_scale <= _MIN_GRAD_SCALE:
                            raise RuntimeError(
                                f"GradScaler scale underflowed to {prev_scale} (<= {_MIN_GRAD_SCALE}) at step {step + 1}."
                            )
                        scaler.unscale_(optimizer)
                        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                        grad_is_finite = math.isfinite(float(grad_norm))
                        scaler.step(optimizer)
                        scaler.update()
                        new_scale = float(scaler.get_scale())
                        if not math.isfinite(new_scale) or new_scale <= _MIN_GRAD_SCALE:
                            raise RuntimeError(
                                f"GradScaler scale underflowed to {new_scale} (<= {_MIN_GRAD_SCALE}) after step {step + 1}."
                            )
                        step_skipped = (not grad_is_finite) or (new_scale < prev_scale)
                    else:
                        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                        grad_is_finite = math.isfinite(float(grad_norm))
                        if grad_is_finite:
                            optimizer.step()
                        else:
                            step_skipped = True

                    optimizer.zero_grad(set_to_none=True)

                    if step_skipped:
                        consecutive_nonfinite += 1
                        if (step + 1) % save_every == 0 or (step + 1) == total_steps:
                            pending_save = True
                        print(
                            f"  [Gradient Overflow/NaN Guard] Step {step + 1} skipped by optimizer "
                            f"(grad_norm={float(grad_norm)} | consecutive={consecutive_nonfinite}/{max_consecutive_nonfinite_steps})."
                        )
                        if consecutive_nonfinite >= max_consecutive_nonfinite_steps:
                            raise RuntimeError(
                                f"{consecutive_nonfinite} consecutive optimizer steps were skipped due to non-finite "
                                f"loss or gradients (last at step {step + 1}). Inspect LR, data, or precision before resuming."
                            )
                        continue

                    consecutive_nonfinite = 0
                    tokens_trained += tokens_per_step
                    non_pad_tokens_trained += step_non_pad

                    if (step + 1) % log_every == 0 or (step + 1) == total_steps:
                        now = time.time()
                        elapsed_window = now - step_window_start
                        tok_per_sec = (step_window_tokens / elapsed_window) if elapsed_window > 0 else 0.0
                        pct_done = ((step + 1) / total_steps) * 100.0
                        remaining_steps = total_steps - (step + 1)
                        eta_sec = (remaining_steps * tokens_per_step / tok_per_sec) if tok_per_sec > 0 else 0
                        eta_str = f"{int(eta_sec // 60)}m {int(eta_sec % 60):02d}s"

                        print(
                            f"{step + 1:8,d} | {accum_loss:8.4f} | {curr_lr:10.2e} | {float(grad_norm):9.4f} | "
                            f"{tok_per_sec:10.1f} tok/s | {tokens_trained:14,d} | {pct_done:8.1f}% | {eta_str:10}"
                        )
                        step_window_tokens = 0
                        step_window_start = time.time()

                    # Checkpointing (atomic write + exact step_pipeline_state + GradScaler + weight-only milestones)
                    if pending_save or (step + 1) % save_every == 0 or (step + 1) == total_steps:
                        pending_save = False
                        checkpoint_payload = {
                            "step": step + 1,
                            "total_steps": total_steps,
                            "last_lr": curr_lr,
                            "tokens_trained": tokens_trained,
                            "non_pad_tokens_trained": non_pad_tokens_trained,
                            "tokens_per_step": tokens_per_step,
                            "budget_mult": b_mult,
                            "pretrain_mode": pretrain,
                            "web_tokens": web_tokens,
                            "loss": accum_loss,
                            "config": cfg.__dict__,
                            "model_config": cfg.__dict__,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "pipeline_state": step_pipeline_state if step_pipeline_state is not None else pipeline.get_state(),
                            "rng_state": torch.get_rng_state(),
                            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                            "python_rng_state": random.getstate(),
                            "numpy_rng_state": np.random.get_state(),
                        }
                        if scaler.is_enabled():
                            checkpoint_payload["scaler_state_dict"] = scaler.state_dict()
                        _atomic_torch_save(checkpoint_payload, ckpt_path)
                        print(f"  [Checkpoint Saved] -> {ckpt_path.name} (Step {step + 1:,}, Loss {accum_loss:.4f})")

                        milestone_targets = set(milestone_steps) if milestone_steps else {7500, 10000, 15000, 20000}
                        if (step + 1) in milestone_targets or (step + 1) % 2500 == 0 or (step + 1) == total_steps:
                            milestone_path = ckpt_path.with_name(f"{ckpt_path.stem}_step_{step + 1}{ckpt_path.suffix}")
                            milestone_payload = {
                                "step": step + 1,
                                "tokens_trained": tokens_trained,
                                "non_pad_tokens_trained": non_pad_tokens_trained,
                                "tokens_per_step": tokens_per_step,
                                "budget_mult": b_mult,
                                "pretrain_mode": pretrain,
                                "web_tokens": web_tokens,
                                "loss": accum_loss,
                                "config": cfg.__dict__,
                                "model_config": cfg.__dict__,
                                "model_state_dict": model.state_dict(),
                            }
                            _atomic_torch_save(milestone_payload, milestone_path)
                            print(f"  [Milestone Checkpoint Archived] -> {milestone_path.name}")

                        if backup_dir:
                            try:
                                dest = backup_dir / ckpt_path.name
                                _atomic_copy(ckpt_path, dest)
                                print(f"  --> [Cloud Auto-Backup] Mirrored to: {dest}")
                            except Exception as e:
                                print(f"  --> [Cloud Auto-Backup Warning] Could not mirror to {backup_dir}: {e}")
            finally:
                prefetcher.stop()

            total_time = time.time() - t_start
            print("-" * 105)
            print(f"Clean Training Run Completed in {int(total_time // 60)}m {int(total_time % 60):02d}s!")
            final_path = ckpt_path if ckpt_path.exists() else (load_source if load_source is not None else ckpt_path)
            if final_path.exists():
                print(f"Final Checkpoint: {final_path} ({final_path.stat().st_size / (1024*1024):.2f} MB)")
            else:
                print(f"Final Checkpoint: (none written — start_step={start_step} >= total_steps={total_steps})")
            print("=" * 105)
            return final_path

        finally:
            cls._set_windows_sleep_state(False)

    @classmethod
    def load_model(cls, checkpoint_path: Path, device: Optional[torch.device] = None) -> Tuple[ArisLM, int]:
        """Loads ArisLM and returns (model, cumulative_step)."""
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        config = ArisConfig.from_checkpoint(checkpoint)

        actual_sd_elements = sum(v.numel() for v in checkpoint["model_state_dict"].values())
        expected_sd_elements = config.expected_state_dict_count()
        if actual_sd_elements != expected_sd_elements:
            raise ValueError(
                f"Checkpoint state_dict count mismatch: actual {actual_sd_elements} != expected {expected_sd_elements}"
            )

        model = ArisLM(config)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        return model, checkpoint.get("step", 0)
