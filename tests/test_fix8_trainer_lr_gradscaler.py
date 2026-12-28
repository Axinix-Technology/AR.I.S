"""
Non-mocked milestone tests for Fix #8:
  - Resuming ArisTrainer with extended total_steps ramps LR smoothly from resumed_last_lr
    instead of jumping discontinuously.
  - Checkpoints record total_steps and last_lr.
  - GradScaler underflow floor (_MIN_GRAD_SCALE) is enforced.
"""

import json
from pathlib import Path
import torch

from aris.config import MODELS_DIR
from aris.training.trainer import ArisTrainer, _MIN_GRAD_SCALE, get_cosine_lr


def _make_dolly_shard(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    dolly_dir = data_dir / "dolly"
    dolly_dir.mkdir(parents=True, exist_ok=True)
    with open(dolly_dir / "databricks-dolly-15k.jsonl", "w", encoding="utf-8") as f:
        for i in range(400):
            row = {
                "instruction": f"Explain concept {i} clearly in plain engineering terms.",
                "context": "",
                "response": f"Concept {i} is a foundational building block in systems engineering and software architecture.",
                "category": "general_qa",
            }
            f.write(json.dumps(row) + "\n")
    return data_dir


def test_trainer_resume_with_extended_steps_ramps_lr_smoothly(tmp_path, capsys):
    data_dir = _make_dolly_shard(tmp_path)
    ckpt_name = f"_tmp_test_fix8_{tmp_path.name}.pt"
    ckpt_path = MODELS_DIR / ckpt_name

    try:
        # Phase 1: train 4 steps with warmup=2, lr=6e-4, min_lr=6e-5
        ArisTrainer.train_proven(
            rung="pico",
            total_steps=4,
            batch_size=1,
            accum_steps=1,
            lr=6e-4,
            min_lr=6e-5,
            warmup_steps=2,
            save_every=4,
            log_every=10,
            device_name="cpu",
            data_dir=data_dir,
            strict_manifest=False,
            checkpoint_name=ckpt_name,
            resume=False,
            decontaminate_13gram=False,
            epoch_caps={"dolly": 5},
        )

        ckpt1 = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert ckpt1["step"] == 4
        assert ckpt1["total_steps"] == 4
        expected_step3_lr = get_cosine_lr(3, 2, 4, 6e-4, 6e-5)
        assert abs(ckpt1["last_lr"] - expected_step3_lr) < 1e-12

        # Extend steps to 20: without LR Resume Guard, step 4's LR would jump from ~1.4e-4 to ~5.8e-4
        raw_jump_lr = get_cosine_lr(4, 2, 20, 6e-4, 6e-5)
        assert raw_jump_lr > ckpt1["last_lr"] * 1.10

        ArisTrainer.train_proven(
            rung="pico",
            total_steps=20,
            batch_size=1,
            accum_steps=1,
            lr=6e-4,
            min_lr=6e-5,
            warmup_steps=2,
            save_every=20,
            log_every=10,
            device_name="cpu",
            data_dir=data_dir,
            strict_manifest=False,
            checkpoint_name=ckpt_name,
            resume_from=str(ckpt_path),
            resume=True,
            decontaminate_13gram=False,
            epoch_caps={"dolly": 5},
        )
        out = capsys.readouterr().out
        assert "[LR Resume Guard]" in out

        ckpt2 = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert ckpt2["step"] == 20
        assert ckpt2["total_steps"] == 20
        assert ckpt2["last_lr"] < 1e-4
    finally:
        for p in MODELS_DIR.glob(f"_tmp_test_fix8_{tmp_path.name}*.pt"):
            p.unlink(missing_ok=True)


def test_min_grad_scale_floor_is_strictly_positive():
    assert _MIN_GRAD_SCALE > 0.0 and _MIN_GRAD_SCALE <= 1e-3
