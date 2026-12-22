"""
Kaggle GPU Automated Resumption Script for AR.I.S Gen 3 (Resuming from Step 5,000)
---------------------------------------------------------------------------------
Prepares environment, restores checkpoint, prints explicit budget accounting,
and executes training with guaranteed milestone checkpoints at 7.5k, 10k, 15k, 20k.
"""

import os
import sys
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

def prepare_and_resume():
    print("=" * 95)
    print("AR.I.S GEN 3 — KAGGLE CLOUD GPU RESUMPTION ENGINE (FROM STEP 5,000)")
    print("=" * 95)

    models_dir = BASE_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Locate Step 5,000 Checkpoint
    target_ckpt = models_dir / "aris_lm_clean_gen3_15x.pt"
    
    # Check common Kaggle input mount locations if not already in models/
    kaggle_input = Path("/kaggle/input")
    if not target_ckpt.exists() and kaggle_input.exists():
        candidates = list(kaggle_input.rglob("aris_lm_clean_gen3_15x*.pt")) + list(kaggle_input.rglob("aris_lm_checkpoint*.pt"))
        if candidates:
            src = candidates[0]
            print(f"Discovered Kaggle input checkpoint: {src}")
            print(f"Copying to: {target_ckpt}...")
            shutil.copy2(src, target_ckpt)
        else:
            print("Notice: No checkpoint found in /kaggle/input/. Checking models/ directory...")

    if not target_ckpt.exists():
        print(f"Error: Step 5,000 checkpoint not found at {target_ckpt}.")
        print("Please place 'aris_lm_clean_gen3_15x.pt' in the models/ folder or upload as a Kaggle dataset.")
        sys.exit(1)

    print(f"Step 5,000 Checkpoint Verified: {target_ckpt} ({target_ckpt.stat().st_size / (1024*1024):.1f} MB)")

    # 2. Launch Resumed Training Command
    launch_cmd = (
        f"python run.py train-lm "
        f"--rung gen3 "
        f"--budget-mult 15.0 "
        f"--batch-size 8 "
        f"--accum-steps 4 "
        f"--lr 6e-4 "
        f"--min-lr 6e-5 "
        f"--warmup-steps 500 "
        f"--resume-from {target_ckpt} "
        f"--checkpoint-name aris_lm_clean_gen3_15x.pt "
        f"--milestone-steps 7500,10000,15000,20000 "
        f"--log-every 50 "
        f"--save-every 500"
    )

    print("-" * 95)
    print("Executing launch command:")
    print(launch_cmd)
    print("-" * 95)

    ret = os.system(launch_cmd)
    if ret != 0:
        print(f"Training exited with code {ret}")
        sys.exit(ret)

if __name__ == "__main__":
    prepare_and_resume()
