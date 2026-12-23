# Kaggle Cloud GPU Training Guide (30 Hours/Week Free)

## 1. Overview
Kaggle provides **30 hours per week of free Dual Nvidia T4 or P100 GPUs**, 30 GB of RAM, and 73 GB of disk space. Because AR.I.S automatically detects CUDA (`torch.device("cuda")`), training on Kaggle runs **30x to 50x faster** than on a consumer laptop CPU, with zero heat or fan noise on your local machine.

---

## 2. Kaggle Notebook Setup

1. Go to [kaggle.com/code](https://www.kaggle.com/code) and click **"New Notebook"**.
2. In the right-hand **Notebook Options** panel:
   - **Accelerator**: Select **GPU T4 x 2** (or GPU P100).
   - **Internet**: Toggle to **ON** (Required to clone your repository and pull datasets).

---

## 3. Kaggle Execution Cells (Step by Step)

### Cell 1: Clone Repository & Install Dependencies
```bash
!git clone https://github.com/Axinix-Technology/AR.I.S.git
%cd AR.I.S
!pip install -r requirements.txt
!mkdir -p /kaggle/temp/aris_data /kaggle/working/aris_backups models workspace
```

### Cell 2: (Optional) Set `HF_TOKEN` & Download Foundation + Raw Web Datasets
> [!WARNING]
> **Do NOT** upload your local `.env` file (`SECRET_KEY`, `MYSQL_PASSWORD`, etc.) to Kaggle or commit it to Git. On Kaggle, only `HF_TOKEN` is useful (for higher Hugging Face download rate limits), and it should be stored in **Add-ons → Secrets** as `HF_TOKEN`.

```python
# In Kaggle, load HF_TOKEN from Kaggle Secrets if configured:
import os
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    pass
```

```bash
# Downloads held-out/foundation corpora + 1 FineWeb-Edu 10BT raw web Parquet shard directly into /kaggle/temp/aris_data
# (Includes automatic fallback to the HF Dataset Server Parquet API if any resolve/main shard returns 404)
!python scratch/download_expanded_datasets.py --data-dir /kaggle/temp/aris_data --no-ud --web-shards 1
```

### Cell 3: (Optional) Bring Your Checkpoint or Custom Chat
If you want to continue from your laptop's current checkpoint:
1. On the right sidebar, click **"Add Input"** $\to$ **"Upload"** $\to$ select your `aris_lm_clean_small_10x.pt` (or `aris_lm_clean_gen3_15x.pt`).
2. Copy it into the project folder:
```bash
!cp /kaggle/input/<dataset-name>/aris_lm_clean_small_10x.pt models/
```

### Cell 4: Launch Blazing-Fast GPU Training
On a T4 GPU, batch sizes can be increased to 16 with zero accumulation delay:
```bash
# Direct raw web token causal pretraining (3,400 steps, datasets in /kaggle/temp/aris_data, backups in /kaggle/working/aris_backups):
!python run.py train-lm --rung gen3 --web-tokens --steps 3400 --batch-size 8 --accum-steps 4 --log-every 50 --save-every 500 --data-dir /kaggle/temp/aris_data --backup-dir /kaggle/working/aris_backups
```

### Cell 5: Evaluate the Milestone Scorecard
```bash
!python run.py eval --samples 5
```

### Cell 6: Prepare the Trained Model for 1-Click Download
Kaggle automatically mirrors checkpoints to `/kaggle/working/aris_backups/` when `--backup-dir /kaggle/working/aris_backups` is set (or via auto-detection):
```bash
!ls -lh /kaggle/working/aris_backups/
```

---

## 4. How to Download the `.pt` File from Kaggle to Your Laptop

1. In the right-hand panel under **Output** (`/kaggle/working/aris_backups/`), find `aris_lm_clean_small_10x.pt` (or `aris_lm_clean_gen3_15x.pt`).
2. Click the three dots (`...`) next to the file name.
3. Click **"Download"**.
4. Move the downloaded file into your laptop's `AR.I.S/models/aris_lm_checkpoint.pt`.

Now you can chat with your newly trained model 100% locally and offline on your laptop!
