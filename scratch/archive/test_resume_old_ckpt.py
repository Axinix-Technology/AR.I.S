import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from aris.tokenizer.bpe_tokenizer import ArisTokenizer
from aris.data.pipeline_v2 import ArisDataPipelineV2
from aris.configs.model_config import ArisConfig
from aris.models.aris_lm import ArisLM

ckpt_path = Path("models/aris_lm_clean_gen3_15x.pt")
print(f"Loading checkpoint from: {ckpt_path}")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

step = ckpt.get("step", 0)
print(f"Checkpoint Step: {step}")

# Check pipeline_state
p_state = ckpt.get("pipeline_state", {})
print(f"Original checkpoint pipeline_state keys: {list(p_state.keys())}")

# Initialize tokenizer and pipeline
tok_path = Path("models/aris_bpe_tokenizer_v3.json")
if not tok_path.exists():
    tok_path = Path("models/aris_bpe_tokenizer.json")
tokenizer = ArisTokenizer.load(tok_path)

pipeline = ArisDataPipelineV2(tokenizer=tokenizer, max_seq_len=1024, seed=42)
pipeline.set_state(p_state)

restored_data_state = pipeline.get_state()
print(f"Data-state keys after set_state: {list(restored_data_state.keys())}")
print(f"Target skip: {pipeline.target_skip}")
print(f"Synthetic tokens yielded: {pipeline.synthetic_tokens_yielded}")
print(f"Total tokens yielded: {pipeline.total_tokens_yielded}")
print(f"Synthetic RNG sample: {pipeline.synthetic_gen.rng.random()}")
print("Successfully loaded old checkpoint through resume path!")
