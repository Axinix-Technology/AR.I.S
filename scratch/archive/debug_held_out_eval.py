import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from aris.tokenizer.bpe_tokenizer import ArisTokenizer
from aris.configs.model_config import ArisConfig
from aris.models.aris_lm import ArisLM
from aris.data.synthetic_stream import SyntheticStreamGenerator

tok_path = Path("models/aris_bpe_tokenizer_v3.json" if Path("models/aris_bpe_tokenizer_v3.json").exists() else "models/aris_bpe_tokenizer.json")
tokenizer = ArisTokenizer.load(tok_path)

ckpt_path = Path("models/aris_lm_clean_gen3_15x.pt")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
cfg = ArisConfig(**ckpt["config"])
model = ArisLM(cfg)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

gen = SyntheticStreamGenerator(seed=42 + 9999)

print("=" * 80)
print("HELD-OUT EVAL DEBUG: 5 TRIALS INSPECTION")
print("=" * 80)

for t_idx in range(4):
    for trial in range(2 if t_idx < 1 else 1):
        prompt, target_val, distractors = gen.generate_held_out_sample(t_idx)

        # How target and distractors are encoded:
        target_toks_space = tokenizer.encode(" " + target_val, add_special_tokens=False)
        target_toks_bare = tokenizer.encode(target_val, add_special_tokens=False)

        dist_toks = [(d, tokenizer.encode(" " + d, add_special_tokens=False)) for d in distractors]

        # Raw prompt vs ChatML prompt:
        prompt_raw_ids = tokenizer.encode(prompt, add_special_tokens=False)
        chatml_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        chatml_ids = tokenizer.encode(chatml_prompt, add_special_tokens=False)

        print(f"\n[Template H{t_idx+1}] Trial {trial+1}:")
        print(f"  Prompt text: '{prompt}'")
        print(f"  Target Value: '{target_val}'")
        print(f"    Target encoded with space: {target_toks_space} -> {[tokenizer.decode([t]) for t in target_toks_space]}")
        print(f"    Target encoded bare:       {target_toks_bare} -> {[tokenizer.decode([t]) for t in target_toks_bare]}")
        print(f"  Distractors: {dist_toks}")

        # Model forward on RAW prompt:
        toks_tensor = torch.tensor([prompt_raw_ids])
        with torch.no_grad():
            logits, _, _ = model(toks_tensor)
            last_logits = logits[0, -1, :]
            probs = F.softmax(last_logits, dim=-1)
            top5_probs, top5_ids = torch.topk(probs, 5)

        print(f"  Raw prompt last 10 tokens: {prompt_raw_ids[-10:]} -> {[tokenizer.decode([t]) for t in prompt_raw_ids[-10:]]}")
        print(f"  Raw prompt top-5 predictions: {[(t.item(), tokenizer.decode([t.item()]), f'{p.item()*100:.2f}%') for t, p in zip(top5_ids, top5_probs)]}")

        # Model forward on ChatML prompt:
        toks_chatml = torch.tensor([chatml_ids])
        with torch.no_grad():
            logits_c, _, _ = model(toks_chatml)
            last_logits_c = logits_c[0, -1, :]
            probs_c = F.softmax(last_logits_c, dim=-1)
            top5_probs_c, top5_ids_c = torch.topk(probs_c, 5)

        print(f"  ChatML prompt last 6 tokens: {chatml_ids[-6:]} -> {[tokenizer.decode([t]) for t in chatml_ids[-6:]]}")
        print(f"  ChatML prompt top-5 predictions: {[(t.item(), tokenizer.decode([t.item()]), f'{p.item()*100:.2f}%') for t, p in zip(top5_ids_c, top5_probs_c)]}")
