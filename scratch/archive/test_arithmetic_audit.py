import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from aris.tokenizer.bpe_tokenizer import ArisTokenizer
from aris.models.aris_lm import ArisLM
from aris.configs.model_config import ArisConfig

tok_path = Path("models/aris_bpe_tokenizer_v3.json" if Path("models/aris_bpe_tokenizer_v3.json").exists() else "models/aris_bpe_tokenizer.json")
tok = ArisTokenizer.load(tok_path)

ckpt_path = Path("models/aris_lm_clean_gen3_15x.pt")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model = ArisLM(ArisConfig(**ckpt["config"]))
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

def score_candidate(model, prompt_ids, cand_text, tokenizer):
    cand_toks = tokenizer.encode(" " + cand_text, add_special_tokens=False)
    seq = prompt_ids + cand_toks
    inp = torch.tensor([seq[:-1]])
    with torch.no_grad():
        logits, _, _ = model(inp)
    cand_logits = logits[0, len(prompt_ids)-1 : len(prompt_ids)-1 + len(cand_toks), :]
    log_probs = F.log_softmax(cand_logits, dim=-1)
    target_tensor = torch.tensor(cand_toks)
    token_log_probs = log_probs[torch.arange(len(cand_toks)), target_tensor]
    return token_log_probs.sum().item()

test_cases = [
    # 1. Single digit / small addition
    ("What is 5 + 5?", "10", ["5", "15", "8", "12"]),
    ("What is 10 + 10?", "20", ["10", "30", "15", "100"]),
    ("What is 7 + 8?", "15", ["7", "8", "14", "16"]),
    
    # 2. 2-digit addition (requiring carrying)
    ("What is 37 + 14?", "51", ["37", "14", "41", "52"]),
    ("What is 48 + 25?", "73", ["48", "25", "63", "72"]),
    ("What is 63 + 19?", "82", ["63", "19", "72", "81"]),
    
    # 3. Subtraction
    ("What is 20 - 7?", "13", ["20", "7", "14", "12"]),
    ("What is 55 - 18?", "37", ["55", "18", "47", "36"]),
]

print("=" * 80)
print("ARITHMETIC SHORTCUT AUDIT ON STEP-5000 CHECKPOINT (WITH FIXED SCORING)")
print("=" * 80)

fc_hits = 0
for q, target, distractors in test_cases:
    prompt = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
    p_ids = tok.encode(prompt, add_special_tokens=False)
    
    # 1. Sequence Log-Likelihood of target vs distractors
    tgt_score = score_candidate(model, p_ids, target, tok)
    dist_scores = [(d, score_candidate(model, p_ids, d, tok)) for d in distractors]
    
    # Forced-choice: target score > all distractors
    fc_pass = all(tgt_score > ds[1] for ds in dist_scores)
    if fc_pass:
        fc_hits += 1
        
    # 2. Autoregressive generation (first 8 tokens)
    gen_tokens = list(p_ids)
    for _ in range(8):
        with torch.no_grad():
            logits, _, _ = model(torch.tensor([gen_tokens]))
        next_tok = torch.argmax(logits[0, -1, :]).item()
        gen_tokens.append(next_tok)
        if next_tok in [5, 2]:
            break
    gen_text = tok.decode(gen_tokens[len(p_ids):]).strip()
    
    print(f"Query: \"{q}\"")
    print(f"  Target: \"{target}\" (Log-Likelihood Score: {tgt_score:.2f})")
    print(f"  Distractors: {[(d, f'{s:.2f}') for d, s in dist_scores]}")
    print(f"  Forced-Choice vs In-Context/Prompt Distractors: {'PASS' if fc_pass else 'FAIL (Shortcut / Echo Preferred)'}")
    print(f"  Autoregressive Output: \"{gen_text}\"")
    print()

total = len(test_cases)
print(f"Forced-Choice Accuracy on Arithmetic: {fc_hits}/{total} ({fc_hits/total*100:.1f}%) [Chance: 20.0%]")
