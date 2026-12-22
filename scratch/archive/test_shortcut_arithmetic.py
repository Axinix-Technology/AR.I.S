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

queries = [
    # Story math
    "Janet has 5 apples. She buys 5 more apples. How many apples does Janet have now?",
    "Tom has 12 marbles. He gives 4 marbles to his friend. How many marbles does Tom have left?",
    
    # Prompt leading to calculation token
    "Janet has 5 apples and buys 5 more. 5 + 5 = ",
    "Calculate the sum: 37 + 14 = ",
]

print("=" * 80)
print("CHAIN-OF-THOUGHT & EQUATION TESTS")
print("=" * 80)

for q in queries:
    prompt = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
    tokens = torch.tensor([tok.encode(prompt, add_special_tokens=False)])
    with torch.no_grad():
        logits, _, _ = model(tokens)
        probs = F.softmax(logits[0, -1, :], dim=-1)
        top5_probs, top5_ids = torch.topk(probs, 5)
    print(f"Query: {q}")
    preds = [(tok.decode([t.item()]), f"{p.item()*100:.2f}%") for t, p in zip(top5_ids, top5_probs)]
    print(f"  Top-5: {preds}")
    print()
