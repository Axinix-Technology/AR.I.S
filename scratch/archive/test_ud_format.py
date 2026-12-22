import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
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

sentences = [
    "Drink clean water .",
    "Gardeners water flowers .",
]

for s in sentences:
    p = f"Sentence: {s}\nProvide the Universal POS tags for each word."
    chatml = f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"
    inp = tok.encode(chatml, add_special_tokens=False)
    
    gen = list(inp)
    for _ in range(12):
        with torch.no_grad():
            logits, _, _ = model(torch.tensor([gen]))
        next_tok = torch.argmax(logits[0, -1, :]).item()
        gen.append(next_tok)
        if next_tok in [5, 2]:
            break
        
    out = tok.decode(gen[len(inp):]).strip()
    print(f"Sentence: \"{s}\"")
    print(f"Model Output: {repr(out)}")
