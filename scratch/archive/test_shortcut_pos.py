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

def score_tag(model, prompt_ids, target_tag, tokenizer):
    cand_toks = tokenizer.encode(target_tag, add_special_tokens=False)
    seq = prompt_ids + cand_toks
    inp = torch.tensor([seq[:-1]])
    with torch.no_grad():
        logits, _, _ = model(inp)
    cand_logits = logits[0, len(prompt_ids)-1 : len(prompt_ids)-1 + len(cand_toks), :]
    log_probs = F.log_softmax(cand_logits, dim=-1)
    target_tensor = torch.tensor(cand_toks)
    token_log_probs = log_probs[torch.arange(len(cand_toks)), target_tensor]
    return token_log_probs.sum().item()

# Disambiguation pairs: Same surface word used in its primary vs shifted syntactic role
test_pairs = [
    # Pair 1: "book" (Canonical NOUN vs Imperative VERB)
    {
        "word": "book",
        "sentence_canonical": "She borrowed a fascinating book from the library.",
        "tag_canonical": "NOUN",
        "sentence_shifted": "Please book a table for dinner tonight.",
        "tag_shifted": "VERB",
    },
    # Pair 2: "water" (Canonical NOUN vs Finite VERB)
    {
        "word": "water",
        "sentence_canonical": "Drink a glass of clean water every day.",
        "tag_canonical": "NOUN",
        "sentence_shifted": "The gardeners water the flowers every morning.",
        "tag_shifted": "VERB",
    },
    # Pair 3: "well" (Canonical ADV vs Physical NOUN)
    {
        "word": "well",
        "sentence_canonical": "The students prepared well for the exam.",
        "tag_canonical": "ADV",
        "sentence_shifted": "The villagers drew fresh water from the stone well.",
        "tag_shifted": "NOUN",
    },
    # Pair 4: "run" (Canonical VERB vs Sports/Duration NOUN)
    {
        "word": "run",
        "sentence_canonical": "The children run across the field.",
        "tag_canonical": "VERB",
        "sentence_shifted": "She went for a long morning run in the park.",
        "tag_shifted": "NOUN",
    },
]

print("=" * 80)
print("SHORTCUT AUDIT STEP 2: POS SYNTACTIC DISAMBIGUATION (TREE PARSING VS DICTIONARY)")
print("=" * 80)

candidate_tags = ["NOUN", "VERB", "ADJ", "ADV", "PRON", "DET"]

for item in test_pairs:
    w = item["word"]
    print(f"\n--- Testing Target Word: '{w.upper()}' ---")
    
    # 1. Test Canonical Sentence
    s_canon = item["sentence_canonical"]
    expected_canon = item["tag_canonical"]
    q_canon = f"Sentence: {s_canon}\nWhat is the Universal POS tag of the word '{w}' in this sentence?"
    prompt_canon = f"<|im_start|>user\n{q_canon}<|im_end|>\n<|im_start|>assistant\n"
    p_canon_ids = tok.encode(prompt_canon, add_special_tokens=False)
    
    canon_scores = {tag: score_tag(model, p_canon_ids, " " + tag, tok) for tag in candidate_tags}
    best_canon = max(canon_scores, key=canon_scores.get)
    
    print(f"[Canonical Role] Sentence: \"{s_canon}\"")
    print(f"  Expected: {expected_canon} | Model Best: {best_canon}")
    print(f"  Scores: {[(t, f'{s:.2f}') for t, s in sorted(canon_scores.items(), key=lambda x: -x[1])[:4]]}")
    
    # 2. Test Shifted Syntactic Role
    s_shift = item["sentence_shifted"]
    expected_shift = item["tag_shifted"]
    q_shift = f"Sentence: {s_shift}\nWhat is the Universal POS tag of the word '{w}' in this sentence?"
    prompt_shift = f"<|im_start|>user\n{q_shift}<|im_end|>\n<|im_start|>assistant\n"
    p_shift_ids = tok.encode(prompt_shift, add_special_tokens=False)
    
    shift_scores = {tag: score_tag(model, p_shift_ids, " " + tag, tok) for tag in candidate_tags}
    best_shift = max(shift_scores, key=shift_scores.get)
    
    print(f"[Shifted Role]   Sentence: \"{s_shift}\"")
    print(f"  Expected: {expected_shift} | Model Best: {best_shift}")
    print(f"  Scores: {[(t, f'{s:.2f}') for t, s in sorted(shift_scores.items(), key=lambda x: -x[1])[:4]]}")
    
    # Check if model adapted or took the unigram dictionary shortcut:
    if best_canon == expected_canon and best_shift == expected_shift:
        print("  RESULT: SUCCESS (Contextual Syntax Parsing)")
    elif best_canon == best_shift:
        print(f"  RESULT: SHORTCUT DETECTED (Static Unigram Dictionary: always '{best_canon}')")
    else:
        print("  RESULT: INCONCLUSIVE / CONFUSED")
