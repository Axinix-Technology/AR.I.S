"""
Empirical Relational Deduction & Multi-Hop Kinship Test
Tests Gen 3 (Step 5,000, 163.8M tokens) on:
  1. Direct (1-hop)
  2. 2-hop deduction
  3. 4-8 hop multi-chain deduction
"""

import sys
from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from aris.tokenizer.bpe_tokenizer import ArisTokenizer
from aris.models.aris_lm import ArisLM
from aris.configs.model_config import ArisConfig
from aris.inference.generation import ArisInferenceEngine

def run_tests():
    device = torch.device("cpu")
    tok_path = BASE_DIR / "models/aris_bpe_tokenizer_v3.json"
    ckpt_path = BASE_DIR / "models/aris_lm_clean_gen3_15x.pt"

    tokenizer = ArisTokenizer.load(tok_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ArisConfig(**ckpt["config"])
    model = ArisLM(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_cases = [
        {
            "tier": "Test 1: Direct (1-Hop)",
            "context": "Mary is the mother of John.",
            "question": "Who is John's mother?",
        },
        {
            "tier": "Test 2: 2-Hop Deductive Reasoning",
            "context": "Alice is the mother of Bob. Bob is the father of Charlie.",
            "question": "Who is Charlie's grandmother?",
        },
        {
            "tier": "Test 3: Multi-Chain Hopping (4 to 6 Hops)",
            "context": (
                "David is the father of Emma. "
                "Emma is the mother of Frank. "
                "Frank is the father of Grace. "
                "Grace is the mother of Henry."
            ),
            "question": "Who is the mother of Frank, and who is the mother of Henry?",
        },
        {
            "tier": "Test 3b: Deep Lineage Deduction (4-Hop Path)",
            "context": (
                "David is the father of Emma. "
                "Emma is the mother of Frank. "
                "Frank is the father of Grace. "
                "Grace is the mother of Henry."
            ),
            "question": "Trace the family lineage from David down to Henry step by step.",
        }
    ]

    print("=" * 80)
    print(f"AR.I.S GEN 3 RELATIONAL REASONING BENCHMARK (STEP 5,000 / 163.8M TOKENS)")
    print("=" * 80)

    for tc in test_cases:
        prompt_text = f"Context: {tc['context']}\n\nQuestion: {tc['question']}"
        chat_prompt = f"<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n"
        input_ids = torch.tensor([tokenizer.encode(chat_prompt, add_special_tokens=False)], dtype=torch.long)

        print(f"\n--- [{tc['tier']}] ---")
        print(f"Prompt:\n{prompt_text}")
        print("-" * 50)

        # 1. Greedy (T=0)
        out_greedy = ArisInferenceEngine.generate(
            model,
            input_ids,
            max_new_tokens=80,
            temperature=0.0,
            repetition_penalty=1.15,
            eos_id=tokenizer.im_end_id,
        )
        gen_tokens = out_greedy[0, input_ids.shape[1]:].tolist()
        resp_greedy = tokenizer.decode(gen_tokens).strip()
        print(f"[Greedy Argmax Output]:\n{resp_greedy}")

        # 2. Low Temperature (T=0.2)
        out_temp = ArisInferenceEngine.generate(
            model,
            input_ids,
            max_new_tokens=80,
            temperature=0.2,
            repetition_penalty=1.15,
            eos_id=tokenizer.im_end_id,
        )
        gen_tokens_t = out_temp[0, input_ids.shape[1]:].tolist()
        resp_temp = tokenizer.decode(gen_tokens_t).strip()
        print(f"\n[Sampling (T=0.2) Output]:\n{resp_temp}")
        print("=" * 80)

if __name__ == "__main__":
    run_tests()
