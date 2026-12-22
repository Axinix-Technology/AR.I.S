import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aris.tokenizer.bpe_tokenizer import ArisTokenizer
from aris.data.synthetic_stream import SyntheticStreamGenerator

tok = ArisTokenizer.load("models/aris_bpe_tokenizer.json")
gen = SyntheticStreamGenerator(seed=100)

count = 0
for i in range(100):
    p, a, is_op = gen.generate_training_sample()
    if any(q in p for q in ["lives in", "resides in", "works as", "drives a", "pet", "attribute"]):
        u_text = f"<|im_start|>user\n{p}<|im_end|>\n"
        a_text = f"<|im_start|>assistant\n {a}<|im_end|>\n"
        u_ids = tok.encode(u_text, add_special_tokens=False)
        a_ids = tok.encode(a_text, add_special_tokens=False)

        hdr = "<|im_start|>assistant\n"
        hdr_ids = tok.encode(hdr, add_special_tokens=False)
        tail = "<|im_end|>\n"
        tail_ids = tok.encode(tail, add_special_tokens=False)
        ans_in_asst_ids = a_ids[len(hdr_ids):-len(tail_ids)]

        sub_len = len(ans_in_asst_ids)
        match_indices = [j for j in range(len(u_ids)-sub_len+1) if u_ids[j:j+sub_len] == ans_in_asst_ids]

        print(f"Example {count+1}:")
        print(f"  Prompt: \"{p}\"")
        print(f"  Answer: \"{a}\"")
        print(f"  Answer tokens in assistant turn: {ans_in_asst_ids} -> {[tok.decode([t]) for t in ans_in_asst_ids]}")
        print(f"  Matched in prompt at indices {match_indices}?")
        if match_indices:
            prompt_slice = u_ids[match_indices[0]:match_indices[0]+sub_len]
            print(f"  Prompt token slice: {prompt_slice} -> {[tok.decode([t]) for t in prompt_slice]}")
            print(f"  EXACT MATCH: {prompt_slice == ans_in_asst_ids}")
        else:
            print("  MISMATCH DETECTED!")
            # let's find how a was tokenized in prompt
            words = p.split()
            print("  Full prompt tokens:", [(t, tok.decode([t])) for t in u_ids])
        print()
        count += 1
        if count >= 3:
            break
