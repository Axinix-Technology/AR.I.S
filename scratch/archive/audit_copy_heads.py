"""
Study of Induction & Copy Head Mechanics in AR.I.S Gen 3 (Step 5000)
1. Inspects raw attention weights across all 12 layers and 10 heads on a prompt.
2. Checks whether attention is collapsing to sink tokens (<|im_start|>, \n) or attending to context.
3. Tests a pure synthetic copy task: "Copy the following word: [TARGET] Answer: "
"""

import sys
from pathlib import Path
import torch
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from aris.tokenizer.bpe_tokenizer import ArisTokenizer
from aris.models.aris_lm import ArisLM
from aris.configs.model_config import ArisConfig
from aris.models.rope import apply_rotary_pos_emb

def study_copy_mechanism():
    device = torch.device("cpu")
    tok_path = BASE_DIR / "models/aris_bpe_tokenizer_v3.json"
    ckpt_path = BASE_DIR / "models/aris_lm_clean_gen3_15x.pt"

    tokenizer = ArisTokenizer.load(tok_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ArisConfig(**ckpt["config"])
    model = ArisLM(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Prompt with known entity
    prompt = "<|im_start|>user\nContext: Mary is the mother of John.\n\nQuestion: Who is John's mother?<|im_end|>\n<|im_start|>assistant\n"
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    input_ids = torch.tensor([tokens], dtype=torch.long)
    token_strs = [tokenizer.decode([t]) for t in tokens]

    print("=" * 80)
    print("MECHANISTIC STUDY: ATTENTION ALLOCATION & SINK TOKENS")
    print("=" * 80)
    print(f"Total prompt tokens: {len(tokens)}")
    for idx, (t_id, t_str) in enumerate(zip(tokens, token_strs)):
        print(f"  Pos {idx:2d} | Token ID {t_id:5d} | {repr(t_str)}")

    # Hook attention weights across all layers
    B, T = input_ids.size()
    cos, sin = model.rope(seq_len=T, offset=0)
    x = model.tok_emb(input_ids)

    attn_maps = [] # layer -> (heads, T, T)

    for l_idx, block in enumerate(model.blocks):
        # Extract Q and K manually to compute exact attention matrix
        norm_x = block.attn_norm(x)
        q = block.attn.q_proj(norm_x).view(B, T, block.attn.num_query_heads, block.attn.head_dim).transpose(1, 2)
        k = block.attn.k_proj(norm_x).view(B, T, block.attn.num_kv_heads, block.attn.head_dim).transpose(1, 2)
        v = block.attn.v_proj(norm_x).view(B, T, block.attn.num_kv_heads, block.attn.head_dim).transpose(1, 2)
        
        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
        k_exp = k_rot.repeat_interleave(block.attn.num_queries_per_kv, dim=1)
        
        # Q * K^T / sqrt(d)
        scores = torch.matmul(q_rot, k_exp.transpose(-1, -2)) / (block.attn.head_dim ** 0.5)
        # Causal mask
        causal_mask = torch.triu(torch.full((T, T), -float('inf')), diagonal=1)
        scores = scores + causal_mask.unsqueeze(0).unsqueeze(0)
        attn = F.softmax(scores, dim=-1) # (1, num_heads, T, T)
        attn_maps.append(attn[0]) # (num_heads, T, T)

        # Standard block forward
        out_attn, _ = block.attn(norm_x, cos, sin)
        x = x + out_attn
        x = x + block.mlp(block.mlp_norm(x))

    x = model.norm_f(x)
    logits = model.lm_head(x)

    # Inspect attention of the LAST position (assistant\n) looking back at prompt
    last_pos = T - 1
    print("\n" + "=" * 80)
    print("WHERE IS THE MODEL ATTENDING FROM THE FIRST ASSISTANT PREDICTION POSITION?")
    print("=" * 80)

    # Let's inspect layers: 0, 3, 6, 9, 11
    target_tokens = {"Mary": [], "mother": [], "John": [], "Who": []}
    for pos, s in enumerate(token_strs):
        for k in target_tokens:
            if k.lower() in s.lower():
                target_tokens[k].append(pos)

    print(f"Entity Positions: {target_tokens}")

    for l in [0, 2, 4, 6, 8, 10, 11]:
        print(f"\n--- Layer {l} Attention from Pos {last_pos} ---")
        layer_attn = attn_maps[l] # (10, T, T)
        for h in range(min(4, layer_attn.shape[0])): # print first 4 heads
            weights = layer_attn[h, last_pos, :].tolist()
            top3_pos = sorted(range(len(weights)), key=lambda i: weights[i], reverse=True)[:3]
            top3_desc = ", ".join(f"pos {p} ({repr(token_strs[p])}): {weights[p]:.3f}" for p in top3_pos)
            print(f"  Head {h:2d} Top Attended: {top3_desc}")

    # Now test Pure Copy Probe
    print("\n" + "=" * 80)
    print("PURE SYNTHETIC COPY PROBE TEST")
    print("=" * 80)
    copy_prompts = [
        ("Repeat: Apple. Word: Apple. Repeat: Banana. Word: Banana. Repeat: Falcon. Word:", "Falcon"),
        ("Copy: 7492. Output: 7492. Copy: 1835. Output: 1835. Copy: 9941. Output:", "9941"),
        ("Input: delta. Echo: delta. Input: gamma. Echo:", "gamma"),
    ]

    for p_text, expected in copy_prompts:
        chat_p = f"<|im_start|>user\n{p_text}<|im_end|>\n<|im_start|>assistant\n"
        ids = torch.tensor([tokenizer.encode(chat_p, add_special_tokens=False)])
        out_ids = model(ids)[0][0, -1, :]
        top_tok = torch.argmax(out_ids).item()
        pred_str = tokenizer.decode([top_tok]).strip()
        print(f"Task: {p_text}")
        print(f"  Expected: {expected} | Actual Top-1: {repr(pred_str)} (ID {top_tok})")

if __name__ == "__main__":
    study_copy_mechanism()
