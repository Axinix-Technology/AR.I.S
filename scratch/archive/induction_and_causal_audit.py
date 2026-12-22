"""
Mechanistic Induction Diagnostic & Causal Mask / RoPE Integrity Audit
Executes:
1. Standard Random-Repeat Loss Test (Half 1 vs Half 2 Loss).
2. Per-Head Induction Score & Previous-Token Score across 50 sequences.
3. Causal Mask Integrity (Future Perturbation Invariance Test).
4. KV-Cache & RoPE Offset Exact-Equivalence Test (Prefill vs Incremental Cache).
"""

import sys
import random
from pathlib import Path
import torch
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from aris.tokenizer.bpe_tokenizer import ArisTokenizer
from aris.models.aris_lm import ArisLM
from aris.configs.model_config import ArisConfig
from aris.models.rope import apply_rotary_pos_emb

def run_causal_and_rope_sanity_checks(model: ArisLM, device: torch.device):
    print("=" * 80)
    print("STEP 2: CAUSAL MASK & ROPE OFFSET INTEGRITY TESTS")
    print("=" * 80)

    # ---------------------------------------------------------
    # Test 2a: Causal Mask Leakage (Future Perturbation Test)
    # ---------------------------------------------------------
    seq_len = 64
    x1 = torch.randint(100, 5000, (1, seq_len), device=device)
    x2 = x1.clone()
    # Perturb the final token
    x2[0, -1] = (x1[0, -1] + 1) % 5000

    with torch.no_grad():
        logits1, _, _ = model(x1)
        logits2, _, _ = model(x2)

    # All positions from 0 to seq_len - 2 MUST be 100% bit-identical
    diff = (logits1[:, :-1, :] - logits2[:, :-1, :]).abs().max().item()
    print(f"2a. Future Token Perturbation Leakage Max Absolute Diff: {diff:.8e}")
    if diff == 0.0:
        print("    [PASS] Causal mask is STRICTLY causal. Zero future leakage to earlier positions.")
    else:
        print("    [CRITICAL FAIL] Causal mask is LEAKING future tokens to earlier positions!")

    # ---------------------------------------------------------
    # Test 2b: Prefill vs Incremental KV-Cache Exact Equivalence
    # ---------------------------------------------------------
    full_seq = torch.randint(100, 5000, (1, 32), device=device)
    with torch.no_grad():
        full_logits, _, _ = model(full_seq)

    # Now run prompt of 16 tokens, then step-by-step decode remaining 16 tokens with KV cache
    prompt = full_seq[:, :16]
    with torch.no_grad():
        p_logits, _, kv_caches = model(prompt, use_cache=True, offset=0)
        cache_logits = [p_logits]

        for step in range(16, 32):
            next_tok = full_seq[:, step : step + 1]
            s_logits, _, kv_caches = model(next_tok, kv_caches=kv_caches, use_cache=True, offset=step)
            cache_logits.append(s_logits)

    assembled_logits = torch.cat(cache_logits, dim=1)
    kv_diff = (full_logits - assembled_logits).abs().max().item()
    print(f"2b. Prefill vs KV-Cache Incremental Max Absolute Diff: {kv_diff:.8e}")
    if kv_diff < 1e-4:
        print("    [PASS] KV-Cache incremental decoding and RoPE offset are mathematically identical to full prefill.")
    else:
        print(f"    [CRITICAL FAIL] RoPE offset or KV-cache discrepancy detected! Max diff: {kv_diff}")


def run_random_repeat_induction_diagnostic(model: ArisLM, cfg: ArisConfig, device: torch.device):
    print("\n" + "=" * 80)
    print("STEP 1: STANDARD RANDOM-REPEAT INDUCTION DIAGNOSTIC")
    print("=" * 80)

    # Generate random sequences repeated twice: [A_1, ..., A_K, A_1, ..., A_K]
    num_trials = 50
    half_len = 128
    total_len = half_len * 2
    vocab_range = (500, cfg.vocab_size - 100)

    half1_losses = []
    half2_losses = []

    # Matrix to accumulate induction head scores: (layers, heads)
    # Induction head score = attention from pos i (in half 2) to pos (i - half_len + 1)
    num_layers = cfg.num_layers
    num_heads = cfg.num_query_heads
    induction_scores = torch.zeros(num_layers, num_heads)
    prev_token_scores = torch.zeros(num_layers, num_heads)

    print(f"Running {num_trials} trials of repeated random sequences (K = {half_len}, Total = {total_len})...")

    cos, sin = model.rope(seq_len=total_len, offset=0)

    for trial in range(num_trials):
        # Draw random non-repeating token sequence for half 1
        half = torch.randint(vocab_range[0], vocab_range[1], (1, half_len), device=device)
        full_seq = torch.cat([half, half], dim=1) # (1, 256)

        with torch.no_grad():
            x = model.tok_emb(full_seq)

            for l_idx, block in enumerate(model.blocks):
                norm_x = block.attn_norm(x)
                B, T, _ = norm_x.size()
                q = block.attn.q_proj(norm_x).view(B, T, block.attn.num_query_heads, block.attn.head_dim).transpose(1, 2)
                k = block.attn.k_proj(norm_x).view(B, T, block.attn.num_kv_heads, block.attn.head_dim).transpose(1, 2)
                v = block.attn.v_proj(norm_x).view(B, T, block.attn.num_kv_heads, block.attn.head_dim).transpose(1, 2)

                q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
                k_exp = k_rot.repeat_interleave(block.attn.num_queries_per_kv, dim=1)

                scores = torch.matmul(q_rot, k_exp.transpose(-1, -2)) / (block.attn.head_dim ** 0.5)
                causal_mask = torch.triu(torch.full((T, T), -float('inf'), device=device), diagonal=1)
                scores = scores + causal_mask.unsqueeze(0).unsqueeze(0)
                attn = F.softmax(scores, dim=-1)[0] # (num_heads, T, T)

                # Compute Previous-Token Score: Attention from pos i to pos i - 1
                diag_prev = torch.diagonal(attn, offset=-1, dim1=-2, dim2=-1) # (num_heads, T - 1)
                prev_token_scores[l_idx] += diag_prev.mean(dim=-1).cpu()

                # Compute Induction Score:
                # When at pos i in half 2 (i in [half_len + 1, total_len - 1]),
                # the token being predicted is full_seq[i].
                # The token that previously preceded it was at (i - half_len - 1),
                # so the token matching full_seq[i] was at target_pos = (i - half_len).
                # An induction head attends to target_pos!
                # Target offset in diagonal is: j - i = (i - half_len) - i = -half_len
                diag_ind = torch.diagonal(attn, offset=-half_len, dim1=-2, dim2=-1) # (num_heads, half_len)
                induction_scores[l_idx] += diag_ind.mean(dim=-1).cpu()

                out_attn, _ = block.attn(norm_x, cos, sin)
                x = x + out_attn
                x = x + block.mlp(block.mlp_norm(x))

            x = model.norm_f(x)
            logits = model.lm_head(x)

            # Compute cross entropy for half 1 and half 2
            # Target for pos i is full_seq[i+1]
            shift_logits = logits[:, :-1, :].contiguous()
            shift_targets = full_seq[:, 1:].contiguous()

            loss_per_pos = F.cross_entropy(shift_logits.view(-1, cfg.vocab_size), shift_targets.view(-1), reduction='none')
            loss_per_pos = loss_per_pos.view(1, total_len - 1)

            # Half 1: positions 0 to half_len - 2 (predicting tokens 1 to half_len - 1)
            h1_loss = loss_per_pos[0, : half_len - 1].mean().item()
            # Half 2: positions half_len - 1 to total_len - 2 (predicting tokens half_len to total_len - 1)
            h2_loss = loss_per_pos[0, half_len - 1 :].mean().item()

            half1_losses.append(h1_loss)
            half2_losses.append(h2_loss)

    avg_h1 = sum(half1_losses) / len(half1_losses)
    avg_h2 = sum(half2_losses) / len(half2_losses)
    loss_drop = avg_h1 - avg_h2
    pct_drop = (loss_drop / avg_h1) * 100.0

    print(f"1a. Half 1 Cross-Entropy (Random Novel Tokens):  {avg_h1:.4f} nats (Perplexity: {torch.exp(torch.tensor(avg_h1)):.1f})")
    print(f"1b. Half 2 Cross-Entropy (Repeated Tokens):       {avg_h2:.4f} nats (Perplexity: {torch.exp(torch.tensor(avg_h2)):.1f})")
    print(f"1c. Induction Loss Drop:                         {loss_drop:+.4f} nats ({pct_drop:+.2f}%)")

    if avg_h2 < avg_h1 - 0.5:
        print("    -> [RESULT] STRONG Induction Circuit Active! Model successfully copies repeated tokens in-context.")
    elif avg_h2 < avg_h1 - 0.05:
        print("    -> [RESULT] WEAK / INCIPIENT Induction Circuit. Marginal drop detected.")
    else:
        print("    -> [RESULT] ZERO Induction Circuit Detected. Second half loss is identical to novel random tokens.")

    # Average scores
    induction_scores /= num_trials
    prev_token_scores /= num_trials

    print("\n" + "-" * 80)
    print("PER-HEAD INDUCTION & PREVIOUS-TOKEN SCORES (Layer x Head)")
    print("-" * 80)
    print(f"{'Layer':6} | {'Max Ind Head':12} | {'Ind Score':10} | {'Max Prev Head':13} | {'Prev Score':10}")
    print("-" * 80)

    for l in range(num_layers):
        best_ind_h = torch.argmax(induction_scores[l]).item()
        best_ind_s = induction_scores[l, best_ind_h].item()
        best_prev_h = torch.argmax(prev_token_scores[l]).item()
        best_prev_s = prev_token_scores[l, best_prev_h].item()
        print(f"L{l:<5} | Head {best_ind_h:<7} | {best_ind_s:10.4f} | Head {best_prev_h:<8} | {best_prev_s:10.4f}")

    global_best_ind = (induction_scores == induction_scores.max()).nonzero()[0].tolist()
    print("-" * 80)
    print(f"Top Induction Head Overall: Layer {global_best_ind[0]}, Head {global_best_ind[1]} (Score: {induction_scores.max().item():.4f})")
    print(f"Uniform Baseline Score:    1 / {half_len} = {1.0 / half_len:.4f}")

def main():
    device = torch.device("cpu")
    tok_path = BASE_DIR / "models/aris_bpe_tokenizer_v3.json"
    ckpt_path = BASE_DIR / "models/aris_lm_clean_gen3_15x.pt"

    tokenizer = ArisTokenizer.load(tok_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ArisConfig(**ckpt["config"])
    model = ArisLM(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    run_causal_and_rope_sanity_checks(model, device)
    run_random_repeat_induction_diagnostic(model, cfg, device)

if __name__ == "__main__":
    main()
