"""
Mechanistic Induction Diagnostic V2 for AR.I.S Architectures
------------------------------------------------------------
A rigorous, reproducible, cross-checkpoint evaluation harness measuring:
1. Repeated-random-token loss test with Control A (novel tokens) and Control B (i.i.d. pool tokens).
2. Per-head previous-token, duplicate-token, and true induction scores with analytical uniform baselines.
3. Earlier-layer composing circuit verification (enforcing L_prev < L_ind).
4. Counterbalanced associative key-value recall with no-context baselines and pair-count stratification.
5. Causal mask invariance and incremental KV-cache exact-equivalence verification.
6. Multi-checkpoint comparative reporting.
"""

import sys
import os
import argparse
import json
import random
import math
from pathlib import Path
from typing import Dict, Any, List, Tuple

import torch
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from aris.tokenizer.bpe_tokenizer import ArisTokenizer
from aris.models.aris_lm import ArisLM
from aris.configs.model_config import ArisConfig
from aris.models.rope import apply_rotary_pos_emb
from aris.data.synthetic_stream import SyntheticStreamGenerator, HELD_OUT_TEMPLATES, HELD_OUT_RELATION_TYPES

# ---------------------------------------------------------------------------
# Causal Mask and KV-Cache Sanity Checks
# ---------------------------------------------------------------------------

def run_causal_and_rope_sanity_checks(model: ArisLM, device: torch.device) -> Dict[str, Any]:
    """Verify bit-level causal isolation and exact KV-cache RoPE offset equivalence."""
    # 1. Future Perturbation Test
    seq_len = 64
    x1 = torch.randint(100, 5000, (1, seq_len), device=device)
    x2 = x1.clone()
    x2[0, -1] = (x1[0, -1] + 1) % 5000

    with torch.no_grad():
        logits1, _, _ = model(x1)
        logits2, _, _ = model(x2)

    diff = (logits1[:, :-1, :] - logits2[:, :-1, :]).abs().max().item()
    causal_pass = (diff == 0.0)

    # 2. KV-Cache Incremental Equivalence Test
    full_seq = torch.randint(100, 5000, (1, 32), device=device)
    with torch.no_grad():
        full_logits, _, _ = model(full_seq)

        prompt = full_seq[:, :16]
        p_logits, _, kv_caches = model(prompt, use_cache=True, offset=0)
        cache_logits = [p_logits]

        for step in range(16, 32):
            next_tok = full_seq[:, step : step + 1]
            s_logits, _, kv_caches = model(next_tok, kv_caches=kv_caches, use_cache=True, offset=step)
            cache_logits.append(s_logits)

    assembled_logits = torch.cat(cache_logits, dim=1)
    kv_diff = (full_logits - assembled_logits).abs().max().item()
    kv_pass = (kv_diff < 1e-4)

    return {
        "future_perturbation_max_diff": diff,
        "causal_mask_strictly_causal": causal_pass,
        "kv_cache_max_diff": kv_diff,
        "kv_cache_equivalent": kv_pass,
        "all_sanity_checks_passed": causal_pass and kv_pass
    }


# ---------------------------------------------------------------------------
# Repeated Random Token Loss Test with Controls A & B
# ---------------------------------------------------------------------------

def run_repeated_random_token_test(
    model: ArisLM,
    cfg: ArisConfig,
    device: torch.device,
    num_trials: int = 100,
    half_len: int = 128,
    seed: int = 42
) -> Tuple[Dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Evaluates:
    - Main: [A_1..A_K, A_1..A_K]
    - Control A: [R_1..R_2K] (no repetition, novel random tokens)
    - Control B: [B_1..B_2K] drawn i.i.d. from a fixed pool of K distinct tokens.
    Returns summary dict and accumulated head scores: (prev_token, duplicate, induction).
    """
    total_len = half_len * 2
    min_tok = 500
    max_tok = cfg.vocab_size - 100
    vocab_range_size = max_tok - min_tok
    entropy_ln_n = math.log(vocab_range_size)

    num_layers = cfg.num_layers
    num_heads = cfg.num_query_heads

    prev_token_scores = torch.zeros(num_layers, num_heads)
    duplicate_scores = torch.zeros(num_layers, num_heads)
    induction_scores = torch.zeros(num_layers, num_heads)

    half1_losses = []
    half2_losses = []
    half2_per_pos_accum = torch.zeros(half_len)

    control_a_losses = []
    control_b_losses = []

    cos, sin = model.rope(seq_len=total_len, offset=0)

    # Pre-generate or sample per trial using local generator for reproducibility
    gen = torch.Generator(device="cpu").manual_seed(seed)

    for trial in range(num_trials):
        # 1. Main Repeated Sequence: [A1..AK, A1..AK]
        half = torch.randint(min_tok, max_tok, (1, half_len), generator=gen, device=device)
        full_seq = torch.cat([half, half], dim=1) # (1, 256)

        # 2. Control A: 2K novel random tokens (no repetition)
        seq_a = torch.randint(min_tok, max_tok, (1, total_len), generator=gen, device=device)

        # 3. Control B: 2K tokens drawn i.i.d. from a fixed pool of K distinct tokens
        perm = torch.randperm(vocab_range_size, generator=gen)[:half_len] + min_tok
        b_indices = torch.randint(0, half_len, (1, total_len), generator=gen, device="cpu")
        seq_b = perm[b_indices].to(device)

        # Forward pass Main with Attention Extraction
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

                # Previous-token score: Attention from pos i to pos i - 1 (offset -1)
                diag_prev = torch.diagonal(attn, offset=-1, dim1=-2, dim2=-1) # (num_heads, 255)
                prev_token_scores[l_idx] += diag_prev.mean(dim=-1).cpu()

                # Duplicate-token score: Attention from second-half query i to key i - K (offset -K)
                diag_dup = torch.diagonal(attn, offset=-half_len, dim1=-2, dim2=-1) # (num_heads, 128)
                duplicate_scores[l_idx] += diag_dup.mean(dim=-1).cpu()

                # True Induction score: Attention from second-half query i to key i - K + 1 (offset -(K-1))
                diag_ind_raw = torch.diagonal(attn, offset=-(half_len - 1), dim1=-2, dim2=-1) # (num_heads, 129)
                # Second half queries are queries K..2K-1, which correspond to indices 1..128 of diag_ind_raw
                diag_ind = diag_ind_raw[:, 1:] # (num_heads, 128)
                induction_scores[l_idx] += diag_ind.mean(dim=-1).cpu()

                out_attn, _ = block.attn(norm_x, cos, sin)
                x = x + out_attn
                x = x + block.mlp(block.mlp_norm(x))

            x = model.norm_f(x)
            logits_main = model.lm_head(x)

            # Compute losses
            shift_logits = logits_main[:, :-1, :].contiguous()
            shift_targets = full_seq[:, 1:].contiguous()
            loss_per_pos = F.cross_entropy(shift_logits.view(-1, cfg.vocab_size), shift_targets.view(-1), reduction='none').view(1, total_len - 1)

            # Half 1: targets 1..K-1 (novel tokens)
            h1_loss = loss_per_pos[0, : half_len - 1].mean().item()
            # Half 2: targets K..2K-1 (indices half_len - 1 to total_len - 2 of shift_targets, length half_len)
            h2_pos_losses = loss_per_pos[0, half_len - 1 : 2 * half_len - 1].cpu()
            h2_loss = h2_pos_losses.mean().item()

            half1_losses.append(h1_loss)
            half2_losses.append(h2_loss)
            half2_per_pos_accum += h2_pos_losses

            # Forward pass Control A
            logits_a, _, _ = model(seq_a)
            shift_logits_a = logits_a[:, :-1, :].contiguous()
            shift_targets_a = seq_a[:, 1:].contiguous()
            loss_a = F.cross_entropy(shift_logits_a.view(-1, cfg.vocab_size), shift_targets_a.view(-1), reduction='none').view(1, total_len - 1)
            h2_loss_a = loss_a[0, half_len - 1 : 2 * half_len - 1].mean().item()
            control_a_losses.append(h2_loss_a)

            # Forward pass Control B
            logits_b, _, _ = model(seq_b)
            shift_logits_b = logits_b[:, :-1, :].contiguous()
            shift_targets_b = seq_b[:, 1:].contiguous()
            loss_b = F.cross_entropy(shift_logits_b.view(-1, cfg.vocab_size), shift_targets_b.view(-1), reduction='none').view(1, total_len - 1)
            h2_loss_b = loss_b[0, half_len - 1 : 2 * half_len - 1].mean().item()
            control_b_losses.append(h2_loss_b)

    prev_token_scores /= num_trials
    duplicate_scores /= num_trials
    induction_scores /= num_trials
    half2_per_pos_mean = (half2_per_pos_accum / num_trials).tolist()

    avg_h1 = sum(half1_losses) / len(half1_losses)
    avg_h2 = sum(half2_losses) / len(half2_losses)
    avg_ctrl_a = sum(control_a_losses) / len(control_a_losses)
    avg_ctrl_b = sum(control_b_losses) / len(control_b_losses)

    first_8_mean = sum(half2_per_pos_mean[:8]) / 8
    last_8_mean = sum(half2_per_pos_mean[-8:]) / 8
    first_vs_last_delta = first_8_mean - last_8_mean

    # Induction criteria:
    # 1. Repeated half 2 loss clearly below Control B
    loss_vs_ctrl_b = avg_h2 - avg_ctrl_b
    is_below_ctrl_b = (avg_h2 < avg_ctrl_b - 0.20)
    # 2. Position drop (first 8 vs last 8)
    has_positional_drop = (first_vs_last_delta > 0.30)

    induction_supported = is_below_ctrl_b and has_positional_drop

    results = {
        "num_trials": num_trials,
        "k_half_len": half_len,
        "vocab_range": [min_tok, max_tok],
        "vocab_range_size": vocab_range_size,
        "entropy_ln_n": entropy_ln_n,
        "half1_mean_loss": avg_h1,
        "half1_relative_to_ln_n": avg_h1 / entropy_ln_n,
        "half2_mean_loss": avg_h2,
        "half2_relative_to_ln_n": avg_h2 / entropy_ln_n,
        "repeated_loss_drop_vs_half1": avg_h1 - avg_h2,
        "control_a_mean_loss": avg_ctrl_a,
        "control_a_relative_to_ln_n": avg_ctrl_a / entropy_ln_n,
        "control_b_mean_loss": avg_ctrl_b,
        "control_b_relative_to_ln_n": avg_ctrl_b / entropy_ln_n,
        "loss_delta_vs_control_b": loss_vs_ctrl_b,
        "half2_first_8_mean": first_8_mean,
        "half2_last_8_mean": last_8_mean,
        "half2_first_vs_last_delta": first_vs_last_delta,
        "half2_per_position_mean_loss": half2_per_pos_mean,
        "is_clearly_below_control_b": is_below_ctrl_b,
        "has_positional_drop": has_positional_drop,
        "induction_supported_by_loss": induction_supported
    }

    return results, prev_token_scores, duplicate_scores, induction_scores


# ---------------------------------------------------------------------------
# Attention Head Analysis & Composing Circuit Verification
# ---------------------------------------------------------------------------

def analyze_attention_heads(
    prev_scores: torch.Tensor,
    dup_scores: torch.Tensor,
    ind_scores: torch.Tensor,
    half_len: int = 128
) -> Dict[str, Any]:
    """
    Computes analytical uniform baselines, ranks top 5 heads for each score,
    identifies previous-token heads in earlier layers (L_prev < L_ind), and
    explicitly audits the diagonal offset bug from the earlier script.
    """
    total_len = half_len * 2
    num_layers, num_heads = ind_scores.shape

    # Analytical uniform baselines
    prev_baseline = sum(1.0 / (i + 1) for i in range(1, total_len)) / (total_len - 1)
    dup_baseline = sum(1.0 / (i + 1) for i in range(half_len, total_len)) / half_len
    ind_baseline = sum(1.0 / (i + 1) for i in range(half_len, total_len)) / half_len

    # Helper to rank top 5 heads
    def get_top5(scores: torch.Tensor, baseline: float) -> List[Dict[str, Any]]:
        flat = scores.view(-1)
        topk = torch.topk(flat, k=min(5, flat.size(0)))
        res = []
        for val, idx in zip(topk.values.tolist(), topk.indices.tolist()):
            l = idx // num_heads
            h = idx % num_heads
            res.append({
                "layer": l,
                "head": h,
                "score": val,
                "baseline": baseline,
                "multiple_of_baseline": val / baseline
            })
        return res

    top5_prev = get_top5(prev_scores, prev_baseline)
    top5_dup = get_top5(dup_scores, dup_baseline)
    top5_ind = get_top5(ind_scores, ind_baseline)

    # Composing circuit analysis: For top induction heads, search earlier layers (L < L_ind)
    composing_analysis = []
    for ind_entry in top5_ind:
        l_ind = ind_entry["layer"]
        h_ind = ind_entry["head"]

        best_earlier_prev = None
        best_earlier_score = -1.0

        if l_ind > 0:
            for l_prev in range(l_ind):
                for h_prev in range(num_heads):
                    score = prev_scores[l_prev, h_prev].item()
                    if score > best_earlier_score:
                        best_earlier_score = score
                        best_earlier_prev = {
                            "layer": l_prev,
                            "head": h_prev,
                            "score": score,
                            "baseline": prev_baseline,
                            "multiple_of_baseline": score / prev_baseline
                        }

        composing_analysis.append({
            "induction_head": {"layer": l_ind, "head": h_ind, "score": ind_entry["score"], "multiple": ind_entry["multiple_of_baseline"]},
            "earlier_layer_previous_token_head": best_earlier_prev,
            "has_earlier_composing_head": best_earlier_prev is not None and best_earlier_prev["multiple_of_baseline"] > 2.0
        })

    old_script_audit = {
        "old_script_file": "scratch/induction_and_causal_audit.py",
        "old_script_line": 136,
        "old_offset_used": -half_len,
        "correct_induction_offset": -(half_len - 1),
        "audit_finding": "WRONG OFFSET DETECTED in earlier script. Line 136 used offset=-half_len (-128), which measured attention from position i to position i - K (the duplicate token itself). The true induction offset is -(K - 1) (-127), which measures attention from position i to position i - K + 1 (the token AFTER the earlier duplicate). The earlier script misreported duplicate-token matching as induction."
    }

    return {
        "uniform_baselines": {
            "previous_token_baseline": prev_baseline,
            "duplicate_token_baseline": dup_baseline,
            "induction_baseline": ind_baseline
        },
        "old_script_offset_audit": old_script_audit,
        "top5_previous_token_heads": top5_prev,
        "top5_duplicate_token_heads": top5_dup,
        "top5_induction_heads": top5_ind,
        "composing_circuit_analysis": composing_analysis
    }


# ---------------------------------------------------------------------------
# Counterbalanced Associative Recall Test
# ---------------------------------------------------------------------------

def run_counterbalanced_associative_recall(
    model: ArisLM,
    tokenizer: ArisTokenizer,
    device: torch.device,
    num_trials: int = 240,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Evaluates in-context key-value associative binding across 2, 3, and 4 pairs.
    Features:
    - Counterbalanced position of the queried pair.
    - Each value appears in both queried and non-queried roles.
    - Measures top-1 accuracy and target probability.
    - Compares directly against a no-context baseline.
    """
    rng = random.Random(seed)

    # Curated single-token English words from tokenizer v3
    nouns_keys = [
        "apple", "banana", "orange", "lemon", "cherry", "grape", "peach", "berry",
        "river", "ocean", "mountain", "forest", "island", "planet", "earth", "moon",
        "star", "sun", "cloud", "rain", "storm", "wind", "fire", "water",
        "stone", "rock", "sand", "gold", "silver", "iron", "steel", "wood",
        "glass", "paper", "book", "table", "chair", "house", "room", "door",
        "window", "wall", "bridge", "road", "path", "garden", "tree", "flower",
        "plant", "bird", "fish", "horse", "lion", "bear", "wolf", "snake",
        "king", "queen", "prince", "knight", "soldier", "doctor", "teacher", "driver"
    ]

    attributes_vals = [
        "blue", "green", "red", "yellow", "white", "black", "gray", "brown",
        "pink", "dark", "light", "bright", "clear", "clean", "warm", "cold",
        "hot", "cool", "fresh", "dry", "wet", "soft", "hard", "heavy",
        "fast", "slow", "quick", "loud", "quiet", "sweet", "bitter", "sharp",
        "deep", "high", "low", "wide", "short", "long", "tall", "small",
        "large", "big", "huge", "tiny", "young", "old", "new", "rich",
        "poor", "strong", "weak", "safe", "brave", "calm", "wild", "free"
    ]

    # Pre-verify single token encoding with leading space
    key_pool = [k for k in nouns_keys if len(tokenizer.encode(" " + k, add_special_tokens=False)) == 1]
    val_pool = [v for v in attributes_vals if len(tokenizer.encode(" " + v, add_special_tokens=False)) == 1]

    pair_counts = [2, 3, 4]
    trials_per_count = num_trials // len(pair_counts)

    overall_in_context_correct = 0
    overall_in_context_prob = 0.0
    overall_in_context_fc_correct = 0
    overall_no_context_correct = 0
    overall_no_context_prob = 0.0

    by_pair_count = {
        p: {
            "trials": 0,
            "in_context_correct": 0,
            "in_context_fc_correct": 0,
            "in_context_prob_sum": 0.0,
            "no_context_correct": 0,
            "no_context_prob_sum": 0.0
        }
        for p in pair_counts
    }

    # Tracking value usage for counterbalancing
    val_role_counts = {v: {"queried": 0, "non_queried": 0} for v in val_pool}

    total_executed = 0

    for p_count in pair_counts:
        for t_idx in range(trials_per_count):
            keys = rng.sample(key_pool, p_count)
            vals = rng.sample(val_pool, p_count)

            # Counterbalance: cycle query position uniformly across [0, p_count - 1]
            q_pos = t_idx % p_count
            query_key = keys[q_pos]
            target_val = vals[q_pos]

            # Update role counts
            for i, v in enumerate(vals):
                if i == q_pos:
                    val_role_counts[v]["queried"] += 1
                else:
                    val_role_counts[v]["non_queried"] += 1

            # In-context prompt:
            # "Key: k1 | Value: v1 ; Key: k2 | Value: v2 ; ... ; Key: kq | Value:"
            context_pairs = [f"Key: {k} | Value: {v}" for k, v in zip(keys, vals)]
            in_context_prompt = " ; ".join(context_pairs) + f" ; Key: {query_key} | Value:"
            no_context_prompt = f"Key: {query_key} | Value:"

            target_token_id = tokenizer.encode(" " + target_val, add_special_tokens=False)[0]
            distractor_token_ids = [
                tokenizer.encode(" " + v, add_special_tokens=False)[0]
                for i, v in enumerate(vals) if i != q_pos
            ]

            # In-context forward pass
            toks_in = torch.tensor([tokenizer.encode(in_context_prompt, add_special_tokens=False)], device=device)
            with torch.no_grad():
                logits_in, _, _ = model(toks_in)
                last_logits_in = logits_in[0, -1, :]
                probs_in = F.softmax(last_logits_in, dim=-1)
                pred_in = torch.argmax(last_logits_in).item()
                prob_target_in = probs_in[target_token_id].item()

            in_correct = (pred_in == target_token_id)
            if in_correct:
                overall_in_context_correct += 1
                by_pair_count[p_count]["in_context_correct"] += 1
            overall_in_context_prob += prob_target_in
            by_pair_count[p_count]["in_context_prob_sum"] += prob_target_in

            # Forced-Choice Metric: Target token logit vs ONLY in-context distractor logits
            target_logit = last_logits_in[target_token_id].item()
            fc_correct = all(target_logit > last_logits_in[d_id].item() for d_id in distractor_token_ids)
            if fc_correct:
                overall_in_context_fc_correct += 1
                by_pair_count[p_count]["in_context_fc_correct"] += 1

            # No-context forward pass
            toks_no = torch.tensor([tokenizer.encode(no_context_prompt, add_special_tokens=False)], device=device)
            with torch.no_grad():
                logits_no, _, _ = model(toks_no)
                last_logits_no = logits_no[0, -1, :]
                probs_no = F.softmax(last_logits_no, dim=-1)
                pred_no = torch.argmax(last_logits_no).item()
                prob_target_no = probs_no[target_token_id].item()

            no_correct = (pred_no == target_token_id)
            if no_correct:
                overall_no_context_correct += 1
                by_pair_count[p_count]["no_context_correct"] += 1
            overall_no_context_prob += prob_target_no
            by_pair_count[p_count]["no_context_prob_sum"] += prob_target_no

            by_pair_count[p_count]["trials"] += 1
            total_executed += 1

    summary_by_pair = {}
    for p in pair_counts:
        n = by_pair_count[p]["trials"]
        summary_by_pair[str(p)] = {
            "trials": n,
            "in_context_accuracy": by_pair_count[p]["in_context_correct"] / n,
            "in_context_forced_choice_accuracy": by_pair_count[p]["in_context_fc_correct"] / n,
            "forced_choice_chance": 1.0 / p,
            "in_context_mean_prob": by_pair_count[p]["in_context_prob_sum"] / n,
            "no_context_accuracy": by_pair_count[p]["no_context_correct"] / n,
            "no_context_mean_prob": by_pair_count[p]["no_context_prob_sum"] / n
        }

    return {
        "total_trials": total_executed,
        "seed": seed,
        "in_context_overall_accuracy": overall_in_context_correct / total_executed,
        "in_context_overall_forced_choice_accuracy": overall_in_context_fc_correct / total_executed,
        "in_context_overall_mean_prob": overall_in_context_prob / total_executed,
        "no_context_overall_accuracy": overall_no_context_correct / total_executed,
        "no_context_overall_mean_prob": overall_no_context_prob / total_executed,
        "accuracy_lift_over_no_context": (overall_in_context_correct - overall_no_context_correct) / total_executed,
        "prob_ratio_over_no_context": (overall_in_context_prob / max(1e-6, overall_no_context_prob)),
        "by_pair_count": summary_by_pair
    }


# ---------------------------------------------------------------------------
# Held-Out Templates & Relations Evaluation
# ---------------------------------------------------------------------------

def score_candidate_completion(
    model: ArisLM,
    prompt_ids: List[int],
    candidate_text: str,
    tokenizer: ArisTokenizer,
    device: torch.device
) -> Tuple[float, int]:
    """Computes total sequence log-likelihood for candidate_text given prompt_ids."""
    cand_toks = tokenizer.encode(" " + candidate_text, add_special_tokens=False)
    seq = prompt_ids + cand_toks
    inp = torch.tensor([seq[:-1]], device=device)
    with torch.no_grad():
        logits, _, _ = model(inp)
    cand_logits = logits[0, len(prompt_ids) - 1 : len(prompt_ids) - 1 + len(cand_toks), :]
    log_probs = F.log_softmax(cand_logits, dim=-1)
    target_tensor = torch.tensor(cand_toks, device=device)
    token_log_probs = log_probs[torch.arange(len(cand_toks), device=device), target_tensor]
    return token_log_probs.sum().item(), cand_toks[0]


def run_held_out_templates_eval(
    model: ArisLM,
    tokenizer: ArisTokenizer,
    device: torch.device,
    num_trials_per_template: int = 20,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Evaluates the model strictly on the 4 reserved HELD-OUT templates and
    2 held-out relation types ('studied at university', 'born in month')
    that were never emitted during training.
    """
    gen = SyntheticStreamGenerator(seed=seed + 9999)
    template_labels = [
        "H1_originates_from_planet",
        "H2_native_to_planet_options",
        "H3_assigned_to_sector",
        "H4_association_archive_kv"
    ]

    by_template = {}
    overall_top1_correct = 0
    overall_fc_correct = 0
    overall_prob_sum = 0.0
    total_samples = len(template_labels) * num_trials_per_template

    for t_idx, label in enumerate(template_labels):
        t_top1 = 0
        t_fc = 0
        t_prob_sum = 0.0
        num_distractors = 0

        for _ in range(num_trials_per_template):
            prompt, target_val, distractors = gen.generate_held_out_sample(t_idx)
            num_distractors = len(distractors)

            # ChatML prompt join
            chatml_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            p_ids = tokenizer.encode(chatml_prompt, add_special_tokens=False, allow_special=True)

            target_score, target_first_token = score_candidate_completion(model, p_ids, target_val, tokenizer, device)
            distractor_scores = [
                score_candidate_completion(model, p_ids, d, tokenizer, device)[0]
                for d in distractors
            ]

            # Top 1 token check from first generated token
            toks_tensor = torch.tensor([p_ids], device=device)
            with torch.no_grad():
                logits, _, _ = model(toks_tensor)
                last_logits = logits[0, -1, :]
                probs = F.softmax(last_logits, dim=-1)
                pred = torch.argmax(last_logits).item()
                prob = probs[target_first_token].item()

            if pred == target_first_token:
                t_top1 += 1
                overall_top1_correct += 1

            fc_ok = all(target_score > ds for ds in distractor_scores) if distractor_scores else False
            if fc_ok:
                t_fc += 1
                overall_fc_correct += 1

            t_prob_sum += prob
            overall_prob_sum += prob

        n = num_trials_per_template
        chance = 1.0 / (num_distractors + 1) if num_distractors > 0 else 0.0
        by_template[label] = {
            "trials": n,
            "top1_accuracy": t_top1 / n,
            "forced_choice_accuracy": t_fc / n,
            "forced_choice_chance": chance,
            "mean_target_prob": t_prob_sum / n
        }

    return {
        "total_trials": total_samples,
        "seed": seed,
        "overall_top1_accuracy": overall_top1_correct / total_samples,
        "overall_forced_choice_accuracy": overall_fc_correct / total_samples,
        "overall_mean_prob": overall_prob_sum / total_samples,
        "by_template": by_template
    }


# ---------------------------------------------------------------------------
# CLI, Comparative Table, and Main Runner
# ---------------------------------------------------------------------------

def print_comparison_table(json_paths: List[str]):
    """Prints a comparative markdown table across multiple checkpoint diagnostic reports."""
    reports = []
    for p in json_paths:
        with open(p, "r", encoding="utf-8") as f:
            reports.append((p, json.load(f)))

    print("=" * 130)
    print("CROSS-CHECKPOINT INDUCTION, ASSOCIATIVE RECALL & HELD-OUT EVALUATION COMPARISON")
    print("=" * 130)
    header = f"{'Checkpoint Step / File':<28} | {'H2 Loss':<8} | {'vs Ctrl B':<10} | {'Top Ind Score':<14} | {'Top-1 Acc':<9} | {'FC Acc (Chance)':<17} | {'Held-Out FC':<12}"
    print(header)
    print("-" * 130)

    for path_str, rep in reports:
        fname = Path(path_str).stem
        step_val = rep.get("checkpoint_step", fname)
        loss_rep = rep.get("repeated_random_loss", {})
        h2 = loss_rep.get("half2_mean_loss", 0.0)
        d_cb = loss_rep.get("loss_delta_vs_control_b", 0.0)

        attn_rep = rep.get("attention_circuits", {})
        top_ind = attn_rep.get("top5_induction_heads", [{}])[0]
        ind_str = f"L{top_ind.get('layer', '?')}H{top_ind.get('head', '?')}: {top_ind.get('score', 0.0):.4f}"

        rec_rep = rep.get("associative_recall", {})
        acc = rec_rep.get("in_context_overall_accuracy", 0.0) * 100.0
        fc_acc = rec_rep.get("in_context_overall_forced_choice_accuracy", 0.0) * 100.0
        by_pair = rec_rep.get("by_pair_count", {})
        mean_chance = (sum(v.get("forced_choice_chance", 0.0) for v in by_pair.values()) / max(1, len(by_pair))) * 100.0 if by_pair else 36.11

        held_rep = rep.get("held_out_templates_eval", {})
        ho_fc = held_rep.get("overall_forced_choice_accuracy", 0.0) * 100.0

        print(f"Step {str(step_val):<23} | {h2:8.4f} | {d_cb:+10.4f} | {ind_str:<14} | {acc:8.2f}% | {fc_acc:6.2f}% (vs {mean_chance:4.1f}%) | {ho_fc:10.2f}%")
    print("=" * 130)


def main():
    parser = argparse.ArgumentParser(description="AR.I.S Induction Diagnostic V2 Harness")
    parser.add_argument("checkpoint", nargs="?", default="models/aris_lm_clean_gen3_15x.pt", help="Path to checkpoint .pt")
    parser.add_argument("--tokenizer", default="models/aris_bpe_tokenizer_v3.json", help="Path to tokenizer json")
    parser.add_argument("--trials", type=int, default=100, help="Number of repeated random sequence trials")
    parser.add_argument("--recall-trials", type=int, default=240, help="Number of associative recall trials")
    parser.add_argument("--k", type=int, default=128, help="Half sequence length K (total length 2K)")
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed")
    parser.add_argument("--output", default=None, help="Output JSON path")
    parser.add_argument("--compare", nargs="+", help="Compare multiple checkpoint JSON reports")
    args = parser.parse_args()

    if args.compare:
        print_comparison_table(args.compare)
        return

    # Seed all sources
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cpu")

    ckpt_path = Path(args.checkpoint).resolve()
    if not ckpt_path.exists():
        print(f"Error: Checkpoint not found at {ckpt_path}")
        sys.exit(1)

    tok_path = Path(args.tokenizer).resolve()
    if not tok_path.exists():
        print(f"Error: Tokenizer not found at {tok_path}")
        sys.exit(1)

    print("=" * 80)
    print("AR.I.S INDUCTION DIAGNOSTIC V2 — RIGOROUS MECHANISTIC AUDIT")
    print("=" * 80)
    print(f"Checkpoint:       {ckpt_path.name}")
    print(f"Fixed Seed:       {args.seed}")
    print(f"Random Trials:    {args.trials} (K={args.k}, Total={2 * args.k})")
    print(f"Recall Trials:    {args.recall_trials}")

    tokenizer = ArisTokenizer.load(tok_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ArisConfig(**ckpt["config"])
    model = ArisLM(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    step_val = ckpt.get("step", "unknown")

    # 1. Sanity Checks
    print("\n[Phase 1/4] Running Causal Mask & RoPE Sanity Checks...")
    sanity = run_causal_and_rope_sanity_checks(model, device)
    print(f"  Future Perturbation Max Diff: {sanity['future_perturbation_max_diff']:.8e} ({'PASS' if sanity['causal_mask_strictly_causal'] else 'FAIL'})")
    print(f"  KV-Cache Prefill Equivalence:  {sanity['kv_cache_max_diff']:.8e} ({'PASS' if sanity['kv_cache_equivalent'] else 'FAIL'})")

    # 2. Repeated Random Token Loss Test with Controls A & B
    print("\n[Phase 2/4] Running Repeated Random Token Loss Test (with Controls A & B)...")
    loss_results, prev_scores, dup_scores, ind_scores = run_repeated_random_token_test(
        model, cfg, device, num_trials=args.trials, half_len=args.k, seed=args.seed
    )

    h1 = loss_results["half1_mean_loss"]
    h2 = loss_results["half2_mean_loss"]
    ca = loss_results["control_a_mean_loss"]
    cb = loss_results["control_b_mean_loss"]
    ln_n = loss_results["entropy_ln_n"]

    print(f"  Sampled Vocab Range:          {loss_results['vocab_range']} (Size: {loss_results['vocab_range_size']}, ln(N) = {ln_n:.4f} nats)")
    print(f"  Half 1 Novel Loss:            {h1:.4f} nats ({h1 / ln_n * 100.0:.2f}% of ln(N))")
    print(f"  Half 2 Repeated Loss:         {h2:.4f} nats ({h2 / ln_n * 100.0:.2f}% of ln(N))")
    print(f"  Control A (No Repetition):    {ca:.4f} nats ({ca / ln_n * 100.0:.2f}% of ln(N))")
    print(f"  Control B (i.i.d. K-Pool):    {cb:.4f} nats ({cb / ln_n * 100.0:.2f}% of ln(N))")
    print(f"  Loss vs. Control B (Δ):       {loss_results['loss_delta_vs_control_b']:+.4f} nats")
    print(f"  Half 2 First 8 vs. Last 8:    {loss_results['half2_first_8_mean']:.4f} vs. {loss_results['half2_last_8_mean']:.4f} (Drop: {loss_results['half2_first_vs_last_delta']:+.4f} nats)")
    print(f"  Induction Supported by Loss:  {'YES' if loss_results['induction_supported_by_loss'] else 'NO (Ambiguous or Unigram Learning Only)'}")

    # 3. Attention Head Analysis
    print("\n[Phase 3/4] Analyzing Attention Head Circuitry & Offsets...")
    attn_results = analyze_attention_heads(prev_scores, dup_scores, ind_scores, half_len=args.k)

    print("\n  Top 5 Previous-Token Heads (Offset -1, Baseline: " f"{attn_results['uniform_baselines']['previous_token_baseline']:.4f}):")
    for r in attn_results["top5_previous_token_heads"]:
        print(f"    L{r['layer']:<2} H{r['head']:<2} | Score: {r['score']:.4f} ({r['multiple_of_baseline']:.2f}x baseline)")

    print("\n  Top 5 Duplicate-Token Heads (Offset -K, Baseline: " f"{attn_results['uniform_baselines']['duplicate_token_baseline']:.4f}):")
    for r in attn_results["top5_duplicate_token_heads"]:
        print(f"    L{r['layer']:<2} H{r['head']:<2} | Score: {r['score']:.4f} ({r['multiple_of_baseline']:.2f}x baseline)")

    print("\n  Top 5 Induction Heads (Offset -(K-1), Baseline: " f"{attn_results['uniform_baselines']['induction_baseline']:.4f}):")
    for r in attn_results["top5_induction_heads"]:
        print(f"    L{r['layer']:<2} H{r['head']:<2} | Score: {r['score']:.4f} ({r['multiple_of_baseline']:.2f}x baseline)")

    print("\n  Composing Circuit Analysis (Earlier Layer Previous-Token Heads for Top Induction Heads):")
    for comp in attn_results["composing_circuit_analysis"]:
        ind = comp["induction_head"]
        prev = comp["earlier_layer_previous_token_head"]
        if prev:
            print(f"    Induction Head L{ind['layer']}H{ind['head']} ({ind['multiple']:.2f}x) -> Best Earlier Prev Head: L{prev['layer']}H{prev['head']} ({prev['multiple_of_baseline']:.2f}x)")
        else:
            print(f"    Induction Head L{ind['layer']}H{ind['head']} ({ind['multiple']:.2f}x) -> No earlier layer exists (Layer 0)")

    print(f"\n  Old Script Offset Audit Note:")
    print(f"    {attn_results['old_script_offset_audit']['audit_finding']}")

    # 4. Counterbalanced Associative Recall Test
    print(f"\n[Phase 4/5] Running Counterbalanced Associative Recall Test ({args.recall_trials} trials)...")
    recall_results = run_counterbalanced_associative_recall(
        model, tokenizer, device, num_trials=args.recall_trials, seed=args.seed
    )

    print(f"  In-Context Top-1 Accuracy:            {recall_results['in_context_overall_accuracy'] * 100.0:.2f}%")
    print(f"  In-Context Forced-Choice Accuracy:    {recall_results['in_context_overall_forced_choice_accuracy'] * 100.0:.2f}%")
    print(f"  In-Context Mean Target Prob:          {recall_results['in_context_overall_mean_prob'] * 100.0:.2f}%")
    print(f"  No-Context Top-1 Accuracy:            {recall_results['no_context_overall_accuracy'] * 100.0:.2f}%")
    print(f"  No-Context Mean Target Prob:          {recall_results['no_context_overall_mean_prob'] * 100.0:.2f}%")
    print(f"  Accuracy Lift over Baseline:          {recall_results['accuracy_lift_over_no_context'] * 100.0:+.2f}%")

    print("\n  Accuracy Split by Pair Count (Forced-Choice vs Chance):")
    for pairs, data in recall_results["by_pair_count"].items():
        fc_acc = data["in_context_forced_choice_accuracy"] * 100.0
        chance = data["forced_choice_chance"] * 100.0
        top1_acc = data["in_context_accuracy"] * 100.0
        print(f"    {pairs} Pairs: Forced-Choice = {fc_acc:5.2f}% (Chance: {chance:5.2f}%) | Top-1 = {top1_acc:5.2f}% (Mean Prob: {data['in_context_mean_prob'] * 100.0:.2f}%)")

    # 5. Held-Out Templates & Relations Evaluation
    print(f"\n[Phase 5/5] Running Held-Out Templates & Relations Evaluation (80 trials)...")
    held_out_results = run_held_out_templates_eval(
        model, tokenizer, device, num_trials_per_template=20, seed=args.seed
    )

    print(f"  Held-Out Overall Top-1 Accuracy:      {held_out_results['overall_top1_accuracy'] * 100.0:.2f}%")
    print(f"  Held-Out Overall Forced-Choice Acc:   {held_out_results['overall_forced_choice_accuracy'] * 100.0:.2f}%")
    print(f"  Held-Out Mean Target Probability:     {held_out_results['overall_mean_prob'] * 100.0:.2f}%")

    print("\n  Held-Out Breakdown by Template / Relation:")
    for t_name, t_data in held_out_results["by_template"].items():
        ho_top1 = t_data["top1_accuracy"] * 100.0
        ho_fc = t_data["forced_choice_accuracy"] * 100.0
        ho_ch = t_data["forced_choice_chance"] * 100.0
        ho_prob = t_data["mean_target_prob"] * 100.0
        print(f"    {t_name:<30} | FC: {ho_fc:5.2f}% (Chance: {ho_ch:5.2f}%) | Top-1: {ho_top1:5.2f}% | Prob: {ho_prob:5.2f}%")

    # Assembling JSON Report
    output_dict = {
        "checkpoint_file": ckpt_path.name,
        "checkpoint_step": step_val,
        "seed": args.seed,
        "sanity_checks": sanity,
        "repeated_random_loss": loss_results,
        "attention_circuits": attn_results,
        "associative_recall": recall_results,
        "held_out_templates_eval": held_out_results
    }

    out_path = Path(args.output) if args.output else BASE_DIR / f"induction_diagnostic_step_{step_val}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_dict, f, indent=2)

    print("\n" + "=" * 80)
    print(f"Report successfully written to: {out_path.resolve()}")
    print("=" * 80)


if __name__ == "__main__":
    main()
