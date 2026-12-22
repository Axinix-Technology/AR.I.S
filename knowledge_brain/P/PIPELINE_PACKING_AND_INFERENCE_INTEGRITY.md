# Pipeline Packing, Causality & Inference Integrity Fixes

## Overview
Deep module-by-module adversarial and line-by-line audits of the Model/Training/Data and Inference/Tokenizer/Memory stacks uncovered and resolved 7 root-cause bugs affecting Kaggle training pacing, cross-document loss bleed, KV-cache causality, SFT gradient weighting, and chat inference quality.

## Root-Cause Fixes Applied

1. **Packed-Sequence Budget Pacing (`aris/data/pipeline_v2.py`)**:
   - `_should_pace_defer()` previously divided raw unpacked `total_sequences_yielded` by `total_target_sequences` (packed 1,024-token sequences), exhausting `mbpp`/`gsm8k`/`dolly` ~5x too early.
   - Added `total_packed_sequences_yielded` incremented once per yielded packed sequence in `__iter__()`, serialized/restored in `get_state()` / `set_state()`, and used for pacing when `pack_sequences=True`.

2. **Cross-Document Boundary Loss Bleed (`aris/data/pipeline_v2.py`)**:
   - When packing 2nd+ documents into a `max_seq_len` block, `tgt[0]` is masked to `-100` so `doc1[-1]` never trains to predict `doc2[0]` while keeping `attn_mask=None, is_causal=True` for fast T4 SDPA.

3. **Chunked KV-Cache Causality (`aris/models/attention.py`)**:
   - Captured `past_len = prev_k.size(-2)` before cache concatenation and constructed an explicit `(T, past_len + T)` boolean causal `attn_mask` whenever `kv_cache is not None and T > 1`.

4. **SFT Micro-Batch Token Weighting & ETA (`aris/training/trainer.py`)**:
   - Replaced uniform `loss / accum_steps` with exact token-weighted `loss * (mb_valid / total_valid_tokens)` (skipping zero-valid-token steps) and aligned `step_window_tokens` with `y.numel()` for accurate ETA.

5. **Inference Repetition Penalty & Edge Cases (`aris/inference/generation.py`)**:
   - Applied `repetition_penalty` strictly to newly generated tokens (`generated_only`, never `input_ids`), returned `input_ids` immediately when `max_new_tokens <= 0`, and added a `torch.argmax` fallback if `probs` is non-finite or zero-sum.

6. **Graph RAG Relevance Gate & Chat Hygiene (`aris/memory/retriever.py`, `aris/core/deliberation.py`, `run.py`)**:
   - Added a minimum relevance gate (`dense_sim >= 0.25` or `overlap >= 0.15`) in `HybridGraphRetriever.retrieve()`.
   - Removed the `len(w) >= 3` surface guard in `consolidate_knowledge()`, removed untrained `system` role turns, added `max_seq_len - max_new_tokens` history trimming, and added V3 tokenizer auto-selection in `handle_chat()` for `vocab_size == 16384`.

## Verification
- `.\.venv\Scripts\python.exe -m pytest tests/test_preflight_pipeline.py -v`: `12 passed in 12.25s`.
- Verified and approved on disk by `red-team-hacker`.
