# Direct Web Token Pretraining (`WebTokenPipeline`)

## Overview
Standard modern LLMs (GPT, Llama, Qwen, SmolLM) learn broad language modeling, world knowledge, and induction circuits by training directly on **raw web text token streams** before Supervised Fine-Tuning (SFT).

`WebTokenPipeline` (`aris/data/web_stream.py`) adds first-class raw web token causal pretraining to AR.I.S alongside the existing manifest-driven ChatML pipeline (`ArisDataPipelineV2`).

---

## Key Mechanics
1. **Zero ChatML Wrapper**: Raw document text from any Parquet shard containing a `"text"` column (e.g. `HuggingFaceFW/fineweb-edu` `sample/10BT/*.parquet`) is tokenized directly via `tokenizer.encode(text, add_special_tokens=False)` followed by a single EOS delimiter (`<|endoftext|>` if present, else `<|im_end|>`).
2. **Zero-Padding Packing**: Tokenized documents are packed tightly into exact `max_seq_len` chunks (`1024` for `gen3`/`medium`, `384` for `small`/`pico`) for 100% GPU token efficiency.
3. **Block-Diagonal Document Isolation**: Every distinct document inside a packed chunk receives a strictly increasing integer `doc_id` starting at `0`, so `ArisLM` resets RoPE positions and blocks cross-document attention bleeding.
4. **Boundary-Safe Causal Targets**: Every token is supervised for next-token prediction, except the very first token of each *subsequent* document inside a packed chunk (`target = -100`).
5. **13-Gram Decontamination**: Filters web documents against held-out benchmark splits (GSM8K, MBPP, HotpotQA, SQuAD v2, QA-SRL, UltraChat test) using `_normalize_13gram_words` and `_hash_13gram_ints`.
6. **O(1) Cursor Resumption**: Checkpoint state saves `(epoch, file_idx, rg_idx, row_idx, carry_tokens, carry_is_doc_start)` for bit-identical resumption across Kaggle session restarts.

---

## Usage
```bash
# 1. Download FineWeb-Edu 10BT raw web shards + held-out benchmark datasets
python scratch/download_expanded_datasets.py --data-dir /kaggle/temp/aris_data --no-ud --web-shards 1

# 2. Pretrain directly on raw web tokens for 3,400 steps
python run.py train-lm --rung gen3 --web-tokens --steps 3400 --batch-size 8 --accum-steps 4 --save-every 500 --log-every 50 --data-dir /kaggle/temp/aris_data --backup-dir /kaggle/working/aris_backups

# 3. Evaluate on held-out benchmarks
python run.py eval --checkpoint models/aris_lm_clean_gen3_web_pretrain_10x.pt --data-dir /kaggle/temp/aris_data --samples 100 --device cuda
```

---

## Related Fixes
- Fixed `UnboundLocalError` in `ArisDataPipelineV2._iter_hotpotqa()` (`aris/data/pipeline_v2.py`), where `self.check_13gram_contamination(q, ctx_str, ans)` was called before `ctx_str` was constructed. Moved the check to immediately after `ctx_str = "\n".join(ctx_parts)`.
- Added `_cuda_supports_native_bf16()` in `aris/training/trainer.py` to require SM80+ hardware (and `including_emulation=False` where supported) so Tesla T4 (SM75) runs fast native `float16` Tensor Cores + `GradScaler` instead of software-emulated `bfloat16` (which capped throughput at ~4,120 tok/s).
- **Fix #4 (`aris/data/web_stream.py` L77–L84, L350–L452)**: Validated `max_seq_len >= 1`, `min_doc_chars >= 0`, `max_epochs >= 1` (rejecting `bool`), and made `get_state()`/`set_state()` atomic and fail-loud on `pipeline_type`, `vocab_size`, `num_shards`, missing/negative/out-of-range cursor fields, OOV/bool `carry_tokens`, and malformed `corpus_*` telemetry maps.
