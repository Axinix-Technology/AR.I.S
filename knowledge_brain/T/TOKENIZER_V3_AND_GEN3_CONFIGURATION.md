# Tokenizer V3 & Gen 3 (1,024-Token Context) Architecture

## Overview
This document records the architectural specification and empirical validation of **AR.I.S Tokenizer V3** and the **Gen 3 Model Configuration** scaled to a **1,024-token active context window** and **16,384 vocabulary size**.

---

## 1. Tokenizer V3 Specifications (`aris_bpe_tokenizer_v3.json`)

- **Vocabulary Size**: **16,384** ($2^{14}$ exact power of 2 for maximum CUDA Tensor Core efficiency).
- **Pre-Tokenizer Pipeline**: `Sequence([Digits(individual_digits=True), ByteLevel(add_prefix_space=False)])`.
  - Splits all digits (0–9) individually to prevent arbitrary number merging and preserve arithmetic precision.
- **Decoder**: `ByteLevelDecoder()` ensuring lossless whitespace, indent, and binary round-tripping.
- **Native Tool-Calling & Deliberation Special Tokens**:
  - `0`: `<|pad|>`
  - `1`: `<|unk|>`
  - `2`: `<|bos|>`
  - `3`: `<|eos|>`
  - `4`: `<|im_start|>`
  - `5`: `<|im_end|>`
  - `6`: `<|thought|>`
  - `7`: `<|thought_end|>`
  - `8`: `<|tool_call|>`
  - `9`: `<|tool_response|>`
  - `10`: `<|tool_result|>`
  - `11`: `<|tool_def|>`
  - `12`: `<|plan|>`
  - `13`: `<|endoftext|>`
  - `14`: `<|fim_prefix|>`
  - `15`: `<|fim_middle|>`
  - `16`: `<|fim_suffix|>`
  - `17–64`: 48 Reserved future control slots.
- **Artifact SHA256**: `6f8ec982d060b553c0f7ddec4241a7d5b9464a0b831e02714b30e1a74fd09685`.

---

## 2. Gen 3 Model Architecture Specifications

- **Model Rung**: `gen3` / `medium`
- **Total Parameters**: **63,585,920** (~63.6M Parameters)
- **Active Context Window**: **1,024 tokens** (2.67× expansion over Gen 2's 384 tokens)
- **Hidden Dimension ($d_{model}$)**: 640
- **Number of Layers ($L$)**: 12 Decoder Blocks
- **Attention Type**: Grouped-Query Attention (GQA 5:1)
  - **Query Heads**: 10 (Head dimension = 64)
  - **KV Heads**: 2 (Head dimension = 64)
- **SwiGLU Intermediate Dimension ($d_{ff}$)**: 1,792
- **Positional Encoding**: Rotary Position Embeddings (RoPE) with `rope_theta = 25000.0`.
- **Weight Tying**: `tie_word_embeddings = True` (`tok_emb.weight` shared with `lm_head.weight`).

---

## 3. Empirical Domain Compression & Sequence Length Audit

Audited across **7,874 real manifest samples** spanning Code (MBPP), Math (GSM8K), Prose (SQuAD), and Multi-turn Chat (SmolTalk & Magpie):

### A. Domain Compression Benchmark (V2 8k vs V3 16k)
| Domain | Samples | Raw Bytes | V2 Tokens (8k) | V3 Tokens (16k) | V2 Bytes/Tok | V3 Bytes/Tok | Compression Gain |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Multi-turn Chat** | 2,500 | 11,598,277 | 3,069,012 | 2,627,792 | 3.78 | **4.41** | **+14.38%** |
| **Code (MBPP)** | 374 | 171,474 | 84,585 | 74,872 | 2.03 | **2.29** | **+11.48%** |
| **Prose / QA (SQuAD)** | 2,500 | 2,182,250 | 639,690 | 570,757 | 3.41 | **3.82** | **+10.78%** |
| **Math (GSM8K)** | 2,500 | 1,341,013 | 516,704 | 487,154 | 2.60 | **2.75** | **+5.72%** |
| **Total / Aggregate** | **7,874** | **15,293,014** | **4,309,991** | **3,760,575** | **3.55** | **4.07** | **+12.75%** |

*Aggregate Reduction*: Across the 7,874 tested samples, Tokenizer V3 saved **549,416 tokens** ($12.75\%$ sample-weighted reduction).

*Hardware & KV-Cache Accounting*:
- **KV-Cache Size per Sequence (Inference)**:
  $$M = 2 \times 12\text{ layers} \times 1024\text{ tokens} \times 2\text{ KV heads} \times 64\text{ dim} \times 2\text{ bytes} = \mathbf{6\text{ MiB per sequence}}$$
- **Hardware Precision Protocol**:
  - *Tesla T4 (Turing, Compute Capability 7.5)*: Does not support native BF16 Tensor Cores. Runs **AMP float16 with `torch.amp.GradScaler`**.
  - *Ampere / Hopper (A100, H100, RTX 3090/4090)*: Native **AMP bfloat16** without scaler.

*Note on Math*: Math compression gain is +5.72% (vs +11% to +14% for code/chat) because `Digits(individual_digits=True)` deliberately preserves single-digit atomicity, trading slight token expansion for exact numeric calculation fidelity.

### B. Sequence Length Percentiles & Context Retention (7,874 Samples)
| Metric | Tokenizer V2 (8k) | Tokenizer V3 (16k) | Empirical Shift |
| :--- | :--- | :--- | :--- |
| **Median (P50)** | 240.0 tokens | **219.0 tokens** | $-21.0$ tokens |
| **90th Percentile (P90)** | 1,758.4 tokens | **1,493.0 tokens** | $-265.4$ tokens |
| **95th Percentile (P95)** | 2,152.3 tokens | **1,835.3 tokens** | $-317.0$ tokens |
| **99th Percentile (P99)** | 3,285.9 tokens | **2,741.3 tokens** | $-544.6$ tokens |
| **Retention in 384 Window** | 76.53% | **78.49%** | Explains the 23.5% drops in Gen 2 |
| **Retention in 1,024 Window**| — | **83.48%** | **83.48% fit with zero context shrinking** |
| **Residual Truncation (>1024)**| — | **16.52%** | Long 8-12 turn Magpie dialogues |

---

## 4. Security & Integrity Update — Fix #1: Fail-Closed Plain Encoding

- **Root Cause**: `ArisTokenizer.encode()` and `encode_with_offsets()` previously called `self._tokenizer.encode(text)` directly, allowing literal `<|im_end|>`, `<|im_start|>`, `<|tool_call|>`, or `<|endoftext|>` inside untrusted raw web text, user inputs, or tool outputs to emit live control token IDs.
- **Fix**:
  - `encode(..., allow_special=False)` and `encode_with_offsets(..., allow_special=False)` in [bpe_tokenizer.py](file:///d:/Axinix%20Projects/AR.I.S/aris/tokenizer/bpe_tokenizer.py) now default to **fail-closed plain encoding** via cached `_refresh_special_cache()` + `_encode_plain_segment()` (splits literal special-token strings losslessly with **zero `U+200B` corruption**, guards 1-char head tokens, and enforces `add_special_tokens=False` on internal calls).
  - Updated all verified trusted protocol callers (`encode_chat`, `pipeline_v2.py`, `synthetic_stream.py`, `deliberation.py`, `eval_harness_v2.py`, `induction_diagnostic_v2.py`) to pass `allow_special=True` explicitly, and split tool outputs (`allow_special=False`) from `<|tool_response|>` (`allow_special=True`).
- **Verification**:
  - Second confirmation by `red-team-hacker`: **`SATISFIED`** (caught and fixed `eval_harness_v2.py:455` regression, latent 1-char special head bypass in `_encode_plain_segment`, and internal `add_special_tokens=False`).
  - Non-mocked milestone suite: `tests/test_fix1_special_token_safety.py` + `tests/test_tokenizer_v3.py` + `tests/test_web_stream.py` + `tests/test_pretraining_audit_fixes.py` (**24/24 passed**).
