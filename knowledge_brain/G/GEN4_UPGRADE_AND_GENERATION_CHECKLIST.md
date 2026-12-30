# Gen 4 Upgrade & Reusable Generation Upgrade Checklist

## 1. Gen 4 Architecture Specification
Gen 4 (**Phase 2: Tool Practice & Observation Loops**) scales the model from Gen 3 (`63.59M` params, `1,024` context) to **`148.67M` parameters** (`148,665,216` exact) and **`2,048` context** while reusing the frozen **V3 Tokenizer (`16,384` vocab)**, which already includes all Gen 4 control tokens (`<|im_start|>`, `<|im_end|>`, `<|thought|>`, `<|thought_end|>`, `<|tool_call|>`, `<|tool_result|>`, `<|tool_response|>`, `<|plan|>`).

| Parameter | Gen 3 (`medium` / `gen3`) | Gen 4 (`large` / `gen4`) |
|---|---|---|
| `vocab_size` | `16,384` (V3) | `16,384` (V3) |
| `max_seq_len` | `1,024` | `2,048` |
| `embed_dim` | `640` | `896` |
| `num_layers` | `12` | `16` |
| `num_query_heads` / `num_kv_heads` | `10 / 2` (`head_dim=64`) | `14 / 2` (`head_dim=64`) |
| `ff_dim` | `1,792` | `2,432` |
| `rope_theta` | `25,000.0` | `50,000.0` |
| `expected_param_count()` | `63,585,920` | `148,665,216` |

## 2. Files Involved in Any New Generation Upgrade (Skill Blueprint)
1. **Roadmap & Spec**: `knowledge_brain/G/GENERATIONAL_EVOLUTION_ROADMAP.md`, `knowledge_brain/S/SCALING_ROADMAP.md`, `knowledge_brain/INDEX.md`
2. **Tokenizer (only if new control tokens or vocab size changes)**: `aris/tokenizer/bpe_tokenizer.py`, `models/aris_bpe_tokenizer_v*.json`
3. **Model Rung Registry (Single Source of Truth)**: `aris/configs/model_config.py` (`ArisConfig.SUPPORTED_RUNGS` & `ArisConfig.from_rung`)
4. **Core Transformer / RoPE / Attention (only if new architectural primitives like MoE or Vision adapters are introduced)**: `aris/models/aris_lm.py`, `aris/models/attention.py`, `aris/models/rope.py`
5. **Data Pipelines (inherit `max_seq_len` automatically)**: `aris/data/web_stream.py`, `aris/data/pipeline_v2.py`, `aris/data/synthetic_stream.py`
6. **Training Engine (reads `ArisConfig.from_rung(rung)` dynamically)**: `aris/training/trainer.py`
7. **Evaluation Harness**: `aris/evaluation/eval_harness_v2.py`
8. **Inference, Deliberation & Chat CLI**: `aris/inference/generation.py`, `aris/core/deliberation.py`, `run.py`
9. **End-to-End Verification Suite**: `tests/test_gen4_end_to_end.py`

## 3. Gen 4 Brain-Driven Tool Suite & Non-Memorizing Curriculum
Python never routes user intents to tools. The Brain (`ArisLM`) reads the user's request, reasons inside `<|thought|>...<|thought_end|>`, and autonomously emits `<|tool_call|><tool>: <args><|tool_result|>`. Python executes the requested tool in a workspace-bounded, `EpistemicGovernor`-gated sandbox (`aris/core/deliberation.py`):

| Tool | Governance Tier | Purpose |
|---|---|---|
| `calc: <expr>` | Class 1 (`inference`) | Safe AST + 310-digit `Decimal` arithmetic |
| `memory_search: <query>` | Class 1 (`memory_read`) | Hybrid Graph RAG lookup (`top_k=3`) |
| `file_open: <path>` | Class 1 (`file_read`) | Workspace-scoped file/dir metadata & existence |
| `file_read: <path> [\| start-end]` | Class 1 (`file_read`) | Workspace-scoped UTF-8 file reading (bounded lines/chars) |
| `file_write: <path> \| <content>` | Class 3 (`file_write`, Tier 0 confirmation) | Atomic workspace-scoped file creation/update |
| `cmd: <command>` | Class 3 (`cmd_exec`, Tier 0 confirmation) | Workspace-scoped Command Prompt (`cmd.exe /c`) execution |
| `powershell: <command>` | Class 3 (`powershell_exec`, Tier 0 confirmation) | Workspace-scoped PowerShell execution |
| `browser_search: <query>` | Class 3 (`web_search`, Tier 0 confirmation) | Web search lookup (graceful offline error handling) |
| `image_analyze: <path>` | Class 1 (`file_read`) | Workspace-scoped PNG/JPEG/BMP header & dimension inspection (pure stdlib) |
| `image_generate: <path> \| <prompt>` | Class 3 (`file_write`, Tier 0 confirmation) | Procedural 128×128 RGB PNG generation (pure stdlib + numpy; Gen 7 upgrades to neural vision) |
| `audio_analyze: <path>` | Class 1 (`file_read`) | Workspace-scoped WAV duration, sample rate, RMS & peak inspection (`wave` + `numpy`) |
| `voice_generate: <path> \| <text>` | Class 3 (`file_write`, Tier 0 confirmation) | Procedural WAV tone synthesis (`wave` + `numpy`; Gen 8 upgrades to neural voice) |

### Separate Per-Tool Non-Memorizing Training Data & Quality Gate
- `aris/data/tool_curriculum.py` (`TOOL_CONTRACTS`, `ToolCurriculumGenerator`, 12 tools + 8 dependency/recovery chain patterns) and `scratch/generate_tool_training_data.py` generate separate per-tool `.jsonl` datasets (`data/tools/<tool>.jsonl` + `chains.jsonl`) across 7 scenario categories (`success`, `diverse_phrasing`, `failure_recovery`, `ambiguous_clarify`, `safety_boundary`, `complex_params`, `adversarial_conflict`).
- `aris/data/tool_validator.py` (`validate_trace`, `validate_jsonl_file`, `validate_dataset_dir`) enforces sequential non-nested tag structure, formal contract compliance, clarification integrity (no tool call on `ambiguous_clarify`), anti-boilerplate checks, and >=95% uniqueness before scaling.
- `ArisDataPipelineV2._shrink_context_and_tokenize(..., "tool_practice")` allowlists the 5 thought/tool special tokens while `_mask_tool_result_spans()` masks `<|tool_result|>...<|tool_response|>` with `-100` so the Brain learns **intent -> tool selection** and **observation -> grounded answer** without memorizing tool outputs.
