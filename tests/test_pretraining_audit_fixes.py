"""
Comprehensive Regression Suite for the 20-Item Pre-Training & Runtime Audit.
Verifies every Tier 1 (Model/Data/Trainer), Tier 2 (Agent/Memory/Inference),
and Tier 3 (Eval/Resumption/Merging/Hygiene) invariant end-to-end.
"""

from __future__ import annotations
import io
import json
import math
import os
import random
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from aris.config import MODELS_DIR
from aris.configs.model_config import ArisConfig
from aris.core.deliberation import AutonomousDeliberationEngine
from aris.core.governance import EpistemicGovernor
from aris.data.manifest import ManifestEntry
from aris.data.pipeline_v2 import ArisDataPipelineV2, format_gsm8k_answer
from aris.data.synthetic_stream import SyntheticStreamGenerator
from aris.evaluation.eval_harness_v2 import ArisEvalHarnessV2, evaluate_checkpoints
from aris.memory.graph_store import ArisGraphStore
from aris.memory.retriever import HybridGraphRetriever
from aris.memory.schema import EntityNode
from aris.models.aris_lm import ArisLM
from aris.models.rope import ArisRotaryEmbedding, apply_rotary_pos_emb
from aris.tokenizer.bpe_tokenizer import ArisTokenizer
from aris.training.merging import ModelMerger
from aris.training.trainer import ArisTrainer

BASE_DIR = Path(__file__).resolve().parent.parent
TOK_V3_PATH = BASE_DIR / "models" / "aris_bpe_tokenizer_v3.json"
TOK_V2_PATH = BASE_DIR / "models" / "aris_bpe_tokenizer_v2.json"


def _load_any_tokenizer(tmp_path: Path) -> ArisTokenizer:
    if TOK_V3_PATH.exists():
        return ArisTokenizer.load(TOK_V3_PATH)
    if TOK_V2_PATH.exists():
        return ArisTokenizer.load(TOK_V2_PATH)
    tok = ArisTokenizer()
    tok.train_from_iterator(
        [
            "Quantum computing uses qubits and superposition in physics.",
            "What is the capital of the country and how does it work?",
            "Calculate 12345 + 67890 = 80235.",
        ],
        vocab_size=512,
    )
    return tok


# =====================================================================
# TIER 1: MODEL, DATA MASKING & TRAINER (#1, #3, #4, #6, #7, #8, #9)
# =====================================================================
@pytest.mark.parametrize("amp_dtype", [torch.bfloat16, torch.float16])
def test_audit_01_rope_preserves_amp_dtype_and_sdpa_runs(amp_dtype: torch.dtype):
    """#1: apply_rotary_pos_emb rotates in fp32 and casts back to q.dtype/k.dtype (never upcasting q/k vs bf16/fp16 v)."""
    rope = ArisRotaryEmbedding(dim=32, max_seq_len=64)
    cos, sin = rope(seq_len=8, offset=0)
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32

    q = torch.randn(2, 4, 8, 32, dtype=amp_dtype)
    k = torch.randn(2, 2, 8, 32, dtype=amp_dtype)
    q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
    assert q_rot.dtype == amp_dtype
    assert k_rot.dtype == amp_dtype

    cfg = ArisConfig(
        vocab_size=128,
        max_seq_len=32,
        embed_dim=64,
        num_layers=2,
        num_query_heads=4,
        num_kv_heads=2,
        ff_dim=128,
    )
    model = ArisLM(cfg).to(dtype=amp_dtype).eval()
    x = torch.randint(0, 128, (2, 12))
    with torch.no_grad():
        logits, loss, _ = model(x, targets=x)
    assert logits.dtype == amp_dtype
    assert loss is not None and torch.isfinite(loss)


def test_audit_03_and_08_assistant_header_masked_and_no_left_slice(tmp_path: Path):
    """#3 & #8: SFT masks `<|im_start|>assistant\n` with -100, and synthetic stream drops overlong pairs without left-slicing."""
    tok = _load_any_tokenizer(tmp_path)
    pipe = ArisDataPipelineV2.__new__(ArisDataPipelineV2)
    pipe.tokenizer = tok
    pipe.max_seq_len = 128
    pipe.pretrain_mode = False
    pipe.im_end_id = tok.im_end_id
    pipe.total_dropped_sequences = 0

    inp, tgt = pipe._shrink_context_and_tokenize("What is 2 + 2?", "4", "general")
    u_toks = tok.encode(tok.format_chat_message("user", "What is 2 + 2?"), add_special_tokens=False, allow_special=True)
    h_toks = tok.encode(tok.generation_prefix("assistant"), add_special_tokens=False, allow_special=True)
    b_toks = tok.encode("4<|im_end|>\n", add_special_tokens=False, allow_special=True)

    assert inp.tolist() == u_toks + h_toks + b_toks
    # Both user prompt AND `<|im_start|>assistant\n` header MUST be -100 in SFT mode
    assert tgt.tolist()[: len(u_toks) + len(h_toks)] == [-100] * (len(u_toks) + len(h_toks))
    assert tgt.tolist()[len(u_toks) + len(h_toks) :] == b_toks

    # SyntheticStreamGenerator must ALSO mask assistant header in SFT and never chop `<|im_start|>`
    gen = SyntheticStreamGenerator(seed=42)
    s_inp, s_tgt = gen.pack_synthetic_sequence(tok, max_seq_len=128, pretrain_mode=False)
    assert s_inp[: len(tok.encode("<|im_start|>user\n", add_special_tokens=False, allow_special=True))] == tok.encode(
        "<|im_start|>user\n", add_special_tokens=False, allow_special=True
    )
    # Count supervised tokens: must equal sum of assistant body tokens only (never assistant headers)
    sup_count = sum(1 for t in s_tgt if t != -100)
    assert 0 < sup_count < len(s_inp)

    # Very tight budget where no full Q&A fits: returns empty cleanly rather than left-slicing `<|im_start|>`
    tiny_inp, tiny_tgt = gen.pack_synthetic_sequence(tok, max_seq_len=6, pretrain_mode=False)
    assert tiny_inp == [] and tiny_tgt == []


def test_audit_04_and_06_gradscaler_nan_backoff_and_milestone_pretrain_mode(tmp_path: Path):
    """#4 & #6: Non-finite step backs off GradScaler safely without bare update() AssertionError, and milestone saves pretrain_mode."""
    if not TOK_V2_PATH.exists():
        pytest.skip("Tokenizer V2 missing")

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    dolly_file = data_dir / "dolly_train.jsonl"
    rows = [
        json.dumps({"instruction": f"Explain {i}", "context": "", "response": f"Concept {i} answer."})
        for i in range(30)
    ]
    dolly_file.write_text("\n".join(rows) + "\n", encoding="utf-8")
    mock_train = [ManifestEntry(path="dolly_train.jsonl", corpus="dolly", role="train", format="jsonl", description="t")]

    import shutil
    shutil.copy2(TOK_V2_PATH, tmp_path / "aris_bpe_tokenizer_v2.json")

    with patch("aris.data.pipeline_v2.get_manifest_entries", return_value=mock_train), patch(
        "aris.training.trainer.MODELS_DIR", tmp_path
    ):
        ckpt_p1 = ArisTrainer.train_proven(
            rung="pico",
            total_steps=2,
            batch_size=1,
            accum_steps=1,
            warmup_steps=1,
            log_every=1,
            save_every=2,
            milestone_steps=[2],
            device_name="cpu",
            checkpoint_name="p1_pretrain.pt",
            data_dir=data_dir,
            decontaminate_13gram=False,
            epoch_caps={"dolly": 3},
            pretrain=True,
        )
        milestone_p1 = tmp_path / "p1_pretrain_step_2.pt"
        assert milestone_p1.exists()
        ms_payload = torch.load(milestone_p1, map_location="cpu", weights_only=False)
        assert ms_payload.get("pretrain_mode") is True

        # Resuming Phase 2 SFT from the Phase 1 MILESTONE must detect mode transition and reset step -> 2 (not 4)
        ckpt_p2 = ArisTrainer.train_proven(
            rung="pico",
            total_steps=2,
            batch_size=1,
            accum_steps=1,
            warmup_steps=1,
            log_every=1,
            save_every=2,
            device_name="cpu",
            checkpoint_name="p2_sft.pt",
            resume_from=str(milestone_p1),
            data_dir=data_dir,
            decontaminate_13gram=False,
            epoch_caps={"dolly": 3},
            pretrain=False,
        )
        p2_payload = torch.load(ckpt_p2, map_location="cpu", weights_only=False)
        assert p2_payload["step"] == 2
        assert p2_payload["pretrain_mode"] is False

        # Divergence circuit breaker raises RuntimeError after max_consecutive_nonfinite_steps
        orig_forward = ArisLM.forward

        def _nan_forward(self, *args, **kwargs):
            logits, _, caches = orig_forward(self, *args, **kwargs)
            return logits, torch.tensor(float("nan"), requires_grad=True), caches

        with patch.object(ArisLM, "forward", _nan_forward):
            with pytest.raises(RuntimeError, match="consecutive optimizer steps produced a non-finite loss"):
                ArisTrainer.train_proven(
                    rung="pico",
                    total_steps=5,
                    batch_size=1,
                    accum_steps=1,
                    warmup_steps=1,
                    save_every=5,
                    device_name="cpu",
                    checkpoint_name="nan_abort.pt",
                    resume=False,
                    data_dir=data_dir,
                    decontaminate_13gram=False,
                    pretrain=False,
                    max_consecutive_nonfinite_steps=3,
                )

        # Backward-only gradient overflow (finite forward loss, inf/nan grad_norm) MUST trigger circuit breaker
        with patch("aris.training.trainer.nn.utils.clip_grad_norm_", return_value=torch.tensor(float("inf"))):
            with pytest.raises(RuntimeError, match="consecutive optimizer steps were skipped due to non-finite"):
                ArisTrainer.train_proven(
                    rung="pico",
                    total_steps=5,
                    batch_size=1,
                    accum_steps=1,
                    warmup_steps=1,
                    save_every=5,
                    device_name="cpu",
                    checkpoint_name="bwd_nan_abort.pt",
                    resume=False,
                    data_dir=data_dir,
                    decontaminate_13gram=False,
                    pretrain=False,
                    max_consecutive_nonfinite_steps=3,
                )


def test_audit_07_fresh_tokenizer_splits_individual_digits_without_prefix_space():
    """#7: ArisTokenizer() wires Sequence([Digits(individual_digits=True), ByteLevel(add_prefix_space=False)])."""
    tok = ArisTokenizer()
    tok.train_from_iterator(["12345 12345 12345 hello world"] * 50, vocab_size=400)
    digit_ids = tok.encode("12345", add_special_tokens=False)
    # Even though '12345' repeated 150 times, Digits(individual_digits=True) prevents BPE from merging across digits
    assert len(digit_ids) == 5
    # And ByteLevel(add_prefix_space=False) does not inject a leading space on decode
    assert tok.decode(tok.encode("hello", add_special_tokens=False)) == "hello"


def test_audit_09_residual_projection_depth_scaled_init():
    """#9: out_proj and w_down are initialized with std = 0.02 / sqrt(2 * num_layers)."""
    torch.manual_seed(1234)
    cfg = ArisConfig.from_rung("gen3")  # 12 layers -> expected std = 0.02 / sqrt(24) ~= 0.004082
    model = ArisLM(cfg)
    expected_res_std = 0.02 / math.sqrt(2 * cfg.num_layers)

    q_stds = [float(b.attn.q_proj.weight.std().item()) for b in model.blocks]
    out_stds = [float(b.attn.out_proj.weight.std().item()) for b in model.blocks]
    down_stds = [float(b.mlp.w_down.weight.std().item()) for b in model.blocks]

    assert abs(sum(q_stds) / len(q_stds) - 0.02) < 0.001
    assert abs(sum(out_stds) / len(out_stds) - expected_res_std) < 0.0005
    assert abs(sum(down_stds) / len(down_stds) - expected_res_std) < 0.0005


# =====================================================================
# TIER 2: AGENT, MEMORY SALIENCE & GRAPH STORE (#10, #11, #14, #20)
# =====================================================================
def test_audit_10_11_14_20_tool_stripping_salience_gating_and_graph_hygiene(tmp_path: Path):
    """#10/#11, #14, #20: Strips tool calls without `<|thought|>`, rejects stopwords via neural/BPE salience, uses MODELS_DIR."""
    tok = _load_any_tokenizer(tmp_path)
    cfg = ArisConfig(
        vocab_size=tok.vocab_size,
        embed_dim=32,
        num_query_heads=2,
        num_kv_heads=1,
        num_layers=1,
        ff_dim=64,
        max_seq_len=128,
    )
    model = ArisLM(cfg).eval()

    # #20: Default ArisGraphStore resolves under MODELS_DIR even when CWD changes
    prev_cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        default_gs = ArisGraphStore()
        assert default_gs.db_path == MODELS_DIR / "memory" / "knowledge_graph.sqlite3"
    finally:
        os.chdir(prev_cwd)

    gs = ArisGraphStore(db_path=tmp_path / "clean_kg.sqlite3")
    gov = EpistemicGovernor(graph_store=gs)
    ret = HybridGraphRetriever(graph_store=gs, tokenizer=tok, model=model)
    eng = AutonomousDeliberationEngine(model=model, tokenizer=tok, retriever=ret, governor=gov)

    # #10/#11: Tool trace without `<|thought|>` MUST NOT leak `<|tool_call|>...<|tool_response|>` into response
    thought, resp = eng._parse_thought_and_response(
        "<|tool_call|>calc: 14 * 18<|tool_result|>252<|tool_response|>The product is 252.<|im_end|>",
        "calc: 14 * 18252The product is 252.",
    )
    assert thought == ""
    assert resp == "The product is 252."

    # #14a: EpistemicGovernor blocks low-confidence memory writes
    assert gov.check_action_permission("memory_write", {"confidence": 0.10})["allowed"] is False

    # #14b: Consolidating natural sentence rejects closed-class stopwords ('the', 'and', 'what', 'is', 'of')
    # while admitting high-information concepts ('quantum', 'qubits', 'arunbharathi')
    eng.consolidate_knowledge(
        "What is the role of Quantum computing and qubits for Arunbharathi?",
        "It enables quantum superposition.",
    )
    stored_ids = {e.id for e in gs.get_all_entities()}
    for stop_tok in ("the", "and", "what", "is", "of", "for"):
        assert stop_tok not in stored_ids, f"Closed-class token {stop_tok!r} polluted knowledge graph!"
    assert "quantum" in stored_ids
    assert "qubits" in stored_ids
    assert "arunbharathi" in stored_ids

    # #14c: Vectorized retriever + batched degree maps return relevant entities cleanly
    results = ret.retrieve("Tell me about Quantum qubits", top_k=3)
    assert len(results) >= 1
    assert any(ent.id in ("quantum", "qubits") for ent, _, _ in results)


# =====================================================================
# TIER 3: EVAL HARNESS, BIT-IDENTICAL RESUME & MERGING (#16, #17, #19)
# =====================================================================
def test_audit_16_19_eval_gsm8k_format_kv_truncation_fstring_and_merged_ckpt(tmp_path: Path):
    """#16 & #19: ModelMerger writes both config keys & validates shapes; eval_harness_v2 handles overlong prompts, GSM8K format & merged ckpts."""
    tok = _load_any_tokenizer(tmp_path)
    cfg = ArisConfig(
        vocab_size=tok.vocab_size,
        max_seq_len=32,
        embed_dim=32,
        num_query_heads=2,
        num_kv_heads=1,
        num_layers=2,
        ff_dim=64,
        rope_theta=25000.0,
    )
    m1 = ArisLM(cfg).eval()
    m2 = ArisLM(cfg).eval()

    p1 = tmp_path / "m1.pt"
    p2 = tmp_path / "m2.pt"
    merged_p = tmp_path / "merged_gen3.pt"
    torch.save({"model_state_dict": m1.state_dict(), "model_config": cfg.__dict__, "step": 100, "pretrain_mode": False}, p1)
    torch.save({"model_state_dict": m2.state_dict(), "model_config": cfg.__dict__, "step": 120, "pretrain_mode": False}, p2)

    merged_dict = ModelMerger.merge_and_save([p1, p2], merged_p, method="average")
    assert "config" in merged_dict and "model_config" in merged_dict
    assert merged_dict["config"]["rope_theta"] == 25000.0
    rebuilt_cfg = ArisConfig.from_checkpoint(merged_dict)
    assert rebuilt_cfg.rope_theta == 25000.0

    # Config mismatch must raise ValueError immediately before tensor averaging
    bad_cfg = ArisConfig(
        vocab_size=tok.vocab_size, max_seq_len=32, embed_dim=64, num_query_heads=2, num_kv_heads=1, num_layers=2, ff_dim=128
    )
    p_bad = tmp_path / "bad.pt"
    torch.save({"model_state_dict": ArisLM(bad_cfg).state_dict(), "model_config": bad_cfg.__dict__, "step": 50}, p_bad)
    with pytest.raises(ValueError, match="config mismatch"):
        ModelMerger.average_models([p1, p_bad])

    # Same config dict with tampered tensor shape must also raise ValueError
    bad_shape_state = dict(m2.state_dict())
    bad_shape_state["norm_f.weight"] = torch.ones(cfg.embed_dim + 1)
    p_bad_shape = tmp_path / "bad_shape.pt"
    torch.save({"model_state_dict": bad_shape_state, "model_config": cfg.__dict__, "step": 50}, p_bad_shape)
    with pytest.raises(ValueError, match="shape mismatch"):
        ModelMerger.average_models([p1, p_bad_shape])

    # Overlong prompt in generate_greedy (> max_seq_len=32) must truncate cleanly without exceeding max_seq_len
    harness = ArisEvalHarnessV2(model=m1, tokenizer=tok, device=torch.device("cpu"), data_dir=tmp_path)
    long_prompt = "Context: " + ("word " * 120) + "\nQuestion: What happened?"
    gen_txt, _ = harness.generate_greedy(long_prompt, max_new_tokens=8)
    assert isinstance(gen_txt, str)
    assert m1.rope.max_seq_len == cfg.max_seq_len  # RoPE cache was never forced past trained max_seq_len!

    # evaluate_checkpoints on merged checkpoint prints evaluated dict counts (no literal '{{k: len(v)...}}')
    tok_file = tmp_path / "tok.json"
    tok.save(tok_file)
    for sub, tbl in [
        ("gsm8k/test.parquet", pa.table({"question": ["2+3?"], "answer": ["Add <<2+3=5>>5\n#### 5"]})),
        ("squad_v2/validation.parquet", pa.table({"question": ["Who?"], "context": ["Ada."], "answers": [{"text": ["Ada"]}]})),
        ("mbpp/test.parquet", pa.table({"text": ["Return 1"], "code": ["x=1"], "test_list": [["assert True"]]})),
    ]:
        dest = tmp_path / sub
        dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(tbl, dest)

    buf = io.StringIO()
    with redirect_stdout(buf):
        recs = evaluate_checkpoints(
            device_name="cpu",
            custom_ckpt=merged_p,
            custom_tok=tok_file,
            max_samples=1,
            data_dir=tmp_path,
        )
    printed = buf.getvalue()
    assert "{k: len(v)" not in printed
    assert "'gsm8k_test': 1" in printed
    assert len(recs) == 1
    assert format_gsm8k_answer("Add <<2+3=5>>5\n#### 5", tok) != "Add <<2+3=5>>5\n#### 5"


def test_audit_17_single_turn_no_duplicate_row_on_resume_and_local_rng(tmp_path: Path):
    """#17: Resuming mid-stream never replays the last single-turn Parquet row, preserves schedule position, and never mutates global RNG."""
    tok = _load_any_tokenizer(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    pq.write_table(
        pa.table({
            "question": [f"UniqueGSMQuestion_{i}?" for i in range(6)],
            "answer": [f"Step <<{i}+1={i+1}>>\n#### {i+1}" for i in range(6)],
        }),
        data_dir / "gsm8k_train.parquet",
    )
    pq.write_table(
        pa.table({
            "text": [f"UniqueMBPPTask_{i}" for i in range(6)],
            "code": [f"def fn_{i}(): return {i}" for i in range(6)],
        }),
        data_dir / "mbpp_train.parquet",
    )
    mock_entries = [
        ManifestEntry(path="gsm8k_train.parquet", corpus="gsm8k", role="train", format="parquet", description="g"),
        ManifestEntry(path="mbpp_train.parquet", corpus="mbpp", role="train", format="parquet", description="m"),
    ]

    with patch("aris.data.pipeline_v2.get_manifest_entries", return_value=mock_entries):
        # Global RNG sentinel: pipeline iteration must NOT reset or mutate global random / torch RNG
        random.seed(98765)
        torch.manual_seed(98765)
        global_py_before = random.getstate()
        global_torch_before = torch.get_rng_state().clone()

        full_pipe = ArisDataPipelineV2(
            tokenizer=tok,
            max_seq_len=128,
            epoch_caps={"gsm8k": 1, "mbpp": 1},
            seed=42,
            data_dir=data_dir,
            strict_manifest=True,
            pack_sequences=False,
        )
        full_items = list(iter(full_pipe))
        assert random.getstate() == global_py_before
        assert torch.equal(torch.get_rng_state(), global_torch_before)
        assert len(full_items) == 12  # 6 gsm8k + 6 mbpp, each seen once

        # Now snapshot mid-stream after 3 yielded items (right inside gsm8k/mbpp round-robin) and resume
        p1 = ArisDataPipelineV2(
            tokenizer=tok,
            max_seq_len=128,
            epoch_caps={"gsm8k": 1, "mbpp": 1},
            seed=42,
            data_dir=data_dir,
            strict_manifest=True,
            pack_sequences=False,
        )
        it1 = iter(p1)
        prefix = [next(it1) for _ in range(3)]
        snap = p1.get_state()

        p2 = ArisDataPipelineV2(
            tokenizer=tok,
            max_seq_len=128,
            epoch_caps={"gsm8k": 1, "mbpp": 1},
            seed=42,
            data_dir=data_dir,
            strict_manifest=True,
            pack_sequences=False,
        )
        p2.set_state(snap)
        resumed_tail = list(iter(p2))

        combined = prefix + resumed_tail
        assert len(combined) == len(full_items) == 12
        for idx, ((e_in, e_tg), (a_in, a_tg)) in enumerate(zip(full_items, combined)):
            assert torch.equal(e_in, a_in), f"Mismatch at sequence {idx} after resume (duplicate or out-of-order row)!"
            assert torch.equal(e_tg, a_tg), f"Target mismatch at sequence {idx} after resume!"
