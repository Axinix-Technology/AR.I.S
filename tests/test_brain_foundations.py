"""
Structural & Adversarial Verification Suite for AR.I.S Brain Foundations (Gate 0+):
  1. Zero cross-document attention leakage in packed sequences (block-diagonal mask + reset RoPE).
  2. RoPE registered buffer integrity + KV-cache offset invariant assertion.
  3. Tokenizer V3 special-token sync without vocab resize.
  4. Native `<|thought|>...<|thought_end|>` separation (no `<|im_end|>` deadlock).
  5. Closed-loop brain-emitted `<|tool_call|>` sandbox execution (`calc` & `memory_search`).
  6. Data pipeline zero blind left-truncation + GSM8K tool-call conversion + `-100` result masking.
  7. Anti-poisoning EpistemicGovernor (repetition NEVER upgrades lie to `verified`).
  8. ArisGraphStore relation deduplication, missing self-node, and foreign-key enforcement.
"""

from pathlib import Path
from unittest.mock import patch
import sqlite3
import pytest
import torch

from aris.configs.model_config import ArisConfig
from aris.core.deliberation import AutonomousDeliberationEngine
from aris.core.governance import EpistemicGovernor
from aris.data.pipeline_v2 import ArisDataPipelineV2
from aris.memory.graph_store import ArisGraphStore
from aris.memory.retriever import HybridGraphRetriever
from aris.memory.schema import EntityNode, RelationEdge
from aris.models.aris_lm import ArisLM
from aris.tokenizer.bpe_tokenizer import ArisTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
TOK_V3_PATH = BASE_DIR / "models" / "aris_bpe_tokenizer_v3.json"


def _make_tiny_model_and_tok(tmp_path):
    tok_path = tmp_path / "tok.json"
    tok = ArisTokenizer()
    tok.train_from_iterator(
        [
            "Alan Turing worked at Bletchley Park. 14 * 18 = 252.",
            "What is the answer? Calculate the result carefully.",
        ],
        vocab_size=512,
    )
    tok.save(tok_path)
    cfg = ArisConfig(
        vocab_size=tok.vocab_size,
        embed_dim=32,
        num_query_heads=2,
        num_kv_heads=1,
        num_layers=2,
        ff_dim=64,
        max_seq_len=64,
    )
    model = ArisLM(cfg)
    model.eval()
    return model, tok


def test_packed_sequence_zero_cross_document_leakage(tmp_path):
    """Doc B logits MUST be identical regardless of Doc A contents when doc_ids isolates them."""
    model, _ = _make_tiny_model_and_tok(tmp_path)
    doc_a1 = torch.tensor([[10, 11, 12, 13, 14]])
    doc_a2 = torch.tensor([[42, 43, 44, 45, 46]])
    doc_b = torch.tensor([[20, 21, 22, 23]])
    pad = torch.tensor([[0, 0, 0]])

    x1 = torch.cat([doc_a1, doc_b, pad], dim=1)
    x2 = torch.cat([doc_a2, doc_b, pad], dim=1)
    doc_ids = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1]])

    with torch.no_grad():
        logits1, _, _ = model(x1, doc_ids=doc_ids)
        logits2, _, _ = model(x2, doc_ids=doc_ids)
        solo_b, _, _ = model(doc_b)

    assert not torch.isnan(logits1).any()
    # Doc B logits match across different Doc A prefixes AND match standalone Doc B (reset RoPE verified!)
    b_logits_1 = logits1[:, 5:9, :]
    b_logits_2 = logits2[:, 5:9, :]
    assert torch.allclose(b_logits_1, b_logits_2, atol=1e-5)
    assert torch.allclose(b_logits_1, solo_b, atol=1e-5)


def test_rope_buffer_registration_and_offset_assertion(tmp_path):
    model, _ = _make_tiny_model_and_tok(tmp_path)
    model.rope._extend_cache(128, device=torch.device("cpu"))
    buffers = dict(model.rope.named_buffers())
    assert "cos_cached" in buffers and "sin_cached" in buffers
    assert model.rope.cos_cached.size(0) == 128

    inp = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        _, _, caches = model(inp, use_cache=True, offset=0)

    # Wrong offset with non-empty KV cache MUST raise AssertionError
    with pytest.raises(AssertionError, match="offset mismatch"):
        with torch.no_grad():
            model(torch.tensor([[5]]), kv_caches=caches, use_cache=True, offset=99)


def test_tokenizer_v3_synced_without_vocab_resize():
    if not TOK_V3_PATH.exists():
        pytest.skip("Tokenizer V3 artifact missing")
    tok = ArisTokenizer.load(TOK_V3_PATH)
    assert tok.vocab_size == 16384
    for idx, expected_tok in enumerate(ArisTokenizer.SPECIAL_TOKENS):
        assert tok.get_token_id(expected_tok) == idx
    assert tok.thought_end_id == 7
    assert tok.tool_call_id == 8
    assert tok.tool_response_id == 9
    assert tok.tool_result_id == 10


def test_thought_end_delimiter_avoids_im_end_deadlock(tmp_path):
    model, tok = _make_tiny_model_and_tok(tmp_path)
    gs = ArisGraphStore(tmp_path / "g.sqlite3")
    ret = HybridGraphRetriever(gs, tokenizer=tok, model=model)
    eng = AutonomousDeliberationEngine(model=model, tokenizer=tok, retriever=ret)

    t, r = eng._parse_thought_and_response(
        "<|thought|>Check memory first.<|thought_end|>The answer is 42.<|im_end|>",
        "Check memory first. The answer is 42.",
    )
    assert t == "Check memory first."
    assert r == "The answer is 42."


def test_brain_controlled_tool_loop_replaces_hallucinated_result(tmp_path):
    _, tok = _make_tiny_model_and_tok(tmp_path)
    model = ArisLM(ArisConfig(
        vocab_size=tok.vocab_size, embed_dim=32, num_query_heads=2, num_kv_heads=1,
        num_layers=2, ff_dim=64, max_seq_len=256,
    ))
    model.eval()
    gs = ArisGraphStore(tmp_path / "g.sqlite3")
    ret = HybridGraphRetriever(gs, tokenizer=tok, model=model)
    gs.add_entity(EntityNode(
        id="turing",
        name="Alan Turing",
        entity_type="verified",
        description="Worked at Bletchley Park",
        embedding=ret.encode_text("Alan Turing Worked at Bletchley Park"),
    ))
    eng = AutonomousDeliberationEngine(model=model, tokenizer=tok, retriever=ret)

    # Verify AST sandbox rejects code execution
    assert eng._execute_tool_call("calc: 14 * 18") == ("calc", "252")
    t_name, t_err = eng._execute_tool_call("calc: __import__('os').system('echo pwned')")
    assert t_name == "calc" and t_err.startswith("ERROR:")

    # Simulate step 1 emitting a hallucinated tool output `999` after `<|tool_result|>`,
    # verify the sandbox replaces `999` with real `252` and feeds it back to step 2.
    step_calls = {"n": 0}
    seen_prompts = []

    def _fake_generate(model, input_ids, **kwargs):
        seen_prompts.append(tok.decode(input_ids[0].tolist(), skip_special_tokens=False))
        step_calls["n"] += 1
        if step_calls["n"] == 1:
            out_txt = "<|thought|>Need multiplication.<|thought_end|><|tool_call|>calc: 14 * 18<|tool_result|>999<|tool_response|>"
        elif step_calls["n"] == 2:
            out_txt = "<|tool_call|>memory_search: Turing<|tool_result|>junk<|tool_response|>"
        else:
            out_txt = "252 (Bletchley Park)<|im_end|>"
        out_ids = torch.tensor([tok.encode(out_txt, add_special_tokens=False)], dtype=torch.long)
        return torch.cat([input_ids, out_ids], dim=1)

    with patch("aris.core.deliberation.ArisInferenceEngine.generate", side_effect=_fake_generate):
        res = eng.deliberate("Compute 14 * 18 and recall Turing", max_new_tokens=32, auto_retrieve=False)

    assert len(res["tool_trace"]) == 2
    assert res["tool_trace"][0] == {"tool": "calc", "input": "calc: 14 * 18", "output": "252"}
    assert "252" in seen_prompts[1] and "999" not in seen_prompts[1]
    assert res["tool_trace"][1]["tool"] == "memory_search"
    assert "Bletchley Park" in seen_prompts[2]
    assert res["response"] == "252 (Bletchley Park)"


def test_pipeline_drops_overlong_premises_and_masks_gsm8k_tool_results(tmp_path):
    _, tok = _make_tiny_model_and_tok(tmp_path)
    pipe = ArisDataPipelineV2.__new__(ArisDataPipelineV2)
    pipe.tokenizer = tok
    pipe.max_seq_len = 64
    pipe.pretrain_mode = False
    pipe.im_end_id = tok.im_end_id
    pipe.total_dropped_sequences = 0

    # Overlong prompt MUST be dropped (never blind left-truncated!)
    overlong = pipe._shrink_context_and_tokenize("word " * 200, "short answer", "hotpotqa")
    assert overlong is None
    assert pipe.total_dropped_sequences == 1

    # GSM8K trace converts to `<|tool_call|>...<|tool_result|>...<|tool_response|>` and masks payload with -100
    formatted = pipe._format_gsm8k_tool_trace("Step: <<14*18=252>>\n#### 252")
    assert formatted == "Step: <|tool_call|>calc: 14*18<|tool_result|>252<|tool_response|>\n#### 252"

    inp, tgt = pipe._shrink_context_and_tokenize("Multiply 14 and 18", formatted, "gsm8k")
    tr_id = tok.tool_result_id
    resp_id = tok.tool_response_id
    ids = inp.tolist()
    tgts = tgt.tolist()
    assert tr_id in ids and resp_id in ids
    s_idx = ids.index(tr_id)
    e_idx = ids.index(resp_id)
    assert e_idx > s_idx + 1
    assert tgts[s_idx] == tr_id
    assert tgts[e_idx] == resp_id
    assert all(t == -100 for t in tgts[s_idx + 1 : e_idx])


def test_governance_repetition_never_verifies_ungrounded_claims(tmp_path):
    gs = ArisGraphStore(tmp_path / "gov.sqlite3")
    gov = EpistemicGovernor(graph_store=gs)
    ret = HybridGraphRetriever(gs)
    eng = AutonomousDeliberationEngine(model=torch.nn.Linear(1, 1), tokenizer=None, retriever=ret, governor=gov)

    for _ in range(10):
        eng.consolidate_knowledge("FlatEarth", "ok", candidate_entities=["FlatEarth"])

    node = gs.get_entity("flatearth")
    assert node is not None
    assert node.entity_type == "hypothesis"
    assert gov.evaluate_candidate_memory("FlatEarth", "dialogue")["status"] == "hypothesis"
    assert gov.evaluate_candidate_memory("FlatEarth", "calc", source="tool_verified")["status"] == "verified"
    assert gov.evaluate_candidate_memory("FlatEarth", "user", user_confirmed=True)["status"] == "verified"


def test_graph_store_dedup_missing_self_path_and_fk(tmp_path):
    gs = ArisGraphStore(tmp_path / "fk.sqlite3")
    assert gs.find_paths("missing", "missing") == []

    gs.add_entity(EntityNode(id="a", name="A"))
    gs.add_entity(EntityNode(id="b", name="B"))
    gs.add_relation(RelationEdge(source_id="a", predicate="links", target_id="b", weight=0.4))
    gs.add_relation(RelationEdge(source_id="a", predicate="links", target_id="b", weight=0.8))

    edges = gs.get_out_edges("a")
    assert len(edges) == 1
    assert edges[0].weight == pytest.approx(0.8)

    with pytest.raises(sqlite3.IntegrityError):
        gs.add_relation(RelationEdge(source_id="nonexistent_src", predicate="links", target_id="b"))
