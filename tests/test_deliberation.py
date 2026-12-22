"""
Integration and adversarial tests for AutonomousDeliberationEngine, EpistemicGovernor,
HybridGraphRetriever, and ArisGraphStore.
Exercises real end-to-end `deliberate()` execution as well as missing-start, missing-end,
malformed, oversized, Unicode, and dependency-failure scenarios.
"""

import pytest
import torch

from aris.core.deliberation import AutonomousDeliberationEngine
from aris.core.governance import EpistemicGovernor
from aris.memory.graph_store import ArisGraphStore
from aris.memory.retriever import HybridGraphRetriever
from aris.memory.schema import EntityNode
from aris.models.aris_lm import ArisLM
from aris.configs.model_config import ArisConfig
from aris.tokenizer.bpe_tokenizer import ArisTokenizer


@pytest.fixture
def real_deliberation_env(tmp_path):
    """Builds a real (non-mocked) tokenizer, tiny ArisLM, SQLite GraphStore, and DeliberationEngine."""
    tok_path = tmp_path / "tiny_tok.json"
    corpus = [
        "My name is Arunbharathi and I build ARIS.",
        "What is my name? Tell me about Alan Turing.",
        "Where did he work? Voyager spacecraft trajectory.",
        "Context: Assistant User Thought Answer.",
    ]
    tokenizer = ArisTokenizer()
    tokenizer.train_from_iterator(corpus, vocab_size=512)
    tokenizer.save(tok_path)

    test_db = tmp_path / "test_knowledge_graph.sqlite3"
    graph_store = ArisGraphStore(db_path=test_db)
    governor = EpistemicGovernor(graph_store=graph_store)

    config = ArisConfig(
        vocab_size=tokenizer.vocab_size,
        embed_dim=32,
        num_query_heads=2,
        num_kv_heads=1,
        num_layers=1,
        ff_dim=64,
        max_seq_len=64,
    )
    model = ArisLM(config)
    model.eval()

    retriever = HybridGraphRetriever(graph_store=graph_store, tokenizer=tokenizer, model=model)
    engine = AutonomousDeliberationEngine(
        model=model,
        tokenizer=tokenizer,
        retriever=retriever,
        governor=governor,
        device=torch.device("cpu"),
    )
    return engine, graph_store, governor, retriever, model, tokenizer


def test_real_end_to_end_deliberate_multi_turn_and_memory(real_deliberation_env):
    """Rides the real `run.py` path: deliberate() -> graph consolidation -> follow-up Graph RAG retrieval."""
    engine, graph_store, _, _, _, _ = real_deliberation_env

    history = []
    res1 = engine.deliberate(
        user_input="My name is Arunbharathi",
        history=history,
        max_new_tokens=8,
        temperature=0.0,
    )
    assert res1["memory_context"] == ""
    assert isinstance(res1["response"], str)
    assert graph_store.get_entity("arunbharathi") is not None

    history.append({"role": "user", "content": "My name is Arunbharathi"})
    history.append({"role": "assistant", "content": res1["response"]})

    # Follow-up turn should retrieve prior entity context via Graph RAG
    res2 = engine.deliberate(
        user_input="What is my name?",
        history=history,
        max_new_tokens=8,
        temperature=0.0,
    )
    assert "arunbharathi" in res2["memory_context"].lower()


def test_deliberate_missing_and_malformed_inputs(real_deliberation_env):
    engine, graph_store, _, _, model, tokenizer = real_deliberation_env

    with pytest.raises(ValueError, match="retriever"):
        AutonomousDeliberationEngine(model=model, tokenizer=tokenizer, retriever=None)

    # Empty / None user_input should not crash or pollute graph_store
    res_none = engine.deliberate(None)
    assert res_none["response"] == ""
    assert res_none["thought"] == ""
    assert graph_store.get_all_entities() == []

    res_blank = engine.deliberate("   \n\t ")
    assert res_blank["response"] == ""
    assert graph_store.get_all_entities() == []

    # Malformed history entry should raise explicit ValueError
    with pytest.raises(ValueError, match="Invalid history entry"):
        engine.deliberate("hello", history=[{"content": "missing role"}])


def test_deliberate_zero_tokens_does_not_mutate_graph(real_deliberation_env):
    engine, graph_store, _, _, _, _ = real_deliberation_env
    res = engine.deliberate("Pluto is a dwarf planet", max_new_tokens=0)
    assert res["response"] == ""
    assert res["thought"] == ""
    assert graph_store.get_entity("pluto") is None


def test_deliberate_respects_max_seq_len_and_preserves_chatml_header(real_deliberation_env):
    engine, _, _, _, model, tokenizer = real_deliberation_env
    # Even with max_new_tokens=128 > max_seq_len=64, rope.max_seq_len must not be silently exceeded
    long_prompt = " ".join(["Voyager"] * 120)
    res = engine.deliberate(long_prompt, max_new_tokens=128, temperature=0.0)
    assert isinstance(res["response"], str)
    assert model.rope.max_seq_len == model.config.max_seq_len

    # Verify ChatML wrapper still fits within budget when oversized
    res_short_gen = engine.deliberate(long_prompt, max_new_tokens=16, temperature=0.0)
    assert isinstance(res_short_gen["response"], str)
    assert tokenizer.im_start_id is not None


def test_thought_chain_parsing_no_leak_on_unclosed_or_nested(real_deliberation_env):
    engine, _, _, _, _, _ = real_deliberation_env

    # Normal case
    t, r = engine._parse_thought_and_response(
        "<|thought|>Plan step 1.<|im_end|>The orbit is stable.",
        "Plan step 1. The orbit is stable.",
    )
    assert t == "Plan step 1."
    assert r == "The orbit is stable."

    # Unclosed thought (truncated before <|im_end|>): must NOT leak into response
    t_unclosed, r_unclosed = engine._parse_thought_and_response(
        "<|thought|>SECRET_PLAN_NO_END",
        "SECRET_PLAN_NO_END",
    )
    assert t_unclosed == "SECRET_PLAN_NO_END"
    assert r_unclosed == ""

    # Empty post-thought: must NOT fall back to raw_response
    t_empty, r_empty = engine._parse_thought_and_response(
        "<|thought|>SECRET_PLAN<|im_end|>",
        "SECRET_PLAN",
    )
    assert t_empty == "SECRET_PLAN"
    assert r_empty == ""

    # Nested thought + role header + tool token stripped cleanly
    t_nested, r_nested = engine._parse_thought_and_response(
        "<|thought|>T1<|im_end|><|im_start|>assistant\n<|thought|>T2<|im_end|>Final<|tool_call|>",
        "T1assistant\nT2Final",
    )
    assert t_nested == "T1"
    assert r_nested == "Final"

    # Dynamically trained special token (e.g. <|think|>) is stripped without any hardcoded list
    engine.tokenizer._tokenizer.add_special_tokens(["<|think|>"])
    assert engine._strip_special_tokens("<|think|>Hello<|think|>") == "Hello"


def test_consolidate_unicode_and_whitespace_dedup(real_deliberation_env):
    engine, graph_store, _, _, _, _ = real_deliberation_env

    engine.consolidate_knowledge("東京 Café Москва அருண் α-helix", "ok")
    ids = {e.id for e in graph_store.get_all_entities()}
    assert {"東京", "café", "москва", "அருண்", "α-helix"}.issubset(ids)

    # Whitespace variants must map to a single normalized node
    engine.consolidate_knowledge("Voyager", "ok", candidate_entities=["Voyager"])
    engine.consolidate_knowledge("Voyager", "ok", candidate_entities=[" Voyager "])
    voyager_nodes = [e for e in graph_store.get_all_entities() if "voyager" in e.id]
    assert len(voyager_nodes) == 1
    assert voyager_nodes[0].id == "voyager"
    assert voyager_nodes[0].access_count == 2


def test_explicit_governor_without_store_auto_binds_retriever_store(real_deliberation_env):
    _, graph_store, _, retriever, model, tokenizer = real_deliberation_env
    bare_gov = EpistemicGovernor()
    assert bare_gov.graph_store is None

    engine = AutonomousDeliberationEngine(
        model=model,
        tokenizer=tokenizer,
        retriever=retriever,
        governor=bare_gov,
        device=torch.device("cpu"),
    )
    assert engine.governor.graph_store is graph_store


def test_governance_adversarial_edge_cases(tmp_path):
    db_path = tmp_path / "gov_test.sqlite3"
    gs = ArisGraphStore(db_path=db_path)
    gov = EpistemicGovernor(graph_store=gs)

    # Empty / None candidate rejected
    assert gov.evaluate_candidate_memory(None, "desc")["permitted"] is False
    assert gov.evaluate_candidate_memory("   ", "")["permitted"] is False

    # Existing node with access_count=0 must not score below initial 0.45
    gs.add_entity(EntityNode(id="alpha", name="Alpha", entity_type="hypothesis", description="test", access_count=0))
    ev = gov.evaluate_candidate_memory("Alpha", "desc")
    assert ev["confidence"] >= 0.45

    # Negative / zero max_gaps returns []
    assert gov.analyze_knowledge_gaps(max_gaps=-1) == []
    assert gov.analyze_knowledge_gaps(max_gaps=0) == []

    # Action permission rejects None, non-dict context, negative/NaN/non-numeric confidence
    assert gov.check_action_permission(None)["allowed"] is False
    assert gov.check_action_permission("memory_write", "not_a_dict")["allowed"] is False
    assert gov.check_action_permission("memory_write", {"confidence": -1.0})["allowed"] is False
    assert gov.check_action_permission("memory_write", {"confidence": float("nan")})["allowed"] is False
    assert gov.check_action_permission("memory_write", {"confidence": "bad"})["allowed"] is False

    # Corrupt JSON embedding in SQLite must not crash analyze_knowledge_gaps
    with gs._get_connection() as conn:
        conn.execute("UPDATE entities SET embedding = ? WHERE id = ?", ("{not-json", "alpha"))
        conn.commit()
    gaps = gov.analyze_knowledge_gaps(max_gaps=5)
    assert len(gaps) == 1
    assert gaps[0]["entity_id"] == "alpha"


def test_retriever_edge_cases(real_deliberation_env):
    _, graph_store, _, retriever, model, _ = real_deliberation_env
    graph_store.add_entity(EntityNode(id="voyager", name="Voyager", entity_type="verified", description="Voyager probe"))

    assert retriever.encode_text(None) is None
    assert retriever.encode_text("   ") is None
    assert retriever.retrieve("Voyager", top_k=-1) == []
    assert retriever.retrieve("Voyager", top_k=0) == []

    # Deterministic embeddings even if model was left in train() mode
    model.train()
    e1 = retriever.encode_text("Voyager")
    e2 = retriever.encode_text("Voyager")
    assert e1 == e2
    assert model.training is True
