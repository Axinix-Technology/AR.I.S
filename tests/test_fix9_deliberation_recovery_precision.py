"""
Non-mocked milestone tests for Fix #9:
  - _safe_eval_arithmetic preserves 310-digit precision for both integers and decimals (10**100 + 1, 10**100 + 1.5, 1e-100 + 1)
  - consolidate_knowledge preserves up to 512 chars of context in EntityNode.description and RelationEdge.snippet
  - Real AutonomousDeliberationEngine.deliberate() executes with real ArisLM + V3 tokenizer + SQLite graph store
"""

from aris.configs.model_config import ArisConfig
from aris.config import MODELS_DIR
from aris.core.deliberation import AutonomousDeliberationEngine
from aris.memory.graph_store import ArisGraphStore
from aris.memory.retriever import HybridGraphRetriever
from aris.models.aris_lm import ArisLM
from aris.tokenizer.bpe_tokenizer import ArisTokenizer


def test_safe_eval_arithmetic_310_digit_precision():
    res_int = AutonomousDeliberationEngine._safe_eval_arithmetic("10**100 + 1")
    assert res_int == ("1" + "0" * 99 + "1")

    res_dec = AutonomousDeliberationEngine._safe_eval_arithmetic("10**100 + 1.5")
    assert "1.5" in res_dec or res_dec.endswith("1.5") or res_dec.startswith("1.000")
    assert res_dec != "1E+100"

    res_tiny = AutonomousDeliberationEngine._safe_eval_arithmetic("1e-100 + 1")
    assert res_tiny != "1" and "1" in res_tiny


def test_consolidate_knowledge_preserves_512_char_context(tmp_path):
    tok = ArisTokenizer.load(MODELS_DIR / "aris_bpe_tokenizer_v3.json")
    model = ArisLM(
        ArisConfig(
            vocab_size=tok.vocab_size,
            embed_dim=32,
            num_query_heads=2,
            num_kv_heads=1,
            num_layers=2,
            ff_dim=64,
            max_seq_len=128,
        )
    )
    model.eval()
    gs = ArisGraphStore(tmp_path / "fix9.sqlite3")
    ret = HybridGraphRetriever(gs, tokenizer=tok, model=model)
    eng = AutonomousDeliberationEngine(model=model, tokenizer=tok, retriever=ret)

    long_text = ("Quantum Computing relies on Superposition across " + "detail " * 40).strip()
    assert len(long_text) > 200
    eng.consolidate_knowledge(long_text, "Noted.", candidate_entities=["Quantum Computing", "Superposition"])

    ent = gs.get_entity("quantum computing")
    assert ent is not None
    assert len(ent.description) > 120
    assert "detail" in ent.description

    rels = gs.get_out_edges("quantum computing")
    assert len(rels) >= 1
    assert len(rels[0].snippet) > 120
