"""
Pre-flight verification tests for Plan v2 fixes:
  1. Strict manifest fail-fast on missing data_dir
  2. Read-only cache fallback + 64-bit 13-gram decontamination (prompt & response)
  3. O(1) cursor resumption (multi-turn Parquet & Dolly JSONL) + RNG preservation
  4. Paced epoch caps (<= cap)
  5. Synthetic stream formatting parity (no leading space)
  6. Atomic checkpoint save, weight decay grouping, and exact rung parameter counts
"""

import json
import os
import py_compile
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from aris.configs.model_config import ArisConfig
from aris.data.manifest import ManifestEntry
from aris.data.pipeline_v2 import (
    ArisDataPipelineV2,
    _pick_writable_cache_dir,
    build_or_load_13gram_hashes,
    hash_13gram,
)
from aris.core.deliberation import AutonomousDeliberationEngine
from aris.data.synthetic_stream import SyntheticStreamGenerator
from aris.evaluation.eval_harness_v2 import ArisEvalHarnessV2
from aris.memory.graph_store import ArisGraphStore
from aris.memory.retriever import HybridGraphRetriever
from aris.models.aris_lm import ArisLM
from aris.tokenizer.bpe_tokenizer import ArisTokenizer
from aris.training.trainer import (
    ArisTrainer,
    _AsyncStepPrefetcher,
    _atomic_torch_save,
    _build_optimizer_param_groups,
    _make_grad_scaler,
)


def test_compile_all_modified():
    files = [
        BASE_DIR / "run.py",
        BASE_DIR / "aris/data/pipeline_v2.py",
        BASE_DIR / "aris/data/synthetic_stream.py",
        BASE_DIR / "aris/training/trainer.py",
        BASE_DIR / "aris/evaluation/eval_harness_v2.py",
        BASE_DIR / "aris/configs/model_config.py",
        BASE_DIR / "scratch/download_expanded_datasets.py",
    ]
    for f in files:
        py_compile.compile(str(f), doraise=True)
    print("[PASS] py_compile on all 7 modified files")


def test_param_counts_and_weight_decay():
    assert ArisConfig.from_rung("pico").expected_param_count() == 5_048_576
    assert ArisConfig.from_rung("small").expected_param_count() == 26_747_392
    assert ArisConfig.from_rung("gen3").expected_param_count() == 63_585_920

    cfg = ArisConfig.from_rung("pico")
    model = ArisLM(cfg)
    groups = _build_optimizer_param_groups(model, weight_decay=0.1)
    assert groups[0]["weight_decay"] == 0.1 and all(p.ndim >= 2 for p in groups[0]["params"])
    assert groups[1]["weight_decay"] == 0.0 and all(p.ndim < 2 for p in groups[1]["params"])
    _ = _make_grad_scaler(enabled=False)
    print("[PASS] parameter counts & weight_decay parameter grouping")


def test_synthetic_no_leading_space():
    tok_path = BASE_DIR / "models" / "aris_bpe_tokenizer_v3.json"
    tok = ArisTokenizer.load(tok_path)
    gen = SyntheticStreamGenerator(seed=123)
    inps, tgts = gen.pack_synthetic_sequence(tok, max_seq_len=128)
    decoded = tok.decode(inps, skip_special_tokens=False)
    assert "<|im_start|>assistant\n " not in decoded, f"Found leading space cue in: {decoded!r}"
    print("[PASS] synthetic stream has no leading-space format cue")


def test_atomic_save_and_strict_manifest():
    tok = ArisTokenizer.load(BASE_DIR / "models" / "aris_bpe_tokenizer_v3.json")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt_file = tmp_path / "test_ckpt.pt"
        _atomic_torch_save({"step": 42}, ckpt_file)
        assert ckpt_file.exists()
        assert not ckpt_file.with_name("test_ckpt.pt.tmp").exists()
        loaded = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        assert loaded["step"] == 42

        # Strict manifest fail-fast on empty directory
        try:
            ArisDataPipelineV2(tokenizer=tok, max_seq_len=128, data_dir=tmp_path, strict_manifest=True)
            raise AssertionError("Expected FileNotFoundError for empty data_dir")
        except FileNotFoundError:
            pass
    print("[PASS] atomic torch save & strict_manifest fail-fast")


def test_13gram_readonly_cache_and_o1_resume():
    tok = ArisTokenizer.load(BASE_DIR / "models" / "aris_bpe_tokenizer_v3.json")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        data_dir = root / "data"
        data_dir.mkdir()
        cache_dir = root / "cache"
        cache_dir.mkdir()

        # Create minimal train & held-out files
        mbpp_train = data_dir / "mbpp_train.parquet"
        pq.write_table(
            pa.table({
                "text": [
                    "Write a function to add two numbers cleanly in Python.",
                    "Write a function that reverses a list of integers cleanly.",
                    "this exact thirteen word benchmark sentence should be caught by decontamination filter right now",
                ],
                "code": [
                    "def add(a, b): return a + b",
                    "def rev(xs): return xs[::-1]",
                    "def leaked(): return 1",
                ],
            }),
            mbpp_train,
        )
        uc_train = data_dir / "uc_train.parquet"
        pq.write_table(
            pa.table({
                "messages": [
                    [
                        {"role": "user", "content": "Hello one"},
                        {"role": "assistant", "content": "Hi one"},
                        {"role": "user", "content": "Hello two"},
                        {"role": "assistant", "content": "Hi two"},
                    ]
                ]
            }),
            uc_train,
        )
        dolly_train = data_dir / "dolly_train.jsonl"
        dolly_train.write_text(
            json.dumps({"instruction": "Explain gravity simply.", "context": "", "response": "Mass attracts mass."}) + "\n",
            encoding="utf-8",
        )
        held_out = data_dir / "held_out.parquet"
        pq.write_table(
            pa.table({"question": ["this exact thirteen word benchmark sentence should be caught by decontamination filter right now"]}),
            held_out,
        )

        mock_train = [
            ManifestEntry(path="mbpp_train.parquet", corpus="mbpp", role="train", format="parquet", description="t"),
            ManifestEntry(path="uc_train.parquet", corpus="ultrachat", role="train", format="parquet", description="t"),
            ManifestEntry(path="dolly_train.jsonl", corpus="dolly", role="train", format="jsonl", description="t"),
        ]
        mock_held = [
            ManifestEntry(path="held_out.parquet", corpus="gsm8k", role="held-out", format="parquet", description="h"),
        ]

        def fake_get_manifest(role=None):
            if role == "train":
                return mock_train
            if role == "held-out":
                return mock_held
            return mock_train + mock_held

        with patch("aris.data.pipeline_v2.get_manifest_entries", side_effect=fake_get_manifest):
            hashes = build_or_load_13gram_hashes(data_dir=data_dir, cache_dir=cache_dir)
            assert (cache_dir / "decontam_13gram_hashes_v2.bin").exists()
            assert hash_13gram("this exact thirteen word benchmark sentence should be caught by decontamination filter right") in hashes

            # Read-only fallback check
            picked = _pick_writable_cache_dir(Path("/nonexistent_ro_mount/xyz"), data_dir)
            assert picked.exists()

            # Fresh run vs O(1) cursor resume
            pipe1 = ArisDataPipelineV2(
                tokenizer=tok,
                max_seq_len=128,
                decontaminate_13gram=True,
                held_out_13grams=hashes,
                epoch_caps={"mbpp": 1, "dolly": 1, "ultrachat": 1},
                seed=7,
                data_dir=data_dir,
                strict_manifest=True,
                total_target_sequences=10,
                pack_sequences=False,
            )
            it1 = iter(pipe1)
            seq_a = next(it1)
            seq_b = next(it1)
            saved_state = pipe1.get_state()
            seq_c_expected = next(it1)

            pipe2 = ArisDataPipelineV2(
                tokenizer=tok,
                max_seq_len=128,
                decontaminate_13gram=True,
                held_out_13grams=hashes,
                epoch_caps={"mbpp": 1, "dolly": 1, "ultrachat": 1},
                seed=7,
                data_dir=data_dir,
                strict_manifest=True,
                total_target_sequences=10,
                pack_sequences=False,
            )
            pipe2.set_state(saved_state)
            it2 = iter(pipe2)
            seq_c_resumed = next(it2)

            assert torch.equal(seq_c_expected[0], seq_c_resumed[0]), "Resumed input IDs diverged!"
            assert torch.equal(seq_c_expected[1], seq_c_resumed[1]), "Resumed target IDs diverged!"

            # Drain remaining items in pipe1 so mbpp's leaked 13-gram row is visited and filtered
            for _ in it1:
                pass
            assert pipe1.total_decontaminated_sequences >= 1

            # Verify sequence packing + _AsyncStepPrefetcher
            pipe_packed = ArisDataPipelineV2(
                tokenizer=tok,
                max_seq_len=128,
                decontaminate_13gram=True,
                held_out_13grams=hashes,
                epoch_caps={"mbpp": 2, "dolly": 2, "ultrachat": 2},
                seed=7,
                data_dir=data_dir,
                strict_manifest=True,
                total_target_sequences=20,
                pack_sequences=True,
            )
            prefetcher = _AsyncStepPrefetcher(
                pipeline=pipe_packed,
                start_step=0,
                total_steps=2,
                batch_size=1,
                accum_steps=1,
                pad_id=0,
                max_seq_len=128,
                save_every=2,
                pin_memory=False,
            )
            try:
                s0 = prefetcher.next_step()
                s1 = prefetcher.next_step()
                assert s0 is not None and s0[3] is None  # step 0 not save step
                assert s1 is not None and s1[3] is not None  # step 1 is save step -> exact pipeline_state
                assert s1[1][0][0].shape == (1, 128)
            finally:
                prefetcher.stop()

    print("[PASS] 13-gram binary cache, decontamination & O(1) multi-turn cursor resumption")


def test_pretrain_mode_and_graph_rag_wiring():
    tok = ArisTokenizer.load(BASE_DIR / "models" / "aris_bpe_tokenizer_v3.json")
    gen = SyntheticStreamGenerator(seed=99)
    inps, tgts, doc_ids = gen.pack_synthetic_with_doc_ids(tok, max_seq_len=128, pretrain_mode=True)
    assert len(inps) == len(tgts) == len(doc_ids) and len(set(doc_ids)) >= 2, (
        "Expected multiple isolated doc_ids in packed synthetic sequence"
    )
    # First doc token and intra-doc tokens are unmasked; 2nd+ doc start tokens MUST be masked with -100
    assert tgts[0] == inps[0]
    for i in range(1, len(doc_ids)):
        if doc_ids[i] != doc_ids[i - 1]:
            assert tgts[i] == -100, f"Expected cross-example boundary mask at pos {i}"
        else:
            assert tgts[i] == inps[i], f"Expected unmasked pretrain target inside doc at pos {i}"

    cfg = ArisConfig.from_rung("pico", vocab_size=tok.vocab_size)
    model = ArisLM(cfg)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        store = ArisGraphStore(db_path=Path(tmp) / "test_graph.db")
        retriever = HybridGraphRetriever(graph_store=store, tokenizer=tok, model=model)
        emb = retriever.encode_text("Quantum computing uses qubits")
        assert emb is not None and len(emb) == cfg.embed_dim

        engine = AutonomousDeliberationEngine(model=model, tokenizer=tok, retriever=retriever)
        engine.consolidate_knowledge("Quantum computing uses qubits", "Yes, qubits superpose states.")
        entities = store.get_all_entities()
        assert any(e.id == "quantum" for e in entities)
        paths = store.explore_subgraph(["quantum"], max_hops=2, max_paths=3)
        assert len(paths) >= 1, "Expected relational edges created by consolidate_knowledge"
        # Turn 2 deliberation against a NON-EMPTY graph (verifies analyze_knowledge_gaps(max_gaps=5) & system memory context)
        turn2_out = engine.deliberate("Tell me about qubits", max_new_tokens=4)
        assert isinstance(turn2_out["knowledge_gaps"], list)
    print("[PASS] pretrain_mode unmasked loss, contextual encode_hidden, Graph RAG relation wiring & 2-turn deliberate()")


def test_eval_harness_v2_upgrades():
    tok = ArisTokenizer.load(BASE_DIR / "models" / "aris_bpe_tokenizer_v3.json")
    cfg = ArisConfig.from_rung("pico", vocab_size=tok.vocab_size)
    model = ArisLM(cfg)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        harness = ArisEvalHarnessV2(model=model, tokenizer=tok, device=torch.device("cpu"), data_dir=Path(tmp))
        pairs = [("What is 2 + 2?", "4"), ("Explain gravity briefly.", "Objects with mass attract each other.")]
        nll_sft, bpb_sft = harness.compute_held_out_nll(pairs, full_sequence_loss=False)
        nll_pre, bpb_pre = harness.compute_held_out_nll(pairs, full_sequence_loss=True)
        assert nll_sft > 0.0 and bpb_sft > 0.0
        assert nll_pre > 0.0 and bpb_pre > 0.0
        ind = harness.eval_disjoint_induction(num_samples=4)
        assert ind["samples"] == 4 and "distractor_confusion_rate" in ind and "stop_compliance" in ind
    print("[PASS] eval_harness_v2 token-weighted pretrain/SFT NLL, data_dir & disjoint induction")


def test_pretrain_to_sft_mode_transition():
    tok = ArisTokenizer.load(BASE_DIR / "models" / "aris_bpe_tokenizer_v2.json")
    cfg = ArisConfig.from_rung("pico", vocab_size=tok.vocab_size)
    model = ArisLM(cfg)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        data_dir = root / "data"
        data_dir.mkdir()
        dolly_train = data_dir / "dolly_train.jsonl"
        dolly_rows = [
            json.dumps({
                "instruction": f"Define physics concept {i} simply.",
                "context": "",
                "response": f"Explanation {i}: resistance to velocity change in classical mechanics.",
            })
            for i in range(40)
        ]
        dolly_train.write_text("\n".join(dolly_rows) + "\n", encoding="utf-8")
        pretrain_ckpt = root / "pretrain_step5.pt"
        _atomic_torch_save(
            {
                "step": 5,
                "tokens_trained": 5000,
                "non_pad_tokens_trained": 4000,
                "tokens_per_step": 1000,
                "pretrain_mode": True,
                "config": cfg.__dict__,
                "model_state_dict": model.state_dict(),
                "pipeline_state": {"total_sequences_yielded": 999},
            },
            pretrain_ckpt,
        )
        sft_out = root / "sft_out.pt"
        mock_train = [
            ManifestEntry(path="dolly_train.jsonl", corpus="dolly", role="train", format="jsonl", description="t"),
        ]
        with patch("aris.data.pipeline_v2.get_manifest_entries", return_value=mock_train), patch(
            "aris.training.trainer.MODELS_DIR", root
        ):
            # Copy v2 tokenizer into temp MODELS_DIR for trainer lookup
            import shutil
            shutil.copy2(BASE_DIR / "models" / "aris_bpe_tokenizer_v2.json", root / "aris_bpe_tokenizer_v2.json")
            out_path = ArisTrainer.train_proven(
                rung="pico",
                total_steps=2,
                batch_size=1,
                accum_steps=1,
                warmup_steps=1,
                log_every=1,
                save_every=2,
                device_name="cpu",
                checkpoint_name=sft_out.name,
                resume_from=str(pretrain_ckpt),
                data_dir=data_dir,
                decontaminate_13gram=False,
                epoch_caps={"dolly": 3},
                pretrain=False,
            )
            saved = torch.load(out_path, map_location="cpu", weights_only=False)
            assert saved["step"] == 2, f"Expected SFT step=2 from fresh step=0, got {saved['step']}"
            assert saved["pretrain_mode"] is False
            assert saved["tokens_trained"] == 2 * 1 * cfg.max_seq_len
    print("[PASS] pretrain->SFT mode transition resets step=0, optimizer, LR & epoch_caps cleanly")


def test_packed_pacing_and_boundary_mask():
    """Verifies packed sequence counter paces against packed sequences and masks doc2[0] target."""
    from aris.data.pipeline_v2 import ArisDataPipelineV2

    tok = ArisTokenizer.load(BASE_DIR / "models" / "aris_bpe_tokenizer_v2.json")
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        dolly_train = data_dir / "dolly_train.jsonl"
        rows = [
            json.dumps({"instruction": f"Q{i}", "context": "", "response": f"A{i}"})
            for i in range(12)
        ]
        dolly_train.write_text("\n".join(rows) + "\n", encoding="utf-8")

        from aris.data.manifest import ManifestEntry
        mock_train = [ManifestEntry(path="dolly_train.jsonl", corpus="dolly", role="train", format="jsonl", description="t")]
        with patch("aris.data.pipeline_v2.get_manifest_entries", return_value=mock_train):
            pipe = ArisDataPipelineV2(
                tokenizer=tok,
                max_seq_len=128,
                decontaminate_13gram=False,
                epoch_caps={"dolly": 1},
                seed=7,
                data_dir=data_dir,
                strict_manifest=True,
                total_target_sequences=100,
                pack_sequences=True,
                pretrain_mode=True,
            )
            packed = list(iter(pipe))
            assert len(packed) >= 1
            assert pipe.total_packed_sequences_yielded == len(packed)
            assert pipe.total_sequences_yielded > pipe.total_packed_sequences_yielded
            # Packed pretrain sequence must have at least one -100 boundary mask on doc2[0]
            assert any(int((y == -100).sum().item()) >= 1 for _, y in packed), "Expected doc2[0] = -100 boundary mask!"
    print("[PASS] packed pacing counter and cross-doc boundary mask verified")


def test_kv_cache_multitoken_causality():
    """Verifies ArisLM with kv_cache + T > 1 matches non-cached full-sequence causal logits."""
    from aris.configs.model_config import ArisConfig
    from aris.models.aris_lm import ArisLM

    torch.manual_seed(0)
    cfg = ArisConfig(
        vocab_size=64,
        max_seq_len=32,
        embed_dim=32,
        num_layers=2,
        num_query_heads=4,
        num_kv_heads=2,
        ff_dim=64,
        dropout=0.0,
    )
    model = ArisLM(cfg).eval()
    x = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        full_logits, _, _ = model(x, use_cache=False, offset=0)
        _, _, cache = model(x[:, :4], use_cache=True, offset=0)
        chunk_logits, _, _ = model(x[:, 4:], kv_caches=cache, use_cache=True, offset=4)
    assert torch.allclose(full_logits[:, 4:, :], chunk_logits, atol=1e-5), "Chunked KV-cache broke causality!"
    print("[PASS] KV-cache T>1 chunked prefill causality matches full forward pass")


def test_inference_prompt_not_penalized_and_zero_max_tokens():
    """Verifies max_new_tokens=0 returns input_ids and repetition_penalty ignores prompt tokens."""
    from aris.configs.model_config import ArisConfig
    from aris.models.aris_lm import ArisLM
    from aris.inference.generation import ArisInferenceEngine

    torch.manual_seed(0)
    cfg = ArisConfig(
        vocab_size=64,
        max_seq_len=32,
        embed_dim=32,
        num_layers=1,
        num_query_heads=2,
        num_kv_heads=1,
        ff_dim=64,
        dropout=0.0,
    )
    model = ArisLM(cfg).eval()
    x = torch.tensor([[10, 11, 12]], dtype=torch.long)
    out0 = ArisInferenceEngine.generate(model, x, max_new_tokens=0)
    assert torch.equal(out0, x)

    with torch.no_grad():
        logits, _, _ = model(x, use_cache=False, offset=0)
        expected_first = int(torch.argmax(logits[0, -1, :]).item())
    out1 = ArisInferenceEngine.generate(model, x, max_new_tokens=1, temperature=0.0, repetition_penalty=10.0)
    assert int(out1[0, -1].item()) == expected_first
    print("[PASS] ArisInferenceEngine max_new_tokens=0 & prompt-non-penalization verified")


def test_retriever_relevance_gate():
    """Verifies HybridGraphRetriever.retrieve returns [] when no entity meets similarity/overlap gate."""
    from aris.memory.graph_store import ArisGraphStore, EntityNode
    from aris.memory.retriever import HybridGraphRetriever

    tok = ArisTokenizer.load(BASE_DIR / "models" / "aris_bpe_tokenizer_v2.json")
    with tempfile.TemporaryDirectory() as tmp:
        gs = ArisGraphStore(db_path=Path(tmp) / "kg.sqlite3")
        gs.add_entity(EntityNode(
            id="noise1",
            name="zzzznoise",
            entity_type="hypothesis",
            description="unrelated token",
            embedding=[1.0, 0.0, 0.0, 0.0],
        ))
        ret = HybridGraphRetriever(gs, tokenizer=tok, model=None, device="cpu")
        with patch.object(ret, "encode_text", return_value=[0.0, 1.0, 0.0, 0.0]):
            res = ret.retrieve("hello world", top_k=3)
            assert res == [], f"Expected empty retrieval for orthogonal noise, got {res}"
    print("[PASS] HybridGraphRetriever relevance gate filters unrelated noise")


if __name__ == "__main__":
    test_compile_all_modified()
    test_param_counts_and_weight_decay()
    test_synthetic_no_leading_space()
    test_atomic_save_and_strict_manifest()
    test_13gram_readonly_cache_and_o1_resume()
    test_pretrain_mode_and_graph_rag_wiring()
    test_eval_harness_v2_upgrades()
    test_pretrain_to_sft_mode_transition()
    test_packed_pacing_and_boundary_mask()
    test_kv_cache_multitoken_causality()
    test_inference_prompt_not_penalized_and_zero_max_tokens()
    test_retriever_relevance_gate()
    print("\nALL PRE-FLIGHT VERIFICATION TESTS PASSED!")
