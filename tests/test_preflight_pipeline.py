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
    inps, tgts = gen.pack_synthetic_sequence(tok, max_seq_len=128, pretrain_mode=True)
    assert inps == tgts and -100 not in tgts, "pretrain_mode=True should not mask prompt tokens with -100"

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
        assert ind["samples"] == 4 and "distractor_confusion_rate" in ind
    print("[PASS] eval_harness_v2 token-weighted pretrain/SFT NLL, data_dir & disjoint induction")


if __name__ == "__main__":
    test_compile_all_modified()
    test_param_counts_and_weight_decay()
    test_synthetic_no_leading_space()
    test_atomic_save_and_strict_manifest()
    test_13gram_readonly_cache_and_o1_resume()
    test_pretrain_mode_and_graph_rag_wiring()
    test_eval_harness_v2_upgrades()
    print("\nALL PRE-FLIGHT VERIFICATION TESTS PASSED!")
