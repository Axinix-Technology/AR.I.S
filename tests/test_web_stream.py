"""
Automated Test Suite for Direct Web Token Pretraining Pipeline (`WebTokenPipeline`)
Verifies:
1. Raw document tokenization packs tightly to exact `max_seq_len` with ZERO ChatML `<|im_start|>` wrappers.
2. Each packed document receives a unique monotonic `doc_id` starting at 0 per chunk.
3. Full causal next-token supervision is active, with `-100` ONLY on the first token of each subsequent packed document.
4. 13-gram held-out decontamination drops overlapping web documents while preserving clean documents.
5. O(1) cursor save/restore (`get_state` / `set_state`) yields bit-identical `(inp, tgt, doc)` chunks.
6. HotpotQA `_iter_hotpotqa` defines `ctx_str` before `check_13gram_contamination` (no UnboundLocalError).
"""

import ast
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from aris.tokenizer.bpe_tokenizer import ArisTokenizer
from aris.data.pipeline_v2 import hash_13gram
from aris.data.web_stream import WebTokenPipeline, resolve_web_shards

TOKENIZER_PATH = BASE_DIR / "models/aris_bpe_tokenizer_v2.json"
if not TOKENIZER_PATH.exists():
    TOKENIZER_PATH = BASE_DIR / "models/aris_bpe_tokenizer.json"
tok = ArisTokenizer.load(TOKENIZER_PATH)


def _write_web_shard(path: Path, texts: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({"text": texts})
    pq.write_table(table, path, row_group_size=2)
    return path


def test_raw_web_packing_and_doc_isolation(tmp_path: Path):
    web_dir = tmp_path / "web"
    docs = [
        "The solar system consists of the Sun and the objects bound to it by gravity. " * 3,
        "Quantum mechanics describes physical phenomena at nanoscopic and atomic scales. " * 3,
        "Photosynthesis converts light energy into chemical energy inside plant chloroplasts. " * 3,
        "Compiler optimization transforms intermediate representations to run faster and leaner. " * 3,
        "Ocean currents redistribute thermal energy around the globe and regulate climate. " * 3,
    ]
    _write_web_shard(web_dir / "shard_000.parquet", docs)

    shards = resolve_web_shards(tmp_path)
    assert len(shards) == 1

    pipe = WebTokenPipeline(
        tokenizer=tok,
        max_seq_len=64,
        data_dir=tmp_path,
        decontaminate_13gram=False,
        seed=7,
        min_doc_chars=20,
        max_epochs=1,
    )

    im_start_id = tok.get_optional_token_id("<|im_start|>") if hasattr(tok, "get_optional_token_id") else None
    batches = list(pipe.iter_packed_with_doc_ids())
    assert len(batches) >= 2

    saw_multi_doc = False
    for inp, tgt, doc_ids in batches:
        assert inp.shape == (64,)
        assert tgt.shape == (64,)
        assert doc_ids.shape == (64,)
        assert doc_ids[0].item() == 0
        # doc_ids must be monotonically non-decreasing within every chunk
        assert (doc_ids[1:] >= doc_ids[:-1]).all()
        if im_start_id is not None:
            assert (inp != im_start_id).all(), "Raw web stream must NOT contain ChatML <|im_start|> tokens!"
        # Any position where doc_id increments must have target masked to -100
        boundaries = (doc_ids[1:] > doc_ids[:-1]).nonzero(as_tuple=True)[0] + 1
        if len(boundaries) > 0:
            saw_multi_doc = True
            for b in boundaries.tolist():
                assert tgt[b].item() == -100
        # All non-boundary tokens must match input_ids (full causal LM supervision)
        non_boundary_mask = tgt != -100
        assert (tgt[non_boundary_mask] == inp[non_boundary_mask]).all()

    assert saw_multi_doc or (pipe.eos_id in torch.cat([b[0] for b in batches]).tolist())


def test_web_13gram_decontamination(tmp_path: Path):
    contaminated_phrase = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu"
    )
    clean_doc = (
        "Astronomy examines celestial objects, galaxies, nebulae, and cosmic radiation across vast distances. " * 2
    )
    dirty_doc = (
        f"Here is an introductory note containing {contaminated_phrase} inside a longer paragraph of text."
    )
    _write_web_shard(tmp_path / "web" / "shard_000.parquet", [dirty_doc, clean_doc, clean_doc])

    held_out = {hash_13gram(contaminated_phrase)}
    pipe = WebTokenPipeline(
        tokenizer=tok,
        max_seq_len=32,
        data_dir=tmp_path,
        decontaminate_13gram=True,
        held_out_13grams=held_out,
        seed=42,
        min_doc_chars=20,
        max_epochs=1,
    )
    batches = list(pipe.iter_packed_with_doc_ids())
    assert len(batches) >= 1
    assert pipe.total_decontaminated_sequences == 1
    assert pipe.total_docs_yielded == 2


def test_web_stream_bit_identical_resumption(tmp_path: Path):
    docs = [
        f"Document number {i} explores mathematics, biology, physics, and engineering in rich detail. " * 4
        for i in range(12)
    ]
    _write_web_shard(tmp_path / "web" / "shard_000.parquet", docs)

    pipe_full = WebTokenPipeline(
        tokenizer=tok,
        max_seq_len=48,
        data_dir=tmp_path,
        decontaminate_13gram=False,
        seed=123,
        min_doc_chars=20,
        max_epochs=1,
    )
    full_chunks = list(pipe_full.iter_packed_with_doc_ids())
    assert len(full_chunks) >= 6

    pipe_part1 = WebTokenPipeline(
        tokenizer=tok,
        max_seq_len=48,
        data_dir=tmp_path,
        decontaminate_13gram=False,
        seed=123,
        min_doc_chars=20,
        max_epochs=1,
    )
    it1 = pipe_part1.iter_packed_with_doc_ids()
    first_half = [next(it1) for _ in range(3)]
    saved_state = pipe_part1.get_state()

    pipe_part2 = WebTokenPipeline(
        tokenizer=tok,
        max_seq_len=48,
        data_dir=tmp_path,
        decontaminate_13gram=False,
        seed=123,
        min_doc_chars=20,
        max_epochs=1,
    )
    pipe_part2.set_state(saved_state)
    second_half = list(pipe_part2.iter_packed_with_doc_ids())

    reconstructed = first_half + second_half
    assert len(reconstructed) == len(full_chunks)
    for (i1, t1, d1), (i2, t2, d2) in zip(full_chunks, reconstructed):
        assert torch.equal(i1, i2)
        assert torch.equal(t1, t2)
        assert torch.equal(d1, d2)


def test_hotpotqa_ctx_str_defined_before_decontam():
    """Guard against UnboundLocalError regression in ArisDataPipelineV2._iter_hotpotqa."""
    src = (BASE_DIR / "aris" / "data" / "pipeline_v2.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    func = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_iter_hotpotqa"
    )
    assign_line = None
    decontam_line = None
    for node in ast.walk(func):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "ctx_str":
                    assign_line = node.lineno
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "check_13gram_contamination":
            decontam_line = node.lineno
    assert assign_line is not None and decontam_line is not None
    assert assign_line < decontam_line, f"ctx_str assigned at line {assign_line} must precede decontam check at line {decontam_line}"


def test_native_bf16_guard_rejects_t4_sm75(monkeypatch):
    """Ensure Tesla T4 (SM75) selects native FP16 instead of software-emulated BF16."""
    from aris.training import trainer as trainer_mod

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kwargs: True)
    assert trainer_mod._cuda_supports_native_bf16() is False

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: (8, 0))
    assert trainer_mod._cuda_supports_native_bf16() is True

