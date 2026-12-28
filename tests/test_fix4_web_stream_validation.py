"""
Non-mocked milestone tests for Fix #4:
  - WebTokenPipeline.__init__ rejects invalid max_seq_len, min_doc_chars, max_epochs (including bool)
  - WebTokenPipeline.set_state() rejects corrupted cursors, OOV/bool carry_tokens,
    vocab/shard/pipeline_type mismatches, and malformed corpus_* dicts atomically
    without mutating existing pipeline state.
"""

from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aris.config import MODELS_DIR
from aris.data.web_stream import WebTokenPipeline
from aris.tokenizer.bpe_tokenizer import ArisTokenizer


def _make_shard(tmp_path: Path) -> Path:
    web_dir = tmp_path / "web"
    web_dir.mkdir(parents=True, exist_ok=True)
    shard = web_dir / "shard_000.parquet"
    pq.write_table(
        pa.table(
            {
                "text": [
                    "First real web document for milestone validation of WebTokenPipeline state checks. " * 4,
                    "Second real web document for milestone validation of WebTokenPipeline state checks. " * 4,
                ]
            }
        ),
        shard,
    )
    return shard


def test_web_stream_init_rejects_invalid_bounds(tmp_path):
    tok = ArisTokenizer.load(MODELS_DIR / "aris_bpe_tokenizer_v3.json")
    shard = _make_shard(tmp_path)

    for bad_seq in (0, -8, True, False):
        with pytest.raises(ValueError, match="max_seq_len"):
            WebTokenPipeline(tokenizer=tok, max_seq_len=bad_seq, shard_paths=[shard], decontaminate_13gram=False)

    for bad_chars in (-1, True, False):
        with pytest.raises(ValueError, match="min_doc_chars"):
            WebTokenPipeline(
                tokenizer=tok, max_seq_len=32, min_doc_chars=bad_chars, shard_paths=[shard], decontaminate_13gram=False
            )

    for bad_epochs in (0, -2, True, False):
        with pytest.raises(ValueError, match="max_epochs"):
            WebTokenPipeline(
                tokenizer=tok, max_seq_len=32, max_epochs=bad_epochs, shard_paths=[shard], decontaminate_13gram=False
            )


def test_web_stream_set_state_fail_loud_and_atomic(tmp_path):
    tok = ArisTokenizer.load(MODELS_DIR / "aris_bpe_tokenizer_v3.json")
    shard = _make_shard(tmp_path)
    pipe = WebTokenPipeline(tokenizer=tok, max_seq_len=32, shard_paths=[shard], decontaminate_13gram=False)

    # Advance one packed chunk so state is non-trivial
    it = pipe.iter_packed_with_doc_ids()
    next(it)
    orig_state = pipe.get_state()

    bad_states = [
        "not_a_dict",
        {**orig_state, "pipeline_type": "sft_v2"},
        {**orig_state, "vocab_size": True},
        {**orig_state, "vocab_size": tok.vocab_size + 1},
        {**orig_state, "num_shards": True},
        {**orig_state, "num_shards": 2},
        {**orig_state, "cursor": {"epoch": 1, "file_idx": 0, "rg_idx": 0}},  # missing row_idx
        {**orig_state, "cursor": {"epoch": 0, "file_idx": 0, "rg_idx": 0, "row_idx": 0}},
        {**orig_state, "cursor": {"epoch": 1, "file_idx": 1, "rg_idx": 0, "row_idx": 0}},  # >= num_shards
        {**orig_state, "cursor": {"epoch": 1, "file_idx": 0, "rg_idx": True, "row_idx": 0}},
        {**orig_state, "carry_tokens": [tok.vocab_size]},  # OOV
        {**orig_state, "carry_tokens": [True]},  # bool
        {**orig_state, "carry_is_doc_start": 1},
        {**orig_state, "corpus_seq_counts": None},
        {**orig_state, "corpus_non_pad_tokens": {"web": -5}},
    ]

    for bad in bad_states:
        with pytest.raises(ValueError):
            pipe.set_state(bad)  # type: ignore[arg-type]
        # Verify atomic rollback: state is completely unchanged
        assert pipe.get_state() == orig_state
