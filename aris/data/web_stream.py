"""
AR.I.S Direct Web Token Pretraining Pipeline (Standard LLM Causal Pretraining)
Streams raw web/encyclopedic text from Parquet shards containing a `"text"` column
(e.g., HuggingFaceFW/fineweb-edu sample-10BT, C4, Cosmopedia, SlimPajama) directly
into fixed-length packed token windows without ChatML wrappers:
  1. Direct Raw Tokenization: encodes document text straight into token IDs + EOS separator.
  2. Zero-Padding Packing: fills every `max_seq_len` window to 100% token efficiency.
  3. Block-Diagonal Doc Isolation: assigns unique integer `doc_ids` per document inside each
     packed chunk so ArisLM resets RoPE positions and masks cross-document attention.
  4. Boundary-Safe Targets: supervises every token within each document (full causal LM),
     masking only the very first token of each subsequent packed document with -100.
  5. 13-Gram Decontamination: drops any web document overlapping held-out benchmarks.
  6. O(1) Cursor Resumption: exact `(file_idx, rg_idx, row_idx, token_carry, doc_carry)` state.
"""

from __future__ import annotations
import os
import random
import zlib
from pathlib import Path
from typing import Iterator, Tuple, List, Dict, Optional, Set, Any, Union

import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset

from .pipeline_v2 import _normalize_13gram_words, _hash_13gram_ints
from ..tokenizer.bpe_tokenizer import ArisTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent.parent


def resolve_web_shards(data_dir: Path, web_dir: Optional[Path] = None) -> List[Path]:
    """
    Locates Parquet shards containing raw web documents under:
      1. explicit `web_dir` (if provided)
      2. `<data_dir>/web/*.parquet`
      3. `<data_dir>/data/web/*.parquet`
    Returns deterministically sorted paths.
    """
    candidates: List[Path] = []
    if web_dir is not None:
        candidates.append(Path(web_dir))
    else:
        candidates.append(Path(data_dir) / "web")
        candidates.append(Path(data_dir) / "data" / "web")

    for d in candidates:
        if d.exists() and d.is_dir():
            shards = sorted(p for p in d.glob("*.parquet") if p.is_file() and p.stat().st_size > 0)
            if shards:
                return shards
    return []


class WebTokenPipeline(IterableDataset):
    """
    Standard LLM raw web token streamer with document-isolated packing,
    13-gram held-out decontamination, and exact O(1) checkpoint resumption.
    Plug-compatible with `_AsyncStepPrefetcher` in `aris/training/trainer.py`.
    """

    def __init__(
        self,
        tokenizer: ArisTokenizer,
        max_seq_len: int = 1024,
        data_dir: Optional[Path] = None,
        web_dir: Optional[Path] = None,
        shard_paths: Optional[List[Path]] = None,
        text_column: str = "text",
        decontaminate_13gram: bool = True,
        held_out_13grams: Optional[Set[Union[int, str]]] = None,
        seed: int = 42,
        min_doc_chars: int = 64,
        max_epochs: Optional[int] = None,
    ):
        super().__init__()
        if not isinstance(max_seq_len, int) or isinstance(max_seq_len, bool) or max_seq_len < 1:
            raise ValueError(f"max_seq_len must be a positive integer >= 1, got {max_seq_len!r}")
        if not isinstance(min_doc_chars, int) or isinstance(min_doc_chars, bool) or min_doc_chars < 0:
            raise ValueError(f"min_doc_chars must be a non-negative integer, got {min_doc_chars!r}")
        if max_epochs is not None and (
            not isinstance(max_epochs, int) or isinstance(max_epochs, bool) or max_epochs < 1
        ):
            raise ValueError(f"max_epochs must be None or a positive integer >= 1, got {max_epochs!r}")
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.data_dir = Path(data_dir) if data_dir is not None else Path(os.environ.get("ARIS_DATA_DIR", BASE_DIR))
        self.web_dir = Path(web_dir) if web_dir is not None else None
        self.text_column = text_column
        self.decontaminate_13gram = decontaminate_13gram
        self.held_out_13grams = held_out_13grams if held_out_13grams is not None else set()
        self.seed = seed
        self.min_doc_chars = min_doc_chars
        self.max_epochs = max_epochs

        if shard_paths is not None:
            self.shard_paths = sorted(Path(p) for p in shard_paths)
        else:
            self.shard_paths = resolve_web_shards(self.data_dir, self.web_dir)

        if not self.shard_paths:
            checked = str(self.web_dir) if self.web_dir is not None else f"{self.data_dir}/web or {self.data_dir}/data/web"
            raise FileNotFoundError(
                f"No raw web Parquet shards found under {checked}. "
                "Download FineWeb-Edu shards first (e.g. `python scratch/download_expanded_datasets.py --web-shards 1`)."
            )

        # Resolve document-separator EOS token (prefer <|endoftext|>, fall back to <|im_end|>)
        self.eos_id = self._resolve_eos_id()

        # Exact O(1) resumption cursor state
        self.cursor: Dict[str, int] = {
            "epoch": 1,
            "file_idx": 0,
            "rg_idx": 0,
            "row_idx": 0,
        }
        self._carry_tokens: List[int] = []
        self._carry_is_doc_start: bool = True

        # Telemetry
        self.total_docs_yielded: int = 0
        self.total_tokens_yielded: int = 0
        self.total_packed_sequences_yielded: int = 0
        self.total_decontaminated_sequences: int = 0
        self.total_dropped_sequences: int = 0
        self.corpus_seq_counts: Dict[str, int] = {"web": 0}
        self.corpus_non_pad_tokens: Dict[str, int] = {"web": 0}
        self.corpus_sup_tokens: Dict[str, int] = {"web": 0}

    def _resolve_eos_id(self) -> int:
        vocab_size = getattr(self.tokenizer, "vocab_size", None)
        if not (isinstance(vocab_size, int) and not isinstance(vocab_size, bool) and vocab_size > 0):
            vocab_size = None
        pad_id = None
        try:
            cand_pad = getattr(self.tokenizer, "pad_id", None)
            if isinstance(cand_pad, int) and not isinstance(cand_pad, bool) and cand_pad >= 0:
                pad_id = cand_pad
        except KeyError:
            pad_id = None

        def _is_valid_eos(tid: Any) -> bool:
            if not isinstance(tid, int) or isinstance(tid, bool) or tid < 0:
                return False
            if pad_id is not None and tid == pad_id:
                return False
            if vocab_size is not None and tid >= vocab_size:
                return False
            return True

        if hasattr(self.tokenizer, "get_optional_token_id"):
            for name in ("<|endoftext|>", "<|eos|>", "<|im_end|>"):
                tid = self.tokenizer.get_optional_token_id(name)
                if _is_valid_eos(tid):
                    return tid
        for attr in ("eos_token_id", "eos_id", "im_end_id"):
            try:
                tid = getattr(self.tokenizer, attr, None)
            except KeyError:
                continue
            if _is_valid_eos(tid):
                return tid
        raise KeyError(
            "Could not resolve a valid document-separator EOS token ID from tokenizer "
            "(checked '<|endoftext|>', '<|eos|>', '<|im_end|>', and attributes eos_token_id/eos_id/im_end_id)."
        )

    def _seeded_perm(self, n: int, *salt: Any) -> List[int]:
        idx = list(range(n))
        rng = random.Random(f"{self.seed}:web:{':'.join(map(str, salt))}")
        rng.shuffle(idx)
        return idx

    def check_13gram_contamination(self, text: str) -> bool:
        """Returns True if any 13-word window in `text` overlaps with held-out benchmark sets."""
        if not self.decontaminate_13gram or not self.held_out_13grams or not text:
            return False
        words = _normalize_13gram_words(text)
        if len(words) < 13:
            return False
        wh = [zlib.crc32(w.encode("utf-8")) for w in words]
        for i in range(len(wh) - 12):
            if _hash_13gram_ints(wh, i) in self.held_out_13grams:
                return True
        return False

    def _iter_raw_documents(self) -> Iterator[List[int]]:
        """
        Streams Parquet files row-group-by-row-group with deterministic seeded shuffling
        and yields tokenized raw documents ending with `self.eos_id`.
        """
        files = self.shard_paths
        while self.max_epochs is None or self.cursor["epoch"] <= self.max_epochs:
            epoch_start_docs = self.total_docs_yielded
            started_at_zero = (
                self.cursor["file_idx"] == 0
                and self.cursor["rg_idx"] == 0
                and self.cursor["row_idx"] == 0
            )
            file_order = self._seeded_perm(len(files), self.cursor["epoch"], "files")

            while self.cursor["file_idx"] < len(file_order):
                f = files[file_order[self.cursor["file_idx"]]]
                pf = pq.ParquetFile(f)
                schema_names = set(pf.schema_arrow.names)
                if self.text_column not in schema_names:
                    raise KeyError(
                        f"Web shard '{f}' does not contain required text column '{self.text_column}' "
                        f"(found columns: {sorted(schema_names)})"
                    )
                num_rgs = pf.num_row_groups
                rg_order = self._seeded_perm(num_rgs, self.cursor["epoch"], self.cursor["file_idx"], "rgs")

                while self.cursor["rg_idx"] < len(rg_order):
                    tbl = pf.read_row_group(rg_order[self.cursor["rg_idx"]], columns=[self.text_column])
                    texts = tbl[self.text_column].to_pylist()
                    row_order = self._seeded_perm(
                        len(texts),
                        self.cursor["epoch"],
                        self.cursor["file_idx"],
                        self.cursor["rg_idx"],
                        "rows",
                    )

                    while self.cursor["row_idx"] < len(row_order):
                        raw = texts[row_order[self.cursor["row_idx"]]]
                        # Advance cursor BEFORE yielding so a snapshot taken right after yield
                        # resumes cleanly on the NEXT document without double-training.
                        self.cursor["row_idx"] += 1

                        if not isinstance(raw, str):
                            self.total_dropped_sequences += 1
                            continue
                        text = raw.strip()
                        if len(text) < self.min_doc_chars:
                            self.total_dropped_sequences += 1
                            continue
                        if self.check_13gram_contamination(text):
                            self.total_decontaminated_sequences += 1
                            continue

                        toks = self.tokenizer.encode(text, add_special_tokens=False)
                        if not toks:
                            self.total_dropped_sequences += 1
                            continue
                        toks.append(self.eos_id)
                        self.total_docs_yielded += 1
                        yield toks

                    self.cursor["row_idx"] = 0
                    self.cursor["rg_idx"] += 1

                self.cursor["rg_idx"] = 0
                self.cursor["file_idx"] += 1

            self.cursor["file_idx"] = 0
            self.cursor["epoch"] += 1
            if started_at_zero and self.total_docs_yielded == epoch_start_docs:
                # Full epoch produced zero valid documents; stop instead of spinning forever.
                break

    def iter_packed_with_doc_ids(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Yields `(input_ids, target_ids, doc_ids)` packed tightly to exact `max_seq_len`.
        - Every token is supervised for next-token causal LM prediction, EXCEPT the first
          token of each subsequent document inside the same packed chunk (masked to -100
          so the model is never penalized for predicting a random new document's opening).
        - Each document segment gets a strictly unique integer `doc_id` starting at 0 per chunk.
        """
        buf_inps: List[int] = []
        buf_tgts: List[int] = []
        buf_docs: List[int] = []
        cur_doc_id = 0

        def _push_chunk(tokens: List[int], is_doc_start: bool) -> Tuple[List[int], bool]:
            nonlocal cur_doc_id
            space = self.max_seq_len - len(buf_inps)
            if space <= 0:
                return tokens, is_doc_start
            take = tokens[:space]
            rem = tokens[space:]

            if len(buf_inps) > 0 and is_doc_start:
                cur_doc_id += 1

            seg_tgts = list(take)
            if len(buf_inps) > 0 and is_doc_start and seg_tgts:
                seg_tgts[0] = -100

            buf_inps.extend(take)
            buf_tgts.extend(seg_tgts)
            buf_docs.extend([cur_doc_id] * len(take))
            return rem, False

        # Flush any carried-over document tail saved in checkpoint state first
        if self._carry_tokens:
            rem, is_start = _push_chunk(self._carry_tokens, self._carry_is_doc_start)
            self._carry_tokens = rem
            self._carry_is_doc_start = is_start
            while len(buf_inps) >= self.max_seq_len:
                inp_t = torch.tensor(buf_inps, dtype=torch.long)
                tgt_t = torch.tensor(buf_tgts, dtype=torch.long)
                doc_t = torch.tensor(buf_docs, dtype=torch.long)
                self._record_packed(inp_t, tgt_t)
                yield inp_t, tgt_t, doc_t
                buf_inps, buf_tgts, buf_docs = [], [], []
                cur_doc_id = 0
                if self._carry_tokens:
                    rem, is_start = _push_chunk(self._carry_tokens, self._carry_is_doc_start)
                    self._carry_tokens = rem
                    self._carry_is_doc_start = is_start

        for doc_tokens in self._iter_raw_documents():
            rem = doc_tokens
            is_start = True
            while rem:
                rem, is_start = _push_chunk(rem, is_start)
                if len(buf_inps) >= self.max_seq_len:
                    # Save remainder into carry state BEFORE yielding so get_state() captures it exactly.
                    self._carry_tokens = rem
                    self._carry_is_doc_start = is_start
                    inp_t = torch.tensor(buf_inps, dtype=torch.long)
                    tgt_t = torch.tensor(buf_tgts, dtype=torch.long)
                    doc_t = torch.tensor(buf_docs, dtype=torch.long)
                    self._record_packed(inp_t, tgt_t)
                    yield inp_t, tgt_t, doc_t
                    buf_inps, buf_tgts, buf_docs = [], [], []
                    cur_doc_id = 0
                    rem = self._carry_tokens
                    is_start = self._carry_is_doc_start
                    self._carry_tokens = []
                    self._carry_is_doc_start = True

    def _record_packed(self, inp_t: torch.Tensor, tgt_t: torch.Tensor) -> None:
        n_tok = int(inp_t.numel())
        n_sup = int((tgt_t != -100).sum().item())
        self.total_tokens_yielded += n_tok
        self.total_packed_sequences_yielded += 1
        self.corpus_seq_counts["web"] = self.corpus_seq_counts.get("web", 0) + 1
        self.corpus_non_pad_tokens["web"] = self.corpus_non_pad_tokens.get("web", 0) + n_tok
        self.corpus_sup_tokens["web"] = self.corpus_sup_tokens.get("web", 0) + n_sup

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        for inp_t, tgt_t, doc_t in self.iter_packed_with_doc_ids():
            self.last_doc_ids = doc_t
            yield inp_t, tgt_t

    def get_state(self) -> Dict[str, Any]:
        """Serializes exact cursor and carry state for bit-identical O(1) resumption."""
        return {
            "pipeline_type": "web_tokens",
            "vocab_size": getattr(self.tokenizer, "vocab_size", None),
            "num_shards": len(self.shard_paths),
            "cursor": dict(self.cursor),
            "carry_tokens": list(self._carry_tokens),
            "carry_is_doc_start": bool(self._carry_is_doc_start),
            "total_docs_yielded": self.total_docs_yielded,
            "total_tokens_yielded": self.total_tokens_yielded,
            "total_packed_sequences_yielded": self.total_packed_sequences_yielded,
            "total_decontaminated_sequences": self.total_decontaminated_sequences,
            "total_dropped_sequences": self.total_dropped_sequences,
            "corpus_seq_counts": dict(self.corpus_seq_counts),
            "corpus_non_pad_tokens": dict(self.corpus_non_pad_tokens),
            "corpus_sup_tokens": dict(self.corpus_sup_tokens),
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        """Restores exact cursor and carry state with strict fail-loud validation."""
        if not isinstance(state, dict):
            raise ValueError(f"state must be a dict, got {type(state).__name__}")
        p_type = state.get("pipeline_type")
        if p_type is not None and p_type != "web_tokens":
            raise ValueError(f"Incompatible pipeline_type in state: expected 'web_tokens', got {p_type!r}")

        cur_vocab = getattr(self.tokenizer, "vocab_size", None)
        state_vocab = state.get("vocab_size")
        if state_vocab is not None:
            if not isinstance(state_vocab, int) or isinstance(state_vocab, bool):
                raise ValueError(f"state['vocab_size'] must be an int, got {state_vocab!r}")
            if cur_vocab is not None and state_vocab != cur_vocab:
                raise ValueError(
                    f"Tokenizer vocab_size mismatch in state: state={state_vocab}, current={cur_vocab}"
                )
        state_shards = state.get("num_shards")
        if state_shards is not None:
            if not isinstance(state_shards, int) or isinstance(state_shards, bool):
                raise ValueError(f"state['num_shards'] must be an int, got {state_shards!r}")
            if state_shards != len(self.shard_paths):
                raise ValueError(
                    f"Shard count mismatch in state: state={state_shards}, current={len(self.shard_paths)}"
                )

        raw_cursor = state.get("cursor")
        if not isinstance(raw_cursor, dict):
            raise ValueError("state['cursor'] must be a dict")
        required_keys = ("epoch", "file_idx", "rg_idx", "row_idx")
        missing = [k for k in required_keys if k not in raw_cursor]
        if missing:
            raise ValueError(f"state['cursor'] missing required keys: {missing}")

        def _req_int(val: Any, name: str, min_val: int) -> int:
            if not isinstance(val, int) or isinstance(val, bool) or val < min_val:
                raise ValueError(f"{name} must be an int >= {min_val}, got {val!r}")
            return val

        new_cursor = {
            "epoch": _req_int(raw_cursor["epoch"], "cursor['epoch']", 1),
            "file_idx": _req_int(raw_cursor["file_idx"], "cursor['file_idx']", 0),
            "rg_idx": _req_int(raw_cursor["rg_idx"], "cursor['rg_idx']", 0),
            "row_idx": _req_int(raw_cursor["row_idx"], "cursor['row_idx']", 0),
        }
        if new_cursor["file_idx"] >= len(self.shard_paths):
            raise ValueError(
                f"cursor['file_idx'] ({new_cursor['file_idx']}) out of range for {len(self.shard_paths)} shard(s)"
            )

        raw_carry = state.get("carry_tokens", [])
        if not isinstance(raw_carry, (list, tuple)):
            raise ValueError(f"state['carry_tokens'] must be a list or tuple, got {type(raw_carry).__name__}")
        new_carry: List[int] = []
        for idx, tid in enumerate(raw_carry):
            t_int = _req_int(tid, f"carry_tokens[{idx}]", 0)
            if cur_vocab is not None and t_int >= cur_vocab:
                raise ValueError(f"carry_tokens[{idx}]={t_int} >= vocab_size ({cur_vocab})")
            new_carry.append(t_int)

        raw_is_start = state.get("carry_is_doc_start", True)
        if not isinstance(raw_is_start, bool):
            raise ValueError(f"state['carry_is_doc_start'] must be bool, got {raw_is_start!r}")

        new_docs = _req_int(state.get("total_docs_yielded", 0), "total_docs_yielded", 0)
        new_tokens = _req_int(state.get("total_tokens_yielded", 0), "total_tokens_yielded", 0)
        new_packed = _req_int(state.get("total_packed_sequences_yielded", 0), "total_packed_sequences_yielded", 0)
        new_decontam = _req_int(state.get("total_decontaminated_sequences", 0), "total_decontaminated_sequences", 0)
        new_dropped = _req_int(state.get("total_dropped_sequences", 0), "total_dropped_sequences", 0)

        def _req_corpus_map(key: str) -> Dict[str, int]:
            raw_map = state.get(key, {"web": 0})
            if not isinstance(raw_map, dict):
                raise ValueError(f"state[{key!r}] must be a dict, got {type(raw_map).__name__}")
            return {str(k): _req_int(v, f"{key}[{k!r}]", 0) for k, v in raw_map.items()}

        new_corpus_seq = _req_corpus_map("corpus_seq_counts")
        new_corpus_non_pad = _req_corpus_map("corpus_non_pad_tokens")
        new_corpus_sup = _req_corpus_map("corpus_sup_tokens")

        # Commit atomically after all validations pass
        self.cursor = new_cursor
        self._carry_tokens = new_carry
        self._carry_is_doc_start = raw_is_start
        self.total_docs_yielded = new_docs
        self.total_tokens_yielded = new_tokens
        self.total_packed_sequences_yielded = new_packed
        self.total_decontaminated_sequences = new_decontam
        self.total_dropped_sequences = new_dropped
        self.corpus_seq_counts = new_corpus_seq
        self.corpus_non_pad_tokens = new_corpus_non_pad
        self.corpus_sup_tokens = new_corpus_sup
