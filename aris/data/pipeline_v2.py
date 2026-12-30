"""
AR.I.S Data Pipeline V2 (Manifest-Driven, Zero-Slice Truncation, O(1) Cursor Resumption)
Key Capabilities:
  1. Strict Manifest Ingestion: Reads solely 'train' role files; fails fast on missing files when strict_manifest=True.
  2. Precomputed 64-bit 13-Gram Decontamination: Filters training candidates (prompt & response) against held-out splits.
  3. Zero-Slice Truncation Guarantee: Every sequence ends with <|im_end|>; context shrinks to fit responses.
  4. 100% Supervised Response: Prompt is masked (-100); zero-supervised count is strictly 0.
  5. Budget-Paced Epoch Caps: Enforces <= 3 epochs on small corpora (MBPP, GSM8K, Dolly) paced evenly across the run.
  6. O(1) Cursor Resumption: Row-group Parquet streaming + deterministic seeded permutations + exact multi-turn cursors.
"""

from __future__ import annotations
import os
import re
import gzip
import json
import zlib
import array
import random
import hashlib
import tarfile
from pathlib import Path
from typing import Iterator, Tuple, List, Dict, Optional, Set, Any, Union
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset

from .manifest import get_manifest_entries, ManifestEntry
from .synthetic_stream import SyntheticStreamGenerator
from .tool_curriculum import ALL_GEN4_TOOLS, ToolCurriculumGenerator
from ..tokenizer.bpe_tokenizer import ArisTokenizer
from ..linguistic.ud_parser import ArisUDParser

BASE_DIR = Path(__file__).resolve().parent.parent.parent


def is_held_out_by_hash(prompt: str, split_pct: int = 1) -> bool:
    """Deterministic hash carve-out for Dolly and SmolTalk: 1% held-out test split."""
    norm = prompt.strip().encode("utf-8")
    h = int(hashlib.sha256(norm).hexdigest(), 16)
    return (h % 100) < split_pct


def resolve_data_path(base_data_dir: Path, rel_path: str) -> Path:
    """
    Resolves a manifest entry path against base_data_dir.
    Supports both repo-root layout (`base_data_dir/data/...`) and mounted data-root layout (`base_data_dir/...`).
    """
    candidate = base_data_dir / rel_path
    if candidate.exists():
        return candidate
    rel = Path(rel_path)
    if rel.parts and rel.parts[0] == "data" and len(rel.parts) > 1:
        stripped = base_data_dir / Path(*rel.parts[1:])
        if stripped.exists():
            return stripped
    return candidate


def _hash_13gram_ints(word_hashes: List[int], start: int) -> int:
    """Fast 64-bit integer mix over 13 pre-hashed words (zero per-window string/hashlib allocations)."""
    h1 = 0x9E3779B9
    h2 = 0x85EBCA6B
    for k in range(13):
        w = word_hashes[start + k]
        h1 = ((h1 * 1315423911) ^ w) & 0xFFFFFFFF
        h2 = ((h2 * 2654435761) + w + k) & 0xFFFFFFFF
    return (h1 << 32) | h2


def _normalize_13gram_words(text: str) -> List[str]:
    """Lowercases and strips non-operator punctuation while preserving math/code operators."""
    return re.findall(r"\w+|[+\-*/=<>!&|^~%]+", text.lower())


def hash_13gram(window: str) -> int:
    """Deterministic 64-bit hash for a normalized 13-word window."""
    words = _normalize_13gram_words(window)
    if len(words) != 13:
        digest = hashlib.blake2b(" ".join(words).encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little", signed=False)
    wh = [zlib.crc32(w.encode("utf-8")) for w in words]
    return _hash_13gram_ints(wh, 0)


def _extract_13gram_hashes_from_text(text: str, out_hashes: Set[int]) -> None:
    words = _normalize_13gram_words(text)
    if len(words) < 13:
        return
    wh = [zlib.crc32(w.encode("utf-8")) for w in words]
    for i in range(len(wh) - 12):
        out_hashes.add(_hash_13gram_ints(wh, i))


def _pick_writable_cache_dir(preferred: Optional[Path], data_dir: Path) -> Path:
    """Selects a writable directory for the 13-gram cache (never writes into read-only /kaggle/input)."""
    candidates = []
    if preferred is not None:
        candidates.append(preferred)
    candidates.append(BASE_DIR / "models")
    candidates.append(data_dir)
    candidates.append(Path("/kaggle/temp"))
    candidates.append(Path("/tmp"))

    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / ".aris_write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return cand
        except OSError:
            continue
    return Path.cwd()


def _extract_13grams_from_row(row: Dict[str, Any], hashes: Set[int]) -> None:
    """Extracts 13-gram hashes from flat strings, HotpotQA dict contexts, and chat message lists."""
    for key in ("instruction", "response", "question", "answer", "text", "code", "sentence"):
        val = row.get(key)
        if isinstance(val, str) and val:
            _extract_13gram_hashes_from_text(val, hashes)
    ctx = row.get("context")
    if isinstance(ctx, str) and ctx:
        _extract_13gram_hashes_from_text(ctx, hashes)
    elif isinstance(ctx, dict):
        for sent_group in ctx.get("sentences", []):
            if isinstance(sent_group, list):
                joined = " ".join(s for s in sent_group if isinstance(s, str))
                if joined:
                    _extract_13gram_hashes_from_text(joined, hashes)
    msgs = row.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if isinstance(msg, dict):
                content = msg.get("content")
                if isinstance(content, str) and content:
                    _extract_13gram_hashes_from_text(content, hashes)


def build_or_load_13gram_hashes(
    data_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
) -> Set[int]:
    """
    Loads precomputed 64-bit 13-gram hashes for all `role="held-out"` manifest datasets
    (including `.parquet`, `.jsonl`, `.jsonl.gz`, and HotpotQA dict contexts),
    validated against a source-file fingerprint so partial caches never go permanently stale.
    """
    resolved_data_dir = data_dir if data_dir is not None else Path(os.environ.get("ARIS_DATA_DIR", BASE_DIR))
    writable_dir = _pick_writable_cache_dir(cache_dir, resolved_data_dir)
    cache_path = writable_dir / "decontam_13gram_hashes_v2.bin"
    meta_path = writable_dir / "decontam_13gram_hashes_v2.meta.json"

    held_out_files: List[Tuple[str, Path]] = []
    fp_records: List[Dict[str, Any]] = []
    for entry in get_manifest_entries(role="held-out"):
        p = resolve_data_path(resolved_data_dir, entry.path)
        if p.exists():
            st = p.stat()
            held_out_files.append((entry.path, p))
            fp_records.append({"path": entry.path, "size": st.st_size, "mtime_ns": st.st_mtime_ns})
    fingerprint = hashlib.sha256(json.dumps(fp_records, sort_keys=True).encode("utf-8")).hexdigest()

    if cache_path.exists() and meta_path.exists() and cache_path.stat().st_size > 0:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            raw = cache_path.read_bytes()
            if meta.get("fingerprint") == fingerprint and (len(raw) % 8 == 0):
                arr = array.array("Q")
                arr.frombytes(raw)
                return set(arr)
        except Exception:
            pass

    hashes: Set[int] = set()
    for _, p in held_out_files:
        suffixes = "".join(p.suffixes).lower()
        if p.suffix == ".parquet":
            pf = pq.ParquetFile(p)
            for rg_idx in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg_idx)
                for row in tbl.to_pylist():
                    _extract_13grams_from_row(row, hashes)
        elif suffixes.endswith(".jsonl.gz"):
            with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        _extract_13grams_from_row(json.loads(line), hashes)
                    except json.JSONDecodeError:
                        continue
        elif p.suffix == ".jsonl":
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        _extract_13grams_from_row(json.loads(line), hashes)
                    except json.JSONDecodeError:
                        continue

    if hashes:
        tmp_cache = cache_path.with_suffix(".bin.tmp")
        arr = array.array("Q", sorted(hashes))
        with open(tmp_cache, "wb") as f:
            arr.tofile(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_cache, cache_path)
        meta_path.write_text(json.dumps({"fingerprint": fingerprint, "count": len(hashes)}), encoding="utf-8")
    return hashes


def format_gsm8k_answer(answer: str, tokenizer: Any) -> str:
    """
    Converts GSM8K `<<expr=val>>` calculator annotations into the exact text the model is trained on.
    - Tokenizers with tool tokens: `<|tool_call|>calc: expr<|tool_result|>val<|tool_response|>`
      (an executable trace the deliberation engine can run in its sandbox).
    - Tokenizers without tool tokens: inline `(expr=val)`.
    Shared by training (ArisDataPipelineV2) and held-out evaluation so GSM8K NLL/BPB is measured
    on the same surface form the model was trained to produce.
    """
    has_tool_tokens = (
        hasattr(tokenizer, "get_optional_token_id")
        and tokenizer.get_optional_token_id("<|tool_call|>") is not None
        and tokenizer.get_optional_token_id("<|tool_result|>") is not None
        and tokenizer.get_optional_token_id("<|tool_response|>") is not None
    )

    def _repl(match: re.Match) -> str:
        inner = match.group(1).strip()
        if "=" not in inner:
            return match.group(0)
        expr, val = inner.rsplit("=", 1)
        expr = expr.strip()
        val = val.strip()
        if not expr or not val:
            return match.group(0)
        if has_tool_tokens:
            return f"<|tool_call|>calc: {expr}<|tool_result|>{val}<|tool_response|>"
        return f"({expr}={val})"

    return re.sub(r"<<([^<>]*)>>", _repl, answer).strip()


class ArisDataPipelineV2(IterableDataset):
    """
    Manifest-driven data pipeline enforcing zero-slice truncation, budget-paced epoch caps,
    64-bit 13-gram decontamination, and O(1) cursor resumption.
    """

    def __init__(
        self,
        tokenizer: ArisTokenizer,
        max_seq_len: int = 384,
        decontaminate_13gram: bool = False,
        held_out_13grams: Optional[Set[Union[int, str]]] = None,
        epoch_caps: Optional[Dict[str, int]] = None,
        seed: int = 42,
        data_dir: Optional[Path] = None,
        strict_manifest: bool = True,
        total_target_sequences: Optional[int] = None,
        pretrain_mode: bool = False,
        pack_sequences: bool = True,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.decontaminate_13gram = decontaminate_13gram
        self.held_out_13grams = held_out_13grams if held_out_13grams is not None else set()
        self.seed = seed
        self.data_dir = Path(data_dir) if data_dir is not None else Path(os.environ.get("ARIS_DATA_DIR", BASE_DIR))
        self.strict_manifest = strict_manifest
        self.total_target_sequences = total_target_sequences
        self.pretrain_mode = pretrain_mode
        self.pack_sequences = pack_sequences
        self._pack_carry: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

        # Epoch caps (e.g. {"mbpp": 3, "gsm8k": 3, "dolly": 3})
        self.epoch_caps = dict(epoch_caps) if epoch_caps is not None else {}

        # Synthetic Stream (3% token share with packed sequences)
        self.synthetic_rate = 0.03
        self.synthetic_gen = SyntheticStreamGenerator(seed=self.seed + 1337)
        self.tool_gen = ToolCurriculumGenerator(seed=self.seed + 4004)
        self._saved_tool_rng_state = None
        self.synthetic_tokens_yielded = 0
        self.total_tokens_yielded = 0

        # Pipeline-local RNGs (never touch global random / torch RNG so background prefetching
        # cannot race with main-thread model initialization, dropout, or evaluation).
        self._rng = random.Random(self.seed)
        self._torch_rng = torch.Generator(device="cpu")
        self._torch_rng.manual_seed(self.seed)

        # Round-robin interleaving cursor across corpora for exact resumption
        self._rr_corpus_idx = 0
        self._rr_sub_idx = 0
        self._syn_slot_emitted = False
        self._exhausted_corpora: Set[str] = set()

        # Corpus Tracking State
        self.corpus_seq_counts: Dict[str, int] = {"synthetic": 0}
        self.corpus_non_pad_tokens: Dict[str, int] = {"synthetic": 0}
        self.corpus_sup_tokens: Dict[str, int] = {"synthetic": 0}
        self.corpus_epochs: Dict[str, int] = {}
        self.corpus_cursors: Dict[str, Dict[str, int]] = {}
        self.corpus_row_counts: Dict[str, int] = {}
        self.total_sequences_yielded = 0
        self.total_packed_sequences_yielded = 0
        self.total_dropped_sequences = 0
        self.total_decontaminated_sequences = 0
        self._has_saved_state = False

        # Resolve special token ID for <|im_end|> (fail loudly rather than guessing ID 5)
        raw_im_end = self.tokenizer.get_token_id("<|im_end|>")
        if not isinstance(raw_im_end, int) or isinstance(raw_im_end, bool) or raw_im_end < 0:
            raise ValueError(f"Invalid '<|im_end|>' token ID from tokenizer: {raw_im_end!r}")
        vocab_size = getattr(self.tokenizer, "vocab_size", None)
        if isinstance(vocab_size, int) and not isinstance(vocab_size, bool) and vocab_size > 0 and raw_im_end >= vocab_size:
            raise ValueError(f"'<|im_end|>' token ID ({raw_im_end}) must be < vocab_size ({vocab_size}).")
        self.im_end_id = raw_im_end

        # Load Manifest Entries
        self.train_entries = get_manifest_entries(role="train")
        self._organize_manifest_files()

    def _organize_manifest_files(self) -> None:
        """Map manifest entries to corpus groups and fail fast on missing train files if strict_manifest=True."""
        self.corpus_files: Dict[str, List[Path]] = {}
        self.missing_files: List[str] = []

        for entry in self.train_entries:
            p = resolve_data_path(self.data_dir, entry.path)
            if p.exists():
                self.corpus_files.setdefault(entry.corpus, []).append(p)
                self.corpus_epochs.setdefault(entry.corpus, 0)
                self.corpus_seq_counts.setdefault(entry.corpus, 0)
                self.corpus_non_pad_tokens.setdefault(entry.corpus, 0)
                self.corpus_sup_tokens.setdefault(entry.corpus, 0)
            else:
                self.missing_files.append(f"{entry.corpus}: {p}")

        if self.strict_manifest and self.missing_files:
            missing_preview = "\n  - ".join(self.missing_files[:10])
            raise FileNotFoundError(
                f"Strict manifest check failed: {len(self.missing_files)} required training file(s) missing "
                f"under data_dir={self.data_dir}:\n  - {missing_preview}"
            )

        # Estimate row counts cheaply from Parquet metadata or line counts for paced epoch caps
        for corpus, files in self.corpus_files.items():
            total_rows = 0
            for f in files:
                if f.suffix == ".parquet":
                    try:
                        total_rows += pq.ParquetFile(f).metadata.num_rows
                    except Exception:
                        pass
                elif f.suffix == ".jsonl":
                    try:
                        with open(f, "rb") as fl:
                            total_rows += sum(1 for _ in fl)
                    except Exception:
                        pass
            if total_rows > 0:
                self.corpus_row_counts[corpus] = total_rows
        # Aggregate smoltalk_* sub-corpora row counts under the combined schedule key 'smoltalk'
        smol_total = sum(
            self.corpus_row_counts.get(k, 0)
            for k in ("smoltalk_everyday", "smoltalk_magpie", "smoltalk_openhermes", "smoltalk_numina")
        )
        if smol_total > 0:
            self.corpus_row_counts["smoltalk"] = smol_total

    def check_13gram_contamination(self, *texts: str) -> bool:
        """Returns True if any 13-word window across provided texts overlaps with held-out benchmark sets."""
        if not self.decontaminate_13gram or not self.held_out_13grams:
            return False
        for text in texts:
            if not text:
                continue
            words = _normalize_13gram_words(text)
            if len(words) < 13:
                continue
            wh = [zlib.crc32(w.encode("utf-8")) for w in words]
            for i in range(len(wh) - 12):
                if _hash_13gram_ints(wh, i) in self.held_out_13grams:
                    return True
        return False

    def _mask_tool_result_spans(self, asst_toks: List[int]) -> List[int]:
        """
        Masks external tool-output tokens inside CLOSED `<|tool_result|> ... <|tool_response|>`
        spans with `-100` so the model reads real tool outputs as context instead of being
        trained to memorize/hallucinate sandbox outputs (Search-R1 style). Unclosed `<|tool_result|>`
        delimiters are left unmasked so terminal `<|im_end|>` stop supervision is never erased.
        """
        tr_id = self.tokenizer.get_optional_token_id("<|tool_result|>") if hasattr(self.tokenizer, "get_optional_token_id") else None
        resp_id = self.tokenizer.get_optional_token_id("<|tool_response|>") if hasattr(self.tokenizer, "get_optional_token_id") else None
        if tr_id is None or resp_id is None or tr_id not in asst_toks:
            return list(asst_toks)

        masked = list(asst_toks)
        idx = 0
        n = len(asst_toks)
        while idx < n:
            if asst_toks[idx] == tr_id:
                try:
                    end_idx = asst_toks.index(resp_id, idx + 1)
                except ValueError:
                    # Unclosed `<|tool_result|>`: stop without masking tail / `<|im_end|>`
                    break
                for pos in range(idx + 1, end_idx):
                    masked[pos] = -100
                idx = end_idx + 1
            else:
                idx += 1
        return masked

    def _shrink_context_and_tokenize(
        self,
        raw_prompt: str,
        raw_response: str,
        corpus_type: str = "general",
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Guarantees that:
        1. Response is 100% complete and ends with <|im_end|>.
        2. Premise/question opening entities are NEVER blind left-truncated.
        3. If prompt+response cannot fit in max_seq_len, the example is safely dropped.
        4. In SFT mode, prompt tokens and external tool-result payloads are masked with -100.
        """
        raw_prompt = "" if raw_prompt is None else raw_prompt
        raw_response = "" if raw_response is None else raw_response
        asst_prefix_text = self.tokenizer.generation_prefix("assistant")
        asst_header_toks = self.tokenizer.encode(asst_prefix_text, add_special_tokens=False, allow_special=True)
        # Never allow raw dataset responses to inject arbitrary special tokens (e.g. <|im_end|>, <|eos|>, <|reserved_*|>).
        # Only structured GSM8K and Gen 4 tool-practice curricula are permitted to emit the allowlisted thought/tool tokens.
        if corpus_type == "gsm8k" or corpus_type == "tool_practice" or corpus_type.startswith("tool_"):
            allowed_gsm8k_toks = (
                "<|thought|>",
                "<|thought_end|>",
                "<|tool_call|>",
                "<|tool_result|>",
                "<|tool_response|>",
            )
            allow_pat = re.compile("|".join(re.escape(t) for t in sorted(allowed_gsm8k_toks, key=len, reverse=True)))
            body_content_toks: List[int] = []
            pos = 0
            for m in allow_pat.finditer(raw_response):
                if m.start() > pos:
                    body_content_toks.extend(
                        self.tokenizer.encode(raw_response[pos:m.start()], add_special_tokens=False, allow_special=False)
                    )
                body_content_toks.extend(
                    self.tokenizer.encode(m.group(0), add_special_tokens=False, allow_special=True)
                )
                pos = m.end()
            if pos < len(raw_response):
                body_content_toks.extend(
                    self.tokenizer.encode(raw_response[pos:], add_special_tokens=False, allow_special=False)
                )
        else:
            body_content_toks = self.tokenizer.encode(raw_response, add_special_tokens=False, allow_special=False)
        asst_end_toks = self.tokenizer.encode("<|im_end|>\n", add_special_tokens=False, allow_special=True)
        asst_body_toks = body_content_toks + asst_end_toks
        asst_toks = asst_header_toks + asst_body_toks

        empty_user_toks = self.tokenizer.encode(
            self.tokenizer.format_chat_message("user", ""),
            add_special_tokens=False,
            allow_special=True,
        )
        min_overhead = len(empty_user_toks) + 4

        if len(asst_toks) + min_overhead > self.max_seq_len:
            self.total_dropped_sequences += 1
            return None

        max_prompt_tok_budget = self.max_seq_len - len(asst_toks)
        user_text = self.tokenizer.format_chat_message("user", raw_prompt)
        user_toks = self.tokenizer.encode(user_text, add_special_tokens=False, allow_special=True)

        # Never blind left-truncate premises: drop overlong samples cleanly to prevent hallucination gradients.
        if len(user_toks) > max_prompt_tok_budget:
            self.total_dropped_sequences += 1
            return None

        full_seq = user_toks + asst_toks
        if len(full_seq) > self.max_seq_len:
            self.total_dropped_sequences += 1
            return None

        if self.im_end_id not in asst_body_toks:
            self.total_dropped_sequences += 1
            return None

        if len(asst_body_toks) == 0:
            self.total_dropped_sequences += 1
            return None

        # The assistant header ('<|im_start|>assistant\n') is always provided by the PROMPT at
        # inference time (deliberation.py / eval harness), so in SFT it is masked like the user turn.
        # Only the reply body (plus its closing <|im_end|>) is supervised. In pretrain mode every
        # token carries loss except sandbox tool outputs.
        masked_body = self._mask_tool_result_spans(asst_body_toks)
        if self.pretrain_mode:
            targets = list(user_toks) + list(asst_header_toks) + masked_body
        else:
            targets = [-100] * (len(user_toks) + len(asst_header_toks)) + masked_body

        return torch.tensor(full_seq, dtype=torch.long), torch.tensor(targets, dtype=torch.long)

    def _get_cursor(self, corpus: str, defaults: Dict[str, int]) -> Dict[str, int]:
        cur = self.corpus_cursors.get(corpus)
        if cur is None:
            cur = dict(defaults)
            self.corpus_cursors[corpus] = cur
        return cur

    def _seeded_perm(self, n: int, *salt: Any) -> List[int]:
        idx = list(range(n))
        rng = random.Random(f"{self.seed}:{':'.join(map(str, salt))}")
        rng.shuffle(idx)
        return idx

    def _iter_parquet_rows(
        self,
        corpus: str,
        files: List[Path],
        columns: Optional[List[str]] = None,
    ) -> Iterator[Tuple[Dict[str, Any], Dict[str, int]]]:
        """
        Streams Parquet files row-group-by-row-group with deterministic seeded shuffling
        and O(1) cursor jump on resume.
        """
        if not files:
            return
        cap = self.epoch_caps.get(corpus)
        cur = self._get_cursor(
            corpus,
            {"file_idx": 0, "rg_idx": 0, "row_idx": 0, "turn_idx": 0, "epoch": 1, "draws": 0},
        )

        while cap is None or cur["epoch"] <= cap:
            self.corpus_epochs[corpus] = cur["epoch"]
            started_at_zero = (cur["file_idx"] == 0 and cur["rg_idx"] == 0 and cur["row_idx"] == 0)
            epoch_start_draws = cur.get("draws", 0)
            file_order = self._seeded_perm(len(files), corpus, cur["epoch"], "files")

            while cur["file_idx"] < len(file_order):
                f = files[file_order[cur["file_idx"]]]
                pf = pq.ParquetFile(f)
                num_rgs = pf.num_row_groups
                rg_order = self._seeded_perm(num_rgs, corpus, cur["epoch"], cur["file_idx"], "rgs")

                while cur["rg_idx"] < len(rg_order):
                    tbl = pf.read_row_group(rg_order[cur["rg_idx"]], columns=columns)
                    rows = tbl.to_pylist()
                    row_order = self._seeded_perm(
                        len(rows), corpus, cur["epoch"], cur["file_idx"], cur["rg_idx"], "rows"
                    )

                    while cur["row_idx"] < len(row_order):
                        row = rows[row_order[cur["row_idx"]]]
                        yield row, cur
                        cur["row_idx"] += 1
                        cur["turn_idx"] = 0

                    cur["row_idx"] = 0
                    cur["rg_idx"] += 1

                cur["rg_idx"] = 0
                cur["file_idx"] += 1

            cur["file_idx"] = 0
            cur["epoch"] += 1
            if started_at_zero and cur.get("draws", 0) == epoch_start_draws:
                # Full epoch produced zero valid samples; stop instead of spinning forever at 100% CPU.
                break

    def _iter_single_turn_rows(
        self,
        corpus: str,
        files: List[Path],
        columns: Optional[List[str]] = None,
    ) -> Iterator[Tuple[Dict[str, Any], Dict[str, int]]]:
        """
        Row iterator for corpora that produce at most ONE sample per row (GSM8K, MBPP, HotpotQA, SQuAD).

        Cursor contract shared with multi-turn corpora: `turn_idx` = how many parts of the current
        row were already consumed. A row is marked consumed (`turn_idx = 1`) BEFORE its sample is
        handed downstream, so a checkpoint taken while the generator is suspended on that yield
        resumes at the NEXT row instead of re-training the same row after every session restart.
        """
        for row, cur in self._iter_parquet_rows(corpus, files, columns=columns):
            if cur["turn_idx"] > 0:
                # Already consumed before the checkpoint that we resumed from.
                continue
            cur["turn_idx"] = 1
            yield row, cur

    # -----------------------------------------------------------------
    # Manifest-Driven Corpus Iterators
    # -----------------------------------------------------------------
    def _format_gsm8k_tool_trace(self, answer: str) -> str:
        """Delegates to the shared module-level formatter so training and evaluation stay identical."""
        return format_gsm8k_answer(answer, self.tokenizer)

    def _iter_gsm8k(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        files = self.corpus_files.get("gsm8k", [])
        for r, cur in self._iter_single_turn_rows("gsm8k", files):
            q = (r.get("question") or "").strip()
            a = (r.get("answer") or "").strip()
            if not q or not a:
                continue
            if self.check_13gram_contamination(q, a):
                self.total_decontaminated_sequences += 1
                continue
            tool_a = self._format_gsm8k_tool_trace(a)
            sample = self._shrink_context_and_tokenize(q, tool_a, "gsm8k")
            if sample:
                cur["draws"] += 1
                yield sample

    def _iter_mbpp(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        files = self.corpus_files.get("mbpp", [])
        for r, cur in self._iter_single_turn_rows("mbpp", files):
            text = (r.get("text") or "").strip()
            code = (r.get("code") or "").strip()
            if not text or not code:
                continue
            if self.check_13gram_contamination(text, code):
                self.total_decontaminated_sequences += 1
                continue
            p = f"Write a Python program to solve this task:\n{text}"
            resp = f"```python\n{code}\n```"
            sample = self._shrink_context_and_tokenize(p, resp, "mbpp")
            if sample:
                cur["draws"] += 1
                yield sample

    def _iter_hotpotqa(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        files = self.corpus_files.get("hotpotqa", [])
        for r, cur in self._iter_single_turn_rows("hotpotqa", files):
            q = (r.get("question") or "").strip()
            ans = (r.get("answer") or "").strip()
            ctx = r.get("context", {})
            supp = r.get("supporting_facts", {})
            if not q or not ans:
                continue

            title_map: Dict[str, List[str]] = {}
            if isinstance(ctx, dict):
                for t, sents in zip(ctx.get("title", []), ctx.get("sentences", [])):
                    title_map[t] = sents

            # Build supporting-fact index map so supporting sentences are NEVER truncated away
            supp_titles: List[str] = []
            supp_sent_indices: Dict[str, Set[int]] = {}
            seen_supp: Set[str] = set()
            if isinstance(supp, dict):
                s_titles = supp.get("title", [])
                s_ids = supp.get("sent_id", [])
                for idx_s, t in enumerate(s_titles):
                    if t not in title_map:
                        continue
                    if t not in seen_supp:
                        supp_titles.append(t)
                        seen_supp.add(t)
                    if idx_s < len(s_ids):
                        supp_sent_indices.setdefault(t, set()).add(int(s_ids[idx_s]))

            distractor_titles = [t for t in title_map.keys() if t not in seen_supp]
            rng = random.Random(f"{self.seed}:hotpot:{cur['epoch']}:{cur['file_idx']}:{cur['rg_idx']}:{cur['row_idx']}")
            rng.shuffle(distractor_titles)
            selected_titles = supp_titles + distractor_titles[:2]
            rng.shuffle(selected_titles)

            ctx_parts: List[str] = []
            for t in selected_titles:
                sents = title_map[t]
                if t in supp_sent_indices:
                    keep = set(supp_sent_indices[t])
                    expanded = sorted(i for i in range(len(sents)) if any(abs(i - k) <= 1 for k in keep))
                    text_block = " ".join(sents[i].strip() for i in expanded if 0 <= i < len(sents))
                else:
                    text_block = " ".join(s.strip() for s in sents[:2])
                ctx_parts.append(f"[{t}] {text_block}".strip())

            ctx_str = "\n".join(ctx_parts)
            if self.check_13gram_contamination(q, ctx_str, ans):
                self.total_decontaminated_sequences += 1
                continue
            p = f"Background Information:\n{ctx_str}\nQuestion: {q}"
            sample = self._shrink_context_and_tokenize(p, ans, "hotpotqa")
            if sample:
                cur["draws"] += 1
                yield sample

    def _iter_squad(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        files = self.corpus_files.get("squad", [])
        has_thought = (
            hasattr(self.tokenizer, "get_optional_token_id")
            and self.tokenizer.get_optional_token_id("<|thought|>") is not None
            and self.tokenizer.get_optional_token_id("<|thought_end|>") is not None
        )
        for r, cur in self._iter_single_turn_rows("squad", files):
            # Answerable/unanswerable emission counters live in the cursor so the <= 25%
            # abstention ratio survives checkpoint resumption.
            ans_emitted = cur.get("ans_emitted", 0)
            unans_emitted = cur.get("unans_emitted", 0)
            q = (r.get("question") or "").strip()
            ctx = (r.get("context") or "").strip()
            ans_list = r.get("answers", {}).get("text", [])
            ans = ans_list[0].strip() if ans_list else ""
            if not q:
                continue
            if not ans:
                # Cap unanswerable abstention rows at <= 25% of emitted SQuAD samples
                # to train epistemic calibration without inducing lazy abstention collapse.
                if (unans_emitted + 1) > max(1, (ans_emitted + 1) // 3):
                    continue
                if has_thought:
                    target_resp = "<|thought|>The provided context does not contain enough evidence to answer this question.<|thought_end|>I cannot determine this from the provided context."
                else:
                    target_resp = "I cannot determine this from the provided context."
            else:
                target_resp = ans
            if self.check_13gram_contamination(q, ctx, target_resp):
                self.total_decontaminated_sequences += 1
                continue
            p = f"Context:\n{ctx}\n\nQuestion: {q}" if ctx else f"Question: {q}"
            sample = self._shrink_context_and_tokenize(p, target_resp, "squad")
            if sample:
                cur["draws"] += 1
                if ans:
                    cur["ans_emitted"] = ans_emitted + 1
                else:
                    cur["unans_emitted"] = unans_emitted + 1
                yield sample

    def _iter_dolly(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        files = self.corpus_files.get("dolly", [])
        if not files:
            return
        cap = self.epoch_caps.get("dolly")
        cur = self._get_cursor("dolly", {"file_idx": 0, "row_idx": 0, "epoch": 1, "draws": 0})

        while cap is None or cur["epoch"] <= cap:
            self.corpus_epochs["dolly"] = cur["epoch"]
            started_at_zero = (cur["file_idx"] == 0 and cur["row_idx"] == 0)
            epoch_start_draws = cur.get("draws", 0)
            file_order = self._seeded_perm(len(files), "dolly", cur["epoch"], "files")

            while cur["file_idx"] < len(file_order):
                f = files[file_order[cur["file_idx"]]]
                with open(f, "r", encoding="utf-8") as fl:
                    lines = fl.readlines()
                row_order = self._seeded_perm(len(lines), "dolly", cur["epoch"], cur["file_idx"], "rows")

                while cur["row_idx"] < len(row_order):
                    r = json.loads(lines[row_order[cur["row_idx"]]])
                    cur["row_idx"] += 1
                    inst = (r.get("instruction") or "").strip()
                    ctx = (r.get("context") or "").strip()
                    resp = (r.get("response") or "").strip()
                    if not inst or not resp:
                        continue
                    if is_held_out_by_hash(inst, split_pct=1):
                        continue
                    if self.check_13gram_contamination(inst, ctx, resp):
                        self.total_decontaminated_sequences += 1
                        continue
                    p = f"Context:\n{ctx}\n\nInstruction: {inst}" if ctx else inst
                    sample = self._shrink_context_and_tokenize(p, resp, "dolly")
                    if sample:
                        cur["draws"] += 1
                        yield sample

                cur["row_idx"] = 0
                cur["file_idx"] += 1

            cur["file_idx"] = 0
            cur["epoch"] += 1
            if started_at_zero and cur.get("draws", 0) == epoch_start_draws:
                break

    def _iter_multiturn_parquet(
        self,
        corpus: str,
        files: List[Path],
        apply_hash_carveout: bool,
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        for row, cur in self._iter_parquet_rows(corpus, files, columns=["messages"]):
            if cur["turn_idx"] == 0:
                cur["rows_consumed"] = cur.get("rows_consumed", 0) + 1
            d = row.get("messages")
            if not d or len(d) < 2:
                continue
            start_turn = cur["turn_idx"]
            for idx in range(start_turn, len(d) - 1):
                cur["turn_idx"] = idx + 1
                if d[idx].get("role") == "user" and d[idx + 1].get("role") == "assistant":
                    u = (d[idx].get("content") or "").strip()
                    a = (d[idx + 1].get("content") or "").strip()
                    if u and a:
                        if apply_hash_carveout and is_held_out_by_hash(u, split_pct=1):
                            continue
                        if self.check_13gram_contamination(u, a):
                            self.total_decontaminated_sequences += 1
                            continue
                        sample = self._shrink_context_and_tokenize(u, a, corpus)
                        if sample:
                            cur["draws"] += 1
                            yield sample

    def _iter_smoltalk(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        all_smol = (
            self.corpus_files.get("smoltalk_everyday", [])
            + self.corpus_files.get("smoltalk_magpie", [])
            + self.corpus_files.get("smoltalk_openhermes", [])
            + self.corpus_files.get("smoltalk_numina", [])
        )
        yield from self._iter_multiturn_parquet("smoltalk", all_smol, apply_hash_carveout=True)

    def _iter_ultrachat(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        files = self.corpus_files.get("ultrachat", [])
        yield from self._iter_multiturn_parquet("ultrachat", files, apply_hash_carveout=False)

    def _get_or_extract_ud_train_files(self, archive_path: Path) -> List[Path]:
        """
        Extracts *-train.conllu files once into a writable cache directory fingerprinted
        by the source archive's (name, size, mtime_ns) so resumes stay fast without reusing
        stale extractions from a different archive.
        """
        st = archive_path.stat()
        archive_fp = f"{archive_path.name}:{st.st_size}:{st.st_mtime_ns}"
        cache_root = _pick_writable_cache_dir(BASE_DIR / "models", self.data_dir) / "ud_train_cache"
        done_marker = cache_root / ".ud_extracted"
        if done_marker.exists():
            try:
                marker_data = json.loads(done_marker.read_text(encoding="utf-8"))
                if marker_data.get("fingerprint") == archive_fp:
                    cached = sorted(cache_root.glob("*-train.conllu"))
                    if cached:
                        if marker_data.get("sentence_count"):
                            self.corpus_row_counts["ud"] = int(marker_data["sentence_count"])
                        return cached
            except Exception:
                pass

        cache_root.mkdir(parents=True, exist_ok=True)
        for old_file in cache_root.glob("*-train.conllu"):
            try:
                old_file.unlink()
            except OSError:
                pass
        extracted: List[Path] = []
        sentence_count = 0
        with tarfile.open(archive_path, "r:gz") as tar:
            for idx, m in enumerate(tar.getmembers()):
                if m.isfile() and m.name.endswith("-train.conllu"):
                    f = tar.extractfile(m)
                    if not f:
                        continue
                    data = f.read()
                    sentence_count += data.replace(b"\r\n", b"\n").count(b"\n\n")
                    safe_name = f"{idx:04d}_{Path(m.name).name}"
                    dest = cache_root / safe_name
                    tmp_dest = dest.with_name(f"{safe_name}.tmp")
                    with open(tmp_dest, "wb") as out:
                        out.write(data)
                    os.replace(tmp_dest, dest)
                    extracted.append(dest)
        if sentence_count > 0:
            self.corpus_row_counts["ud"] = sentence_count
        done_marker.write_text(
            json.dumps({"fingerprint": archive_fp, "file_count": len(extracted), "sentence_count": sentence_count}),
            encoding="utf-8",
        )
        return sorted(extracted)

    def _iter_tool_practice(self, include_chains: bool = False) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Yields non-memorizing closed-loop Gen 4 single-tool-observation traces across all 12 tools
        with round-robin interleaving, O(1) cursor resumption, and `epoch_caps` support.
        Reads per-tool `.jsonl` files under `data_dir/tools/` if present (excluding `chains.jsonl`
        unless `include_chains=True`), otherwise streams procedurally via `self.tool_gen`.
        """
        tools_dir = self.data_dir / "tools"
        if not tools_dir.is_dir():
            tools_dir = self.data_dir / "data" / "tools"
        cap = self.epoch_caps.get("tool_practice")
        if tools_dir.is_dir():
            files = sorted(
                fp for fp in tools_dir.glob("*.jsonl")
                if include_chains or fp.name != "chains.jsonl"
            )
            if not files:
                return
            cur = self._get_cursor("tool_practice", {"file_idx": 0, "line_idx": 0, "epoch": 1, "draws": 0})
            while cap is None or cur["epoch"] <= cap:
                self.corpus_epochs["tool_practice"] = cur["epoch"]
                started_at_zero = (cur["file_idx"] == 0 and cur["line_idx"] == 0)
                epoch_start_draws = cur.get("draws", 0)
                handles = [open(fp, "r", encoding="utf-8") for fp in files]
                try:
                    # Fast-forward all file handles to the resumed round-robin position
                    for i, fh in enumerate(handles):
                        skip_n = cur["line_idx"] + (1 if i < cur["file_idx"] else 0)
                        for _ in range(skip_n):
                            fh.readline()
                    active = [True] * len(handles)
                    while any(active):
                        for i in range(cur["file_idx"], len(handles)):
                            cur["file_idx"] = i
                            if not active[i]:
                                continue
                            raw_line = handles[i].readline()
                            if not raw_line:
                                active[i] = False
                                continue
                            line_s = raw_line.strip()
                            if not line_s:
                                continue
                            row = json.loads(line_s)
                            p = (row.get("instruction") or "").strip()
                            r = (row.get("response") or "").strip()
                            if not p or not r:
                                continue
                            sample = self._shrink_context_and_tokenize(p, r, "tool_practice")
                            if sample:
                                cur["draws"] += 1
                                cur["file_idx"] = i + 1
                                yield sample
                        cur["file_idx"] = 0
                        cur["line_idx"] += 1
                finally:
                    for fh in handles:
                        fh.close()
                cur["file_idx"] = 0
                cur["line_idx"] = 0
                cur["epoch"] += 1
                if started_at_zero and cur["draws"] == epoch_start_draws:
                    break
            return

        epoch_size = 1_000_000
        cur = self._get_cursor("tool_practice", {"item_idx": 0, "epoch": 1, "draws": 0})
        stride = len(ALL_GEN4_TOOLS) + (1 if include_chains else 0)
        while cap is None or cur["epoch"] <= cap:
            self.corpus_epochs["tool_practice"] = cur["epoch"]
            while cur["item_idx"] < epoch_size:
                slot = cur["item_idx"] % stride
                cur["item_idx"] += 1
                if include_chains and slot == len(ALL_GEN4_TOOLS):
                    p, r = self.tool_gen.generate_chain_sample()
                else:
                    p, r = self.tool_gen.generate_sample(ALL_GEN4_TOOLS[slot])
                sample = self._shrink_context_and_tokenize(p, r, "tool_practice")
                if sample:
                    cur["draws"] += 1
                    yield sample
            cur["item_idx"] = 0
            cur["epoch"] += 1

    def _iter_ud(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """UD Syntax: STRICTLY streams cached *-train.conllu files with O(1) file/item cursoring."""
        files = self.corpus_files.get("ud", [])
        if not files:
            return
        conllu_files = self._get_or_extract_ud_train_files(files[0])
        if not conllu_files:
            return
        cap = self.epoch_caps.get("ud")
        cur = self._get_cursor("ud", {"member_idx": 0, "item_idx": 0, "epoch": 1, "draws": 0})

        while cap is None or cur["epoch"] <= cap:
            self.corpus_epochs["ud"] = cur["epoch"]
            started_at_zero = (cur["member_idx"] == 0 and cur["item_idx"] == 0)
            epoch_start_draws = cur.get("draws", 0)
            while cur["member_idx"] < len(conllu_files):
                fpath = conllu_files[cur["member_idx"]]
                with open(fpath, "r", encoding="utf-8", errors="replace") as fl:
                    for idx, sent in enumerate(ArisUDParser.parse_conllu_text(fl)):
                        if idx < cur["item_idx"]:
                            continue
                        cur["item_idx"] = idx + 1
                        if not sent.text or len(sent.tokens) < 3:
                            continue
                        upos_str = " ".join(f"{t.form}/{t.upos}" for t in sent.tokens)
                        p = f"Sentence: {sent.text}\nProvide the Universal POS tags for each word."
                        sample = self._shrink_context_and_tokenize(p, upos_str, "ud")
                        if sample:
                            cur["draws"] += 1
                            yield sample
                cur["item_idx"] = 0
                cur["member_idx"] += 1
            cur["member_idx"] = 0
            cur["epoch"] += 1
            if started_at_zero and cur.get("draws", 0) == epoch_start_draws:
                break

    # -----------------------------------------------------------------
    # Interleaved Stream with Budget-Paced Epoch Caps & O(1) Resume
    # -----------------------------------------------------------------
    def _apply_saved_resume_state(self) -> None:
        """Restores exact token metrics and pipeline-local RNG states once from checkpoint upon resuming."""
        self._has_saved_state = False
        if hasattr(self, "_saved_synthetic_tokens"):
            self.synthetic_tokens_yielded = self._saved_synthetic_tokens
        if hasattr(self, "_saved_total_tokens"):
            self.total_tokens_yielded = self._saved_total_tokens
        if hasattr(self, "_saved_rng_state") and self._saved_rng_state is not None:
            try:
                self._rng.setstate(self._saved_rng_state)
            except Exception:
                pass
        if hasattr(self, "_saved_synthetic_rng_state") and self._saved_synthetic_rng_state is not None:
            try:
                self.synthetic_gen.rng.setstate(self._saved_synthetic_rng_state)
            except Exception:
                pass
        if hasattr(self, "_saved_tool_rng_state") and self._saved_tool_rng_state is not None:
            try:
                self.tool_gen._rng.setstate(self._saved_tool_rng_state)
            except Exception:
                pass
        if hasattr(self, "_saved_torch_state") and self._saved_torch_state is not None:
            try:
                t_state = self._saved_torch_state
                if isinstance(t_state, torch.Tensor):
                    t_state = t_state.to(device="cpu", dtype=torch.uint8)
                self._torch_rng.set_state(t_state)
            except Exception:
                pass

    def _should_pace_defer(self, corpus: str) -> bool:
        """
        Spreads capped corpora evenly across `total_target_sequences` to prevent
        burning all allowed epochs in the first ~250 steps (catastrophic forgetting).
        """
        cap = self.epoch_caps.get(corpus)
        if cap is None or not self.total_target_sequences:
            return False
        row_count = self.corpus_row_counts.get(corpus, 0)
        if row_count <= 0:
            return False
        max_draws = cap * row_count
        cur = self.corpus_cursors.get(corpus, {})
        # For multi-turn corpora (ultrachat, smoltalk), pace by consumed rows rather than emitted turn-pairs.
        consumed = cur.get("rows_consumed") if corpus in ("ultrachat", "smoltalk") else cur.get("draws", 0)
        if consumed is None:
            consumed = cur.get("draws", 0)
        if consumed >= max_draws:
            return True
        progress_count = self.total_packed_sequences_yielded if self.pack_sequences else self.total_sequences_yielded
        progress = min(1.0, progress_count / max(1, self.total_target_sequences))
        expected_draws = max(1.0, max_draws * progress)
        return consumed > expected_draws

    def _iter_raw_sequences_with_docs(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if self._has_saved_state:
            self._apply_saved_resume_state()
        else:
            self._rng = random.Random(self.seed)
            self._torch_rng = torch.Generator(device="cpu")
            self._torch_rng.manual_seed(self.seed)
            self.synthetic_gen = SyntheticStreamGenerator(seed=self.seed + 1337)
            self.tool_gen = ToolCurriculumGenerator(seed=self.seed + 4004)
            self.synthetic_tokens_yielded = 0
            self.total_tokens_yielded = 0
            self.total_packed_sequences_yielded = 0
            self._rr_corpus_idx = 0
            self._rr_sub_idx = 0
            self._syn_slot_emitted = False
            self._exhausted_corpora = set()

        iter_schedule = [
            ("squad", self._iter_squad(), 2),
            ("dolly", self._iter_dolly(), 2),
            ("smoltalk", self._iter_smoltalk(), 2),
            ("ultrachat", self._iter_ultrachat(), 2),
            ("hotpotqa", self._iter_hotpotqa(), 1),
            ("gsm8k", self._iter_gsm8k(), 2),
            ("mbpp", self._iter_mbpp(), 2),
            ("ud", self._iter_ud(), 1),
        ]
        has_tool_tokens = (
            hasattr(self.tokenizer, "get_optional_token_id")
            and self.tokenizer.get_optional_token_id("<|tool_call|>") is not None
        )
        if not self.pretrain_mode and has_tool_tokens:
            iter_schedule.append(("tool_practice", self._iter_tool_practice(), 2))
        n_corpora = len(iter_schedule)
        exhausted = self._exhausted_corpora
        bypass_pacing = False

        while len(exhausted) < n_corpora:
            active_yields = 0
            start_c_idx = self._rr_corpus_idx % n_corpora if n_corpora > 0 else 0
            for step_offset in range(n_corpora):
                c_idx = (start_c_idx + step_offset) % n_corpora
                corpus, it, count = iter_schedule[c_idx]
                start_sub = self._rr_sub_idx if step_offset == 0 else 0
                self._rr_corpus_idx = c_idx
                if corpus in exhausted:
                    self._rr_sub_idx = 0
                    self._syn_slot_emitted = False
                    continue
                if not bypass_pacing and self._should_pace_defer(corpus):
                    self._rr_sub_idx = 0
                    self._syn_slot_emitted = False
                    continue
                for sub_idx in range(start_sub, count):
                    if not bypass_pacing and self._should_pace_defer(corpus):
                        self._rr_sub_idx = 0
                        self._syn_slot_emitted = False
                        break
                    if (
                        not self._syn_slot_emitted
                        and self.total_tokens_yielded >= 3000
                        and (self.synthetic_tokens_yielded / self.total_tokens_yielded) < self.synthetic_rate
                    ):
                        p_inps, p_tgts, p_docs = self.synthetic_gen.pack_synthetic_with_doc_ids(
                            self.tokenizer, self.max_seq_len, pretrain_mode=self.pretrain_mode
                        )
                        if p_inps:
                            s_inp = torch.tensor(p_inps, dtype=torch.long)
                            s_tgt = torch.tensor(p_tgts, dtype=torch.long)
                            s_doc = torch.tensor(p_docs, dtype=torch.long)
                            active_yields += 1
                            tok_len = len(s_inp)
                            self.synthetic_tokens_yielded += tok_len
                            self.total_tokens_yielded += tok_len
                            self.total_sequences_yielded += 1
                            self.corpus_seq_counts["synthetic"] = self.corpus_seq_counts.get("synthetic", 0) + 1
                            self.corpus_non_pad_tokens["synthetic"] = self.corpus_non_pad_tokens.get("synthetic", 0) + tok_len
                            self.corpus_sup_tokens["synthetic"] = self.corpus_sup_tokens.get("synthetic", 0) + int(
                                (s_tgt != -100).sum().item()
                            )
                            # Mark synthetic emitted for this slot so resuming advances straight to real draw
                            self._rr_corpus_idx = c_idx
                            self._rr_sub_idx = sub_idx
                            self._syn_slot_emitted = True
                            yield s_inp, s_tgt, s_doc

                    self._syn_slot_emitted = False
                    try:
                        inp, tgt = next(it)
                        active_yields += 1
                        non_pad = len(inp)
                        self.total_tokens_yielded += non_pad
                        self.total_sequences_yielded += 1
                        self.corpus_seq_counts[corpus] = self.corpus_seq_counts.get(corpus, 0) + 1
                        sup = int((tgt != -100).sum().item())
                        self.corpus_non_pad_tokens[corpus] = self.corpus_non_pad_tokens.get(corpus, 0) + non_pad
                        self.corpus_sup_tokens[corpus] = self.corpus_sup_tokens.get(corpus, 0) + sup
                        if sub_idx + 1 < count:
                            self._rr_corpus_idx = c_idx
                            self._rr_sub_idx = sub_idx + 1
                        else:
                            self._rr_corpus_idx = (c_idx + 1) % n_corpora
                            self._rr_sub_idx = 0
                        yield inp, tgt, torch.zeros(non_pad, dtype=torch.long)
                    except StopIteration:
                        exhausted.add(corpus)
                        self._rr_corpus_idx = (c_idx + 1) % n_corpora
                        self._rr_sub_idx = 0
                        break
                else:
                    self._rr_corpus_idx = (c_idx + 1) % n_corpora
                    self._rr_sub_idx = 0
                    self._syn_slot_emitted = False

            bypass_pacing = False
            if active_yields == 0:
                uncapped_left = [c for c, _, _ in iter_schedule if c not in exhausted and c not in self.epoch_caps]
                if uncapped_left:
                    break
                remaining_capped = []
                for c, _, _ in iter_schedule:
                    if c in exhausted:
                        continue
                    cur = self.corpus_cursors.get(c, {})
                    prog = cur.get("rows_consumed") if c in ("ultrachat", "smoltalk") else cur.get("draws", 0)
                    if prog is None:
                        prog = cur.get("draws", 0)
                    if prog < self.epoch_caps.get(c, 0) * self.corpus_row_counts.get(c, 0):
                        remaining_capped.append(c)
                if not remaining_capped:
                    break
                bypass_pacing = True

    def _iter_raw_sequences(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        for inp, tgt, _ in self._iter_raw_sequences_with_docs():
            yield inp, tgt

    def iter_packed_with_doc_ids(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Yields (input_ids, target_ids, doc_ids) where every packed document AND every packed
        synthetic Q&A example receives a strictly unique integer doc_id so ArisLM applies
        exact block-diagonal attention isolation and reset RoPE positions.
        """
        raw_iter = self._iter_raw_sequences_with_docs()
        if not self.pack_sequences:
            for inp, tgt, doc_ids in raw_iter:
                self.total_packed_sequences_yielded += 1
                yield inp, tgt, doc_ids
            return

        buf_inps: List[torch.Tensor] = []
        buf_tgts: List[torch.Tensor] = []
        buf_docs: List[torch.Tensor] = []
        buf_len = 0
        next_doc_id = 0

        def _unpack_carry(carry):
            if len(carry) == 3:
                return carry[0], carry[1], carry[2]
            c_i, c_t = carry
            return c_i, c_t, torch.zeros(len(c_i), dtype=torch.long)

        def _append_segment(seg_inp: torch.Tensor, seg_tgt: torch.Tensor, seg_doc: torch.Tensor, is_first: bool) -> None:
            nonlocal buf_len, next_doc_id
            if not is_first and len(seg_tgt) > 0:
                seg_tgt = seg_tgt.clone()
                seg_tgt[0] = -100
            shifted_doc = seg_doc + next_doc_id
            next_doc_id = int(shifted_doc.max().item()) + 1 if len(shifted_doc) > 0 else next_doc_id
            buf_inps.append(seg_inp)
            buf_tgts.append(seg_tgt)
            buf_docs.append(shifted_doc)
            buf_len += len(seg_inp)

        if self._pack_carry is not None:
            c_inp, c_tgt, c_doc = _unpack_carry(self._pack_carry)
            self._pack_carry = None
            _append_segment(c_inp, c_tgt, c_doc, is_first=True)

        for inp, tgt, doc_ids in raw_iter:
            seq_len = len(inp)
            if buf_len > 0 and buf_len + seq_len > self.max_seq_len:
                self._pack_carry = (inp, tgt, doc_ids)
                self.total_packed_sequences_yielded += 1
                yield torch.cat(buf_inps, dim=0), torch.cat(buf_tgts, dim=0), torch.cat(buf_docs, dim=0)
                buf_inps = []
                buf_tgts = []
                buf_docs = []
                buf_len = 0
                next_doc_id = 0
                if self._pack_carry is not None:
                    c_inp, c_tgt, c_doc = _unpack_carry(self._pack_carry)
                    self._pack_carry = None
                    _append_segment(c_inp, c_tgt, c_doc, is_first=True)
            else:
                _append_segment(inp, tgt, doc_ids, is_first=(buf_len == 0))
                if buf_len >= self.max_seq_len:
                    self.total_packed_sequences_yielded += 1
                    yield (
                        torch.cat(buf_inps, dim=0)[: self.max_seq_len],
                        torch.cat(buf_tgts, dim=0)[: self.max_seq_len],
                        torch.cat(buf_docs, dim=0)[: self.max_seq_len],
                    )
                    buf_inps = []
                    buf_tgts = []
                    buf_docs = []
                    buf_len = 0
                    next_doc_id = 0

        if buf_len > 0:
            self.total_packed_sequences_yielded += 1
            yield torch.cat(buf_inps, dim=0), torch.cat(buf_tgts, dim=0), torch.cat(buf_docs, dim=0)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Backward-compatible iterator yielding (input_ids, target_ids).
        Stores the matching `doc_ids` tensor on `self.last_doc_ids`.
        """
        for inp, tgt, doc_ids in self.iter_packed_with_doc_ids():
            self.last_doc_ids = doc_ids
            yield inp, tgt

    # -----------------------------------------------------------------
    # Checkpoint State Serialization (O(1) Continuous Resumption)
    # -----------------------------------------------------------------
    def get_state(self) -> Dict[str, Any]:
        """Serializes exact pipeline cursors, pack carry, progress, and RNG state for O(1) resumption."""
        pack_carry_ser = None
        if self._pack_carry is not None:
            pack_carry_ser = tuple(t.cpu() for t in self._pack_carry)
        return {
            "total_sequences_yielded": self.total_sequences_yielded,
            "total_packed_sequences_yielded": self.total_packed_sequences_yielded,
            "synthetic_tokens_yielded": self.synthetic_tokens_yielded,
            "total_tokens_yielded": self.total_tokens_yielded,
            "total_dropped_sequences": self.total_dropped_sequences,
            "total_decontaminated_sequences": self.total_decontaminated_sequences,
            "corpus_seq_counts": dict(self.corpus_seq_counts),
            "corpus_non_pad_tokens": dict(self.corpus_non_pad_tokens),
            "corpus_sup_tokens": dict(self.corpus_sup_tokens),
            "corpus_epochs": dict(self.corpus_epochs),
            "corpus_cursors": {k: dict(v) for k, v in self.corpus_cursors.items()},
            "pack_carry": pack_carry_ser,
            "rr_corpus_idx": self._rr_corpus_idx,
            "rr_sub_idx": self._rr_sub_idx,
            "syn_slot_emitted": self._syn_slot_emitted,
            "exhausted_corpora": sorted(self._exhausted_corpora),
            "random_state": self._rng.getstate(),
            "synthetic_rng_state": self.synthetic_gen.rng.getstate(),
            "tool_rng_state": self.tool_gen._rng.getstate(),
            "torch_rng_state": self._torch_rng.get_state(),
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        """Restores exact pipeline cursors, pack carry, and RNG state."""
        self._has_saved_state = True
        self._saved_synthetic_tokens = state.get("synthetic_tokens_yielded", 0)
        self._saved_total_tokens = state.get("total_tokens_yielded", 0)
        self._saved_rng_state = state.get("random_state")
        self._saved_synthetic_rng_state = state.get("synthetic_rng_state")
        self._saved_tool_rng_state = state.get("tool_rng_state")
        raw_t_state = state.get("torch_rng_state")
        if isinstance(raw_t_state, torch.Tensor):
            raw_t_state = raw_t_state.to(device="cpu", dtype=torch.uint8)
        self._saved_torch_state = raw_t_state
        self.total_sequences_yielded = state.get("total_sequences_yielded", 0)
        self.total_packed_sequences_yielded = state.get("total_packed_sequences_yielded", self.total_sequences_yielded)
        self.total_dropped_sequences = state.get("total_dropped_sequences", 0)
        self.total_decontaminated_sequences = state.get("total_decontaminated_sequences", 0)
        self.corpus_seq_counts = dict(state.get("corpus_seq_counts", {}))
        self.corpus_non_pad_tokens = dict(state.get("corpus_non_pad_tokens", {}))
        self.corpus_sup_tokens = dict(state.get("corpus_sup_tokens", {}))
        self.corpus_epochs = dict(state.get("corpus_epochs", {}))
        self.corpus_cursors = {k: dict(v) for k, v in state.get("corpus_cursors", {}).items()}
        raw_carry = state.get("pack_carry")
        if raw_carry is not None:
            self._pack_carry = tuple(
                t.detach().cpu() if isinstance(t, torch.Tensor) else t
                for t in raw_carry
            )
        else:
            self._pack_carry = None
        self._rr_corpus_idx = int(state.get("rr_corpus_idx", 0))
        self._rr_sub_idx = int(state.get("rr_sub_idx", 0))
        self._syn_slot_emitted = bool(state.get("syn_slot_emitted", False))
        self._exhausted_corpora = set(state.get("exhausted_corpora", []))
