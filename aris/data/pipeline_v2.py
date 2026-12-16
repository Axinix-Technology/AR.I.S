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


def hash_13gram(window: str) -> int:
    """Deterministic 64-bit hash for a normalized 13-word window."""
    words = window.strip().lower().split()
    if len(words) != 13:
        digest = hashlib.blake2b(window.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little", signed=False)
    wh = [zlib.crc32(w.encode("utf-8")) for w in words]
    return _hash_13gram_ints(wh, 0)


def _extract_13gram_hashes_from_text(text: str, out_hashes: Set[int]) -> None:
    words = text.strip().lower().split()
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


def build_or_load_13gram_hashes(
    data_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
) -> Set[int]:
    """
    Loads precomputed 64-bit 13-gram hashes for all `role="held-out"` manifest datasets,
    or computes and caches them once in a writable directory.
    """
    resolved_data_dir = data_dir if data_dir is not None else Path(os.environ.get("ARIS_DATA_DIR", BASE_DIR))
    writable_dir = _pick_writable_cache_dir(cache_dir, resolved_data_dir)
    cache_path = writable_dir / "decontam_13gram_hashes_v2.bin"

    if cache_path.exists() and cache_path.stat().st_size > 0:
        arr = array.array("Q")
        with open(cache_path, "rb") as f:
            arr.frombytes(f.read())
        return set(arr)

    hashes: Set[int] = set()
    for entry in get_manifest_entries(role="held-out"):
        p = resolve_data_path(resolved_data_dir, entry.path)
        if not p.exists():
            continue
        if p.suffix == ".parquet":
            pf = pq.ParquetFile(p)
            for rg_idx in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg_idx)
                for row in tbl.to_pylist():
                    for key in ("question", "answer", "text", "code", "context"):
                        val = row.get(key)
                        if isinstance(val, str) and val:
                            _extract_13gram_hashes_from_text(val, hashes)
                    msgs = row.get("messages")
                    if isinstance(msgs, list):
                        for msg in msgs:
                            if isinstance(msg, dict):
                                content = msg.get("content")
                                if isinstance(content, str) and content:
                                    _extract_13gram_hashes_from_text(content, hashes)
        elif p.suffix == ".jsonl":
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    for key in ("instruction", "context", "response", "question", "answer"):
                        val = row.get(key)
                        if isinstance(val, str) and val:
                            _extract_13gram_hashes_from_text(val, hashes)

    if hashes:
        tmp_cache = cache_path.with_suffix(".bin.tmp")
        arr = array.array("Q", sorted(hashes))
        with open(tmp_cache, "wb") as f:
            arr.tofile(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_cache, cache_path)
    return hashes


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
        self.synthetic_tokens_yielded = 0
        self.total_tokens_yielded = 0

        # Corpus Tracking State
        self.corpus_seq_counts: Dict[str, int] = {"synthetic": 0}
        self.corpus_non_pad_tokens: Dict[str, int] = {"synthetic": 0}
        self.corpus_sup_tokens: Dict[str, int] = {"synthetic": 0}
        self.corpus_epochs: Dict[str, int] = {}
        self.corpus_cursors: Dict[str, Dict[str, int]] = {}
        self.corpus_row_counts: Dict[str, int] = {}
        self.total_sequences_yielded = 0
        self.total_dropped_sequences = 0
        self.total_decontaminated_sequences = 0
        self._has_saved_state = False

        # Resolve special token ID for <|im_end|>
        try:
            self.im_end_id = self.tokenizer.get_token_id("<|im_end|>")
        except (AttributeError, KeyError):
            self.im_end_id = 5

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

    def check_13gram_contamination(self, *texts: str) -> bool:
        """Returns True if any 13-word window across provided texts overlaps with held-out benchmark sets."""
        if not self.decontaminate_13gram or not self.held_out_13grams:
            return False
        for text in texts:
            if not text:
                continue
            words = text.strip().lower().split()
            if len(words) < 13:
                continue
            wh = [zlib.crc32(w.encode("utf-8")) for w in words]
            for i in range(len(wh) - 12):
                if _hash_13gram_ints(wh, i) in self.held_out_13grams:
                    return True
        return False

    def _shrink_context_and_tokenize(
        self,
        raw_prompt: str,
        raw_response: str,
        corpus_type: str = "general",
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Guarantees that:
        1. Response is 100% complete and ends with <|im_end|>.
        2. Prompt context is shrunk intelligently if needed.
        3. If prompt+response cannot fit in max_seq_len, the example is safely dropped.
        4. Supervised targets strictly mask prompt with -100.
        """
        asst_text = f"<|im_start|>assistant\n{raw_response}<|im_end|>\n"
        asst_toks = self.tokenizer.encode(asst_text, add_special_tokens=False)

        empty_user_toks = self.tokenizer.encode(
            self.tokenizer.format_chat_message("user", ""),
            add_special_tokens=False,
        )
        min_overhead = len(empty_user_toks) + 4

        if len(asst_toks) + min_overhead > self.max_seq_len:
            self.total_dropped_sequences += 1
            return None

        max_prompt_tok_budget = self.max_seq_len - len(asst_toks)
        curr_prompt = raw_prompt
        user_text = self.tokenizer.format_chat_message("user", curr_prompt)
        user_toks = self.tokenizer.encode(user_text, add_special_tokens=False)

        if len(user_toks) > max_prompt_tok_budget:
            if "Question:" in curr_prompt:
                parts = curr_prompt.split("Question:")
                context_part = parts[0]
                question_part = "Question:" + parts[1]
                q_toks = self.tokenizer.encode(question_part, add_special_tokens=False)
                remaining_ctx_budget = max(0, max_prompt_tok_budget - len(q_toks) - len(empty_user_toks) - 2)
                shrunk_context = context_part[-int(remaining_ctx_budget * 3.5) :]
                curr_prompt = f"{shrunk_context}\n{question_part}".strip()
            else:
                lines = curr_prompt.splitlines()
                while len(lines) > 1 and len(user_toks) > max_prompt_tok_budget:
                    lines.pop(0)
                    curr_prompt = "\n".join(lines)
                    user_text = self.tokenizer.format_chat_message("user", curr_prompt)
                    user_toks = self.tokenizer.encode(user_text, add_special_tokens=False)

            user_text = self.tokenizer.format_chat_message("user", curr_prompt)
            user_toks = self.tokenizer.encode(user_text, add_special_tokens=False)

            if len(user_toks) > max_prompt_tok_budget:
                user_toks = user_toks[-max_prompt_tok_budget:]

        full_seq = user_toks + asst_toks
        if len(full_seq) > self.max_seq_len:
            self.total_dropped_sequences += 1
            return None

        if self.im_end_id not in asst_toks:
            self.total_dropped_sequences += 1
            return None

        if self.pretrain_mode:
            targets = list(full_seq)
        else:
            targets = [-100] * len(user_toks) + list(asst_toks)
        if len(asst_toks) == 0:
            self.total_dropped_sequences += 1
            return None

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

    # -----------------------------------------------------------------
    # Manifest-Driven Corpus Iterators
    # -----------------------------------------------------------------
    def _iter_gsm8k(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        files = self.corpus_files.get("gsm8k", [])
        for r, cur in self._iter_parquet_rows("gsm8k", files):
            q = (r.get("question") or "").strip()
            a = (r.get("answer") or "").strip()
            if not q or not a:
                continue
            if self.check_13gram_contamination(q, a):
                self.total_decontaminated_sequences += 1
                continue
            clean_a = re.sub(r"<<.*?>>", "", a).strip()
            sample = self._shrink_context_and_tokenize(q, clean_a, "gsm8k")
            if sample:
                cur["draws"] += 1
                yield sample

    def _iter_mbpp(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        files = self.corpus_files.get("mbpp", [])
        for r, cur in self._iter_parquet_rows("mbpp", files):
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
        for r, cur in self._iter_parquet_rows("hotpotqa", files):
            q = (r.get("question") or "").strip()
            ans = (r.get("answer") or "").strip()
            ctx = r.get("context", {})
            supp = r.get("supporting_facts", {})
            if not q or not ans:
                continue
            if self.check_13gram_contamination(q, ans):
                self.total_decontaminated_sequences += 1
                continue

            title_map: Dict[str, List[str]] = {}
            if isinstance(ctx, dict):
                for t, sents in zip(ctx.get("title", []), ctx.get("sentences", [])):
                    title_map[t] = sents

            # Include supporting paragraphs AND sampled distractor paragraphs to prevent oracle shortcuts
            supp_titles: List[str] = []
            seen_supp: Set[str] = set()
            if isinstance(supp, dict):
                for t in supp.get("title", []):
                    if t not in seen_supp and t in title_map:
                        supp_titles.append(t)
                        seen_supp.add(t)
                    if len(supp_titles) >= 3:
                        break

            distractor_titles = [t for t in title_map.keys() if t not in seen_supp]
            rng = random.Random(f"{self.seed}:hotpot:{cur['epoch']}:{cur['file_idx']}:{cur['rg_idx']}:{cur['row_idx']}")
            rng.shuffle(distractor_titles)
            selected_titles = supp_titles + distractor_titles[:2]
            rng.shuffle(selected_titles)

            ctx_parts = [f"[{t}] " + " ".join(title_map[t][:2]) for t in selected_titles]
            ctx_str = "\n".join(ctx_parts)
            p = f"Background Information:\n{ctx_str}\nQuestion: {q}"
            sample = self._shrink_context_and_tokenize(p, ans, "hotpotqa")
            if sample:
                cur["draws"] += 1
                yield sample

    def _iter_squad(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        files = self.corpus_files.get("squad", [])
        for r, cur in self._iter_parquet_rows("squad", files):
            q = (r.get("question") or "").strip()
            ctx = (r.get("context") or "").strip()
            ans_list = r.get("answers", {}).get("text", [])
            ans = ans_list[0].strip() if ans_list else ""
            if not q or not ans:
                continue
            if self.check_13gram_contamination(q, ctx, ans):
                self.total_decontaminated_sequences += 1
                continue
            p = f"Context:\n{ctx}\n\nQuestion: {q}" if ctx else f"Question: {q}"
            sample = self._shrink_context_and_tokenize(p, ans, "squad")
            if sample:
                cur["draws"] += 1
                yield sample

    def _iter_dolly(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        files = self.corpus_files.get("dolly", [])
        if not files:
            return
        cap = self.epoch_caps.get("dolly")
        cur = self._get_cursor("dolly", {"file_idx": 0, "row_idx": 0, "epoch": 1, "draws": 0})

        while cap is None or cur["epoch"] <= cap:
            self.corpus_epochs["dolly"] = cur["epoch"]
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
                    if self.check_13gram_contamination(inst, resp):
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

    def _iter_multiturn_parquet(
        self,
        corpus: str,
        files: List[Path],
        apply_hash_carveout: bool,
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        for row, cur in self._iter_parquet_rows(corpus, files, columns=["messages"]):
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
        Extracts *-train.conllu files once into a writable cache directory so resumes
        never re-decompress the 550 MB .tar.gz archive from byte 0.
        """
        cache_root = _pick_writable_cache_dir(BASE_DIR / "models", self.data_dir) / "ud_train_cache"
        done_marker = cache_root / ".ud_extracted"
        if done_marker.exists():
            cached = sorted(cache_root.glob("*-train.conllu"))
            if cached:
                return cached

        cache_root.mkdir(parents=True, exist_ok=True)
        extracted: List[Path] = []
        with tarfile.open(archive_path, "r:gz") as tar:
            for idx, m in enumerate(tar.getmembers()):
                if m.isfile() and m.name.endswith("-train.conllu"):
                    f = tar.extractfile(m)
                    if not f:
                        continue
                    safe_name = f"{idx:04d}_{Path(m.name).name}"
                    dest = cache_root / safe_name
                    tmp_dest = dest.with_name(f"{safe_name}.tmp")
                    with open(tmp_dest, "wb") as out:
                        out.write(f.read())
                    os.replace(tmp_dest, dest)
                    extracted.append(dest)
        done_marker.write_text(str(len(extracted)), encoding="utf-8")
        return sorted(extracted)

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

    # -----------------------------------------------------------------
    # Interleaved Stream with Budget-Paced Epoch Caps & O(1) Resume
    # -----------------------------------------------------------------
    def _apply_saved_resume_state(self) -> None:
        """Restores exact token metrics and RNG states from checkpoint upon resuming."""
        if hasattr(self, "_saved_synthetic_tokens"):
            self.synthetic_tokens_yielded = self._saved_synthetic_tokens
        if hasattr(self, "_saved_total_tokens"):
            self.total_tokens_yielded = self._saved_total_tokens
        if hasattr(self, "_saved_rng_state") and self._saved_rng_state is not None:
            try:
                random.setstate(self._saved_rng_state)
            except Exception:
                pass
        if hasattr(self, "_saved_synthetic_rng_state") and self._saved_synthetic_rng_state is not None:
            try:
                self.synthetic_gen.rng.setstate(self._saved_synthetic_rng_state)
            except Exception:
                pass
        if hasattr(self, "_saved_torch_state") and self._saved_torch_state is not None:
            try:
                t_state = self._saved_torch_state
                if isinstance(t_state, torch.Tensor):
                    t_state = t_state.to(device="cpu", dtype=torch.uint8)
                torch.set_rng_state(t_state)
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
        draws = self.corpus_cursors.get(corpus, {}).get("draws", 0)
        if draws >= max_draws:
            return True
        progress = min(1.0, self.total_sequences_yielded / max(1, self.total_target_sequences))
        expected_draws = max(1.0, max_draws * progress)
        return draws > expected_draws

    def _iter_raw_sequences(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        if self._has_saved_state:
            self._apply_saved_resume_state()
        else:
            random.seed(self.seed)
            torch.manual_seed(self.seed)
            self.synthetic_gen = SyntheticStreamGenerator(seed=self.seed + 1337)
            self.synthetic_tokens_yielded = 0
            self.total_tokens_yielded = 0

        iter_map = {
            "squad": (self._iter_squad(), 2),
            "dolly": (self._iter_dolly(), 2),
            "smoltalk": (self._iter_smoltalk(), 2),
            "ultrachat": (self._iter_ultrachat(), 2),
            "hotpotqa": (self._iter_hotpotqa(), 1),
            "gsm8k": (self._iter_gsm8k(), 2),
            "mbpp": (self._iter_mbpp(), 2),
            "ud": (self._iter_ud(), 1),
        }
        exhausted: Set[str] = set()
        bypass_pacing = False

        while len(exhausted) < len(iter_map):
            active_yields = 0
            for corpus, (it, count) in iter_map.items():
                if corpus in exhausted:
                    continue
                if not bypass_pacing and self._should_pace_defer(corpus):
                    continue
                for _ in range(count):
                    if not bypass_pacing and self._should_pace_defer(corpus):
                        break
                    if (
                        self.total_tokens_yielded >= 3000
                        and (self.synthetic_tokens_yielded / self.total_tokens_yielded) < self.synthetic_rate
                    ):
                        p_inps, p_tgts = self.synthetic_gen.pack_synthetic_sequence(
                            self.tokenizer, self.max_seq_len, pretrain_mode=self.pretrain_mode
                        )
                        if p_inps:
                            s_inp = torch.tensor(p_inps, dtype=torch.long)
                            s_tgt = torch.tensor(p_tgts, dtype=torch.long)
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
                            yield s_inp, s_tgt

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
                        yield inp, tgt
                    except StopIteration:
                        exhausted.add(corpus)
                        break

            bypass_pacing = False
            if active_yields == 0:
                uncapped_left = [c for c in iter_map if c not in exhausted and c not in self.epoch_caps]
                if uncapped_left:
                    break
                # Only capped corpora remain: allow them to drain up to their epoch_cap
                remaining_capped = [
                    c for c in iter_map
                    if c not in exhausted
                    and self.corpus_cursors.get(c, {}).get("draws", 0)
                    < self.epoch_caps.get(c, 0) * self.corpus_row_counts.get(c, 0)
                ]
                if not remaining_capped:
                    break
                bypass_pacing = True

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Yields sequences up to `max_seq_len`. When `pack_sequences=True`, concatenates
        multiple short real-corpus sequences into dense `max_seq_len` blocks to eliminate
        ~75-85% <|pad|> compute waste while preserving O(1) cursor & carry resumption.
        """
        raw_iter = self._iter_raw_sequences()
        if not self.pack_sequences:
            yield from raw_iter
            return

        buf_inps: List[torch.Tensor] = []
        buf_tgts: List[torch.Tensor] = []
        buf_len = 0

        if self._pack_carry is not None:
            c_inp, c_tgt = self._pack_carry
            self._pack_carry = None
            buf_inps.append(c_inp)
            buf_tgts.append(c_tgt)
            buf_len = len(c_inp)

        for inp, tgt in raw_iter:
            seq_len = len(inp)
            if buf_len > 0 and buf_len + seq_len > self.max_seq_len:
                self._pack_carry = (inp, tgt)
                yield torch.cat(buf_inps, dim=0), torch.cat(buf_tgts, dim=0)
                buf_inps = []
                buf_tgts = []
                buf_len = 0
                if self._pack_carry is not None:
                    c_inp, c_tgt = self._pack_carry
                    self._pack_carry = None
                    buf_inps.append(c_inp)
                    buf_tgts.append(c_tgt)
                    buf_len = len(c_inp)
            else:
                buf_inps.append(inp)
                buf_tgts.append(tgt)
                buf_len += seq_len
                if buf_len >= self.max_seq_len:
                    yield torch.cat(buf_inps, dim=0)[: self.max_seq_len], torch.cat(buf_tgts, dim=0)[: self.max_seq_len]
                    buf_inps = []
                    buf_tgts = []
                    buf_len = 0

        if buf_len > 0:
            yield torch.cat(buf_inps, dim=0), torch.cat(buf_tgts, dim=0)

    # -----------------------------------------------------------------
    # Checkpoint State Serialization (O(1) Continuous Resumption)
    # -----------------------------------------------------------------
    def get_state(self) -> Dict[str, Any]:
        """Serializes exact pipeline cursors, pack carry, progress, and RNG state for O(1) resumption."""
        pack_carry_ser = None
        if self._pack_carry is not None:
            pack_carry_ser = (self._pack_carry[0].cpu(), self._pack_carry[1].cpu())
        return {
            "total_sequences_yielded": self.total_sequences_yielded,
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
            "random_state": random.getstate(),
            "synthetic_rng_state": self.synthetic_gen.rng.getstate(),
            "torch_rng_state": torch.get_rng_state(),
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        """Restores exact pipeline cursors, pack carry, and RNG state."""
        self._has_saved_state = True
        self._saved_synthetic_tokens = state.get("synthetic_tokens_yielded", 0)
        self._saved_total_tokens = state.get("total_tokens_yielded", 0)
        self._saved_rng_state = state.get("random_state")
        self._saved_synthetic_rng_state = state.get("synthetic_rng_state")
        raw_t_state = state.get("torch_rng_state")
        if isinstance(raw_t_state, torch.Tensor):
            raw_t_state = raw_t_state.to(device="cpu", dtype=torch.uint8)
        self._saved_torch_state = raw_t_state
        self.total_sequences_yielded = state.get("total_sequences_yielded", 0)
        self.total_dropped_sequences = state.get("total_dropped_sequences", 0)
        self.total_decontaminated_sequences = state.get("total_decontaminated_sequences", 0)
        self.corpus_seq_counts = dict(state.get("corpus_seq_counts", {}))
        self.corpus_non_pad_tokens = dict(state.get("corpus_non_pad_tokens", {}))
        self.corpus_sup_tokens = dict(state.get("corpus_sup_tokens", {}))
        self.corpus_epochs = dict(state.get("corpus_epochs", {}))
        self.corpus_cursors = {k: dict(v) for k, v in state.get("corpus_cursors", {}).items()}
        self._pack_carry = state.get("pack_carry")
