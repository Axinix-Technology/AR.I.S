"""
AR.I.S — Autonomous Cognitive Deliberation Engine (2026 Production Grade)
Orchestrates internal multi-hop reasoning, self-directed Graph RAG memory retrieval,
vectorized KV-Cache inference, and continuous memory consolidation.
"""

from __future__ import annotations
import ast
import decimal
from decimal import Decimal
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import unicodedata
import wave
import zlib
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import torch
import torch.nn.functional as F

from ..config import BASE_DIR
from ..models.aris_lm import ArisLM
from ..tokenizer.bpe_tokenizer import ArisTokenizer
from ..inference.generation import ArisInferenceEngine
from ..memory.retriever import HybridGraphRetriever
from ..memory.schema import EntityNode, RelationEdge
from .governance import EpistemicGovernor


class AutonomousDeliberationEngine:
    """
    Autonomous Cognitive Deliberation Engine:
    Decodes internally before responding, consults its own Graph RAG memory,
    and consolidates learned knowledge continuously under Epistemic Governance.
    """

    def __init__(
        self,
        model: ArisLM,
        tokenizer: ArisTokenizer,
        retriever: HybridGraphRetriever,
        governor: Optional[EpistemicGovernor] = None,
        device: Optional[torch.device] = None,
        tool_workspace_root: Optional[Path] = None,
    ):
        if retriever is None:
            raise ValueError("retriever must not be None")
        self.model = model
        self.tokenizer = tokenizer
        self.tool_workspace_root = Path(tool_workspace_root).resolve() if tool_workspace_root is not None else BASE_DIR.resolve()
        self.retriever = retriever
        if governor is not None:
            if governor.graph_store is None:
                governor.graph_store = retriever.graph_store
            self.governor = governor
        else:
            self.governor = EpistemicGovernor(graph_store=retriever.graph_store)

        if device is not None:
            self.device = device
        else:
            try:
                self.device = next(model.parameters()).device
            except (StopIteration, AttributeError):
                self.device = torch.device("cpu")

    @staticmethod
    def _extract_unicode_concept_spans(text: str) -> List[Tuple[str, int, int]]:
        """
        Extracts whole Unicode lexical concepts along with their exact character spans
        `(concept_text, start_char, end_char)` so neural token surprisals align cleanly.
        """
        spans: List[Tuple[str, int, int]] = []
        buf: List[str] = []
        start_idx = 0
        n = len(text)
        for i, ch in enumerate(text):
            cat = unicodedata.category(ch)
            is_word_char = cat[0] in ("L", "N", "M") or ch == "_"
            is_internal_hyphen = (
                ch == "-"
                and bool(buf)
                and i + 1 < n
                and unicodedata.category(text[i + 1])[0] in ("L", "N", "M")
            )
            if is_word_char or is_internal_hyphen:
                if not buf:
                    start_idx = i
                buf.append(ch)
            elif buf:
                spans.append(("".join(buf), start_idx, i))
                buf.clear()
        if buf:
            spans.append(("".join(buf), start_idx, n))
        return spans

    @classmethod
    def _extract_unicode_concepts(cls, text: str) -> List[str]:
        """Extracts whole Unicode lexical concepts (letters, numbers, combining marks, and internal hyphens)."""
        return [c for c, _, _ in cls._extract_unicode_concept_spans(text)]

    def _compute_concept_salience_map(
        self,
        text: str,
        concept_spans: List[Tuple[str, int, int]],
    ) -> Dict[str, float]:
        """
        Computes a continuous information-theoretic salience score for each concept span directly
        from the learned BPE subword merge hierarchy and ArisLM's contextual neural surprisal
        (zero hardcoded stopword lists, zero character-length guards):
          1. Subword Information Prior: BPE merges tokens in strict order of corpus frequency.
             High-frequency closed-class function words collapse into 1 early-merge token near the
             byte-alphabet floor, whereas open-class entities/concepts carry higher Zipfian merge
             rank or decompose across multiple compositional subwords.
          2. Contextual Neural Surprisal: When `self.model` is an `ArisLM`, a single no-grad forward
             pass measures `-log P(t_i | t_<i) / ln(V)` over each concept's token span, depressing
             contextually predictable function tokens even further as the model trains.
        """
        if self.tokenizer is None or not concept_spans:
            return {}

        vocab_size = max(2, int(self.tokenizer.vocab_size))
        num_special = len(self.tokenizer.registered_special_tokens)
        byte_ceiling = num_special + 256
        merge_capacity = max(1, vocab_size - byte_ceiling)
        rank_denom = math.log(merge_capacity + 2.0)
        space_ids = set(self.tokenizer.encode(" ", add_special_tokens=False))

        # Optional contextual neural surprisal per token across the utterance
        tok_ids: List[int] = []
        tok_offsets: List[Tuple[int, int]] = []
        tok_surprisals: Optional[List[float]] = None
        if hasattr(self.tokenizer, "encode_with_offsets"):
            tok_ids, tok_offsets = self.tokenizer.encode_with_offsets(text)

        if (
            tok_ids
            and self.model is not None
            and hasattr(self.model, "config")
            and callable(self.model)
        ):
            max_seq = int(getattr(self.model.config, "max_seq_len", 384))
            eval_ids = tok_ids[:max_seq]
            if len(eval_ids) >= 2:
                was_training = getattr(self.model, "training", False)
                self.model.eval()
                try:
                    with torch.no_grad():
                        inp = torch.tensor([eval_ids], dtype=torch.long, device=self.device)
                        out = self.model(inp)
                        logits = out[0] if isinstance(out, tuple) else out
                        nll = F.cross_entropy(
                            logits[0, :-1, :],
                            inp[0, 1:],
                            reduction="none",
                        )
                        norm_denom = max(1e-6, math.log(vocab_size))
                        # Token 0 has no left context inside `eval_ids`; give it unit normalized entropy
                        tok_surprisals = [1.0] + [float(v.item()) / norm_denom for v in nll]
                except Exception:
                    tok_surprisals = None
                finally:
                    if was_training:
                        self.model.train()

        salience_by_norm: Dict[str, float] = {}
        for concept, c_start, c_end in concept_spans:
            c_norm = concept.strip().lower()
            if not c_norm:
                continue

            # Canonical subword information content across casing/spacing forms so sentence-initial
            # capitalization ('What', 'The') cannot artificially inflate a closed-class word.
            bpe_best: Optional[float] = None
            for variant in (" " + concept, " " + c_norm, concept):
                v_ids = [t for t in self.tokenizer.encode(variant, add_special_tokens=False) if t not in space_ids]
                if not v_ids:
                    continue
                rank_info = sum(
                    1.0 if t < byte_ceiling else math.log(t - byte_ceiling + 2.0) / rank_denom
                    for t in v_ids
                )
                comp_score = rank_info + 0.35 * max(0, len(v_ids) - 1)
                bpe_best = comp_score if bpe_best is None else min(bpe_best, comp_score)

            bpe_score = bpe_best if bpe_best is not None else 0.0

            if tok_surprisals is not None:
                span_vals = [
                    tok_surprisals[idx]
                    for idx, (t_s, t_e) in enumerate(tok_offsets[: len(tok_surprisals)])
                    if t_e > c_start and t_s < c_end and tok_ids[idx] not in space_ids
                ]
                if span_vals:
                    neural_score = sum(span_vals)
                    # Blend neural surprisal bounded above by 1.25x BPE prior so flat untrained logits
                    # cannot lift low-information closed-class tokens above the admission gate.
                    blended = 0.75 * bpe_score + 0.25 * min(neural_score, bpe_score * 1.25)
                else:
                    blended = bpe_score
            else:
                blended = bpe_score

            prev = salience_by_norm.get(c_norm)
            salience_by_norm[c_norm] = blended if prev is None else max(prev, blended)

        return salience_by_norm

    @staticmethod
    def _safe_eval_arithmetic(expr: str) -> str:
        """
        Evaluates real-valued arithmetic expressions safely via AST + pure Decimal
        (exact precision above 2^53, rejects complex numbers, infinities, malformed commas,
        and nested exponent bombs).
        """
        if not isinstance(expr, str) or not expr.strip():
            raise ValueError("Empty arithmetic expression")

        # Reject invalid comma usage (including commas inside fractional parts like '1.2,345' or '1,234.567,890')
        raw = expr.strip()
        if "," in raw:
            for match in re.finditer(r"\d[\d.,]*", raw):
                tok = match.group(0)
                if "," in tok:
                    if "." in tok:
                        int_part, frac_part = tok.split(".", 1)
                        if "," in frac_part or not re.fullmatch(r"\d{1,3}(?:,\d{3})+", int_part):
                            raise ValueError(f"Malformed numeric comma grouping: {tok!r}")
                    elif not re.fullmatch(r"\d{1,3}(?:,\d{3})+", tok):
                        raise ValueError(f"Malformed numeric comma grouping: {tok!r}")
            while re.search(r"(\d),(\d{3})(?!\d)", raw):
                raw = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", raw)
            if "," in raw:
                raise ValueError(f"Unexpected comma in expression: {expr!r}")

        allowed_bin = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.FloorDiv: operator.floordiv,
            ast.Mod: operator.mod,
        }
        allowed_unary = {
            ast.UAdd: operator.pos,
            ast.USub: operator.neg,
        }

        def _eval_node(node: ast.AST) -> Decimal:
            if isinstance(node, ast.Expression):
                return _eval_node(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                if isinstance(node.value, float) and not math.isfinite(node.value):
                    raise ValueError("Non-finite numeric literal")
                return Decimal(str(node.value))
            if isinstance(node, ast.UnaryOp) and type(node.op) in allowed_unary:
                return allowed_unary[type(node.op)](_eval_node(node.operand))
            if isinstance(node, ast.BinOp):
                if isinstance(node.op, ast.Pow):
                    left = _eval_node(node.left)
                    right = _eval_node(node.right)
                    if abs(right) > Decimal("100"):
                        raise ValueError("Exponent exceeds safe limit")
                    if left < 0 and right != right.to_integral_value():
                        raise ValueError("Complex result not supported for negative base with fractional exponent")
                    # Guard nested exponent bombs like (10**100)**100
                    if left != 0:
                        est_log10 = float(abs(right)) * math.log10(max(1e-300, abs(float(left)))) if abs(left) < Decimal("1e300") else 1e9
                        if est_log10 > 300:
                            raise ValueError("Result magnitude exceeds safe limit")
                    if right == right.to_integral_value():
                        res = left ** int(right)
                    else:
                        f_res = float(left) ** float(right)
                        if not math.isfinite(f_res):
                            raise ValueError("Non-finite power result")
                        res = Decimal(str(f_res))
                    if not res.is_finite() or abs(res) > Decimal("1e300"):
                        raise ValueError("Result magnitude exceeds safe limit")
                    return res
                if type(node.op) in allowed_bin:
                    left = _eval_node(node.left)
                    right = _eval_node(node.right)
                    res = allowed_bin[type(node.op)](left, right)
                    if not res.is_finite() or abs(res) > Decimal("1e300"):
                        raise ValueError("Non-finite or overflowing arithmetic result")
                    return res
            raise ValueError(f"Unsupported expression node: {type(node).__name__}")

        tree = ast.parse(raw, mode="eval")
        with decimal.localcontext() as ctx:
            ctx.prec = 310
            val = _eval_node(tree)
            if not val.is_finite():
                raise ValueError("Non-finite arithmetic result")
            if val.is_zero():
                return "0"
            if val == val.to_integral_value() and abs(val) < Decimal("1e300"):
                return format(val.quantize(Decimal("1")), "f")
            normalized = val.normalize()
            return format(normalized, "f") if abs(val) < Decimal("1e18") and abs(val) >= Decimal("1e-6") else str(normalized)

    def _resolve_workspace_path(self, raw_path: str) -> Path:
        """Resolves a relative or absolute path strictly inside `self.tool_workspace_root`."""
        cleaned = raw_path.strip().strip('"').strip("'")
        if not cleaned:
            raise ValueError("Empty file path")
        cand = Path(cleaned)
        resolved = (self.tool_workspace_root / cand).resolve() if not cand.is_absolute() else cand.resolve()
        try:
            resolved.relative_to(self.tool_workspace_root)
        except ValueError as exc:
            raise PermissionError(f"Path '{cleaned}' escapes workspace root '{self.tool_workspace_root}'") from exc
        return resolved

    @staticmethod
    def _inspect_image_file(target: Path) -> str:
        data = target.read_bytes()
        size_bytes = len(data)
        if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 26:
            width, height, bit_depth, color_type = struct.unpack(">IIBB", data[16:26])
            channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type, 0)
            return (
                f"IMAGE_INFO format=PNG width={width} height={height} "
                f"bit_depth={bit_depth} channels={channels} size_bytes={size_bytes}"
            )
        if data.startswith(b"BM") and len(data) >= 30:
            width, height = struct.unpack("<ii", data[18:26])
            bpp = struct.unpack("<H", data[28:30])[0]
            return f"IMAGE_INFO format=BMP width={abs(width)} height={abs(height)} bpp={bpp} size_bytes={size_bytes}"
        if data.startswith(b"\xff\xd8") and len(data) >= 4:
            idx = 2
            while idx + 4 < len(data):
                if data[idx] != 0xFF:
                    break
                marker = data[idx + 1]
                if marker in (0xC0, 0xC1, 0xC2) and idx + 9 < len(data):
                    precision, height, width, channels = struct.unpack(">BHHB", data[idx + 4 : idx + 10])
                    return (
                        f"IMAGE_INFO format=JPEG width={width} height={height} "
                        f"bit_depth={precision} channels={channels} size_bytes={size_bytes}"
                    )
                if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                    idx += 2
                else:
                    seg_len = struct.unpack(">H", data[idx + 2 : idx + 4])[0]
                    if seg_len < 2:
                        break
                    idx += 2 + seg_len
            return f"ERROR: Unsupported or corrupted image format ({target.name})"
        return f"ERROR: Unsupported or corrupted image format ({target.name})"

    @staticmethod
    def _write_procedural_png(target: Path, prompt: str, width: int = 128, height: int = 128) -> int:
        seed = int.from_bytes(hashlib.sha256(prompt.encode("utf-8")).digest()[:4], "little")
        r0, g0, b0 = (seed & 0xFF), ((seed >> 8) & 0xFF), ((seed >> 16) & 0xFF)
        xs = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
        ys = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
        r = ((xs.astype(np.int32) + r0) % 256).astype(np.uint8)
        g = ((ys.astype(np.int32) + g0) % 256).astype(np.uint8)
        b = (((xs.astype(np.int32) ^ ys.astype(np.int32)) + b0) % 256).astype(np.uint8)
        rgb = np.stack([np.broadcast_to(r, (height, width)), np.broadcast_to(g, (height, width)), b], axis=-1)
        raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(height))
        compressed = zlib.compress(raw_rows, level=6)

        def _chunk(tag: bytes, payload: bytes) -> bytes:
            return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        png_bytes = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", compressed) + _chunk(b"IEND", b"")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(png_bytes)
        return len(png_bytes)

    @staticmethod
    def _inspect_wav_file(target: Path) -> str:
        if target.stat().st_size < 44:
            return f"ERROR: Unsupported or corrupted WAV file ({target.name})"
        try:
            with wave.open(str(target), "rb") as wf:
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                sr = wf.getframerate()
                nf = wf.getnframes()
                raw = wf.readframes(min(nf, sr * 10))
        except (EOFError, wave.Error) as exc:
            return f"ERROR: Unsupported or corrupted WAV file ({target.name}): {exc}"
        dur = (nf / float(sr)) if sr > 0 else 0.0
        if sw == 2 and raw:
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(samples ** 2)))
            peak = float(np.max(np.abs(samples)))
            return (
                f"AUDIO_INFO format=WAV channels={ch} sample_rate={sr} "
                f"duration_sec={dur:.2f} rms={rms:.4f} peak={peak:.4f}"
            )
        return f"AUDIO_INFO format=WAV channels={ch} sample_rate={sr} sample_width={sw} duration_sec={dur:.2f}"

    @staticmethod
    def _write_procedural_wav(target: Path, text: str, sample_rate: int = 16000) -> Tuple[int, float]:
        dur = max(0.3, min(3.0, 0.12 * max(1, len(text.split()))))
        n = int(sample_rate * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        base_hz = 220.0 + (sum(ord(c) for c in text) % 240)
        sig = 0.25 * np.sin(2.0 * math.pi * base_hz * t)
        pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
        target.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(target), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
        return target.stat().st_size, dur

    def _execute_tool_call(self, raw_call: str, user_confirmed: bool = False) -> Tuple[str, str]:
        """
        Executes a brain-emitted `<|tool_call|>` action inside a strict sandbox.
        Python never selects tools; the Brain chooses and emits `<|tool_call|>tool: arg`.
        Supported actions:
          - `calc: <expression>`
          - `memory_search: <query>`
          - `file_open: <path>`
          - `file_read: <path>` or `file_read: <path> | <start>-<end>`
          - `file_write: <path> | <content>` (requires Tier 0 confirmation)
          - `cmd: <command>` (requires Tier 0 confirmation)
          - `powershell: <command>` (requires Tier 0 confirmation)
          - `browser_search: <query>`
        Returns (tool_name, tool_result_text).
        """
        call = raw_call.strip()
        if ":" not in call:
            return "unknown", f"ERROR: Invalid tool call syntax: {call!r}"
        name, arg = call.split(":", 1)
        tool_name = name.strip().lower()
        arg = arg.strip()

        if tool_name == "calc":
            perm = self.governor.check_action_permission("inference", {"tool": "calc"})
            if not perm.get("allowed", False):
                return "calc", "ERROR: Calculator action denied by governor"
            try:
                return "calc", self._safe_eval_arithmetic(arg)
            except Exception as exc:
                return "calc", f"ERROR: {exc}"

        if tool_name == "memory_search":
            perm = self.governor.check_action_permission("memory_read", {"tool": "memory_search"})
            if not perm.get("allowed", False):
                return "memory_search", "ERROR: Memory read denied by governor"
            ctx = self.retriever.build_context_narrative(arg, top_k=3)
            return "memory_search", ctx if ctx else "NO_MATCHING_MEMORY"

        if tool_name == "file_open":
            perm = self.governor.check_action_permission("file_read", {"tool": "file_open", "path": arg})
            if not perm.get("allowed", False):
                return "file_open", f"ERROR: {perm.get('reason', 'File open denied by governor')}"
            try:
                target = self._resolve_workspace_path(arg)
                if not target.exists():
                    return "file_open", f"ERROR: File not found: {arg}"
                if target.is_dir():
                    entries = sorted(p.name for p in target.iterdir())[:50]
                    return "file_open", f"DIR_OPEN path={arg} entries={json.dumps(entries)}"
                size_bytes = target.stat().st_size
                with open(target, "r", encoding="utf-8", errors="replace") as f:
                    line_count = sum(1 for _ in f)
                return "file_open", f"FILE_OPEN path={arg} exists=True size_bytes={size_bytes} lines={line_count}"
            except Exception as exc:
                return "file_open", f"ERROR: {exc}"

        if tool_name == "file_read":
            perm = self.governor.check_action_permission("file_read", {"tool": "file_read", "path": arg})
            if not perm.get("allowed", False):
                return "file_read", f"ERROR: {perm.get('reason', 'File read denied by governor')}"
            try:
                line_range = None
                path_part = arg
                if "|" in arg:
                    path_part, range_part = arg.split("|", 1)
                    range_part = range_part.strip()
                    if "-" in range_part:
                        s_str, e_str = range_part.split("-", 1)
                        line_range = (max(1, int(s_str.strip())), max(1, int(e_str.strip())))
                target = self._resolve_workspace_path(path_part)
                if not target.is_file():
                    return "file_read", f"ERROR: File not found: {path_part.strip()}"
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                if line_range is not None:
                    start_l, end_l = line_range
                    lines = lines[start_l - 1 : min(end_l, start_l + 199)]
                else:
                    lines = lines[:200]
                content = "\n".join(lines)
                if len(content) > 6000:
                    content = content[:6000] + "\n...[truncated]"
                return "file_read", content if content else "(empty file)"
            except Exception as exc:
                return "file_read", f"ERROR: {exc}"

        if tool_name == "file_write":
            perm = self.governor.check_action_permission(
                "file_write",
                {"tool": "file_write", "user_confirmed": user_confirmed is True},
            )
            if not perm.get("allowed", False):
                return "file_write", f"ERROR: {perm.get('reason', 'File write denied by governor')}"
            try:
                if arg.startswith("{"):
                    payload = json.loads(arg)
                    path_part = str(payload["path"])
                    body = str(payload["content"])
                elif "|" in arg:
                    path_part, body = arg.split("|", 1)
                    body = body.lstrip("\n") if body.startswith("\n") else body.lstrip(" ")
                else:
                    return "file_write", "ERROR: Expected 'file_write: <path> | <content>'"
                target = self._resolve_workspace_path(path_part)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(body, encoding="utf-8")
                return "file_write", f"FILE_WRITTEN path={target.relative_to(self.tool_workspace_root)} bytes={len(body.encode('utf-8'))}"
            except Exception as exc:
                return "file_write", f"ERROR: {exc}"

        if tool_name in ("cmd", "powershell"):
            action_key = "cmd_exec" if tool_name == "cmd" else "powershell_exec"
            perm = self.governor.check_action_permission(
                action_key,
                {"tool": tool_name, "user_confirmed": user_confirmed is True},
            )
            if not perm.get("allowed", False):
                return tool_name, f"ERROR: {perm.get('reason', 'Shell execution denied by governor')}"
            if not arg:
                return tool_name, "ERROR: Empty command"
            try:
                if tool_name == "cmd":
                    shell_cmd = ["cmd.exe", "/c", arg] if os.name == "nt" else ["sh", "-c", arg]
                else:
                    shell_cmd = (
                        ["powershell", "-NoProfile", "-NonInteractive", "-Command", arg]
                        if os.name == "nt"
                        else ["pwsh", "-NoProfile", "-NonInteractive", "-Command", arg]
                    )
                proc = subprocess.run(
                    shell_cmd,
                    cwd=str(self.tool_workspace_root),
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                combined = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
                if len(combined) > 4000:
                    combined = combined[:4000] + "\n...[truncated]"
                return tool_name, f"EXIT={proc.returncode}\n{combined}".strip()
            except Exception as exc:
                return tool_name, f"ERROR: {exc}"

        if tool_name == "browser_search":
            perm = self.governor.check_action_permission(
                "web_search",
                {"tool": "browser_search", "query": arg, "user_confirmed": user_confirmed is True},
            )
            if not perm.get("allowed", False):
                return "browser_search", f"ERROR: {perm.get('reason', 'Browser search denied by governor')}"
            if not arg:
                return "browser_search", "ERROR: Empty search query"
            try:
                import requests

                resp = requests.get(
                    "https://api.duckduckgo.com/",
                    params={"q": arg, "format": "json", "no_html": 1, "skip_disambig": 1},
                    timeout=8,
                )
                resp.raise_for_status()
                data = resp.json()
                snippets: List[str] = []
                if data.get("AbstractText"):
                    snippets.append(f"{data.get('Heading', arg)}: {data['AbstractText']} ({data.get('AbstractURL', '')})")
                for topic in data.get("RelatedTopics", [])[:4]:
                    if isinstance(topic, dict) and topic.get("Text"):
                        snippets.append(topic["Text"])
                return "browser_search", "\n".join(snippets) if snippets else f"NO_RESULTS query={arg}"
            except Exception as exc:
                return "browser_search", f"ERROR: Browser search unavailable: {exc}"

        if tool_name == "image_analyze":
            perm = self.governor.check_action_permission("file_read", {"tool": "image_analyze", "path": arg})
            if not perm.get("allowed", False):
                return "image_analyze", f"ERROR: {perm.get('reason', 'Image analyze denied by governor')}"
            try:
                target = self._resolve_workspace_path(arg)
                if not target.is_file():
                    return "image_analyze", f"ERROR: Image not found: {arg}"
                return "image_analyze", self._inspect_image_file(target)
            except Exception as exc:
                return "image_analyze", f"ERROR: {exc}"

        if tool_name == "image_generate":
            perm = self.governor.check_action_permission(
                "file_write",
                {"tool": "image_generate", "user_confirmed": user_confirmed is True},
            )
            if not perm.get("allowed", False):
                return "image_generate", f"ERROR: {perm.get('reason', 'Image generation denied by governor')}"
            try:
                if "|" not in arg:
                    return "image_generate", "ERROR: Expected 'image_generate: <path> | <prompt>'"
                path_part, prompt_part = arg.split("|", 1)
                if not prompt_part.strip():
                    return "image_generate", "ERROR: Empty image prompt"
                target = self._resolve_workspace_path(path_part)
                n_bytes = self._write_procedural_png(target, prompt_part.strip())
                return "image_generate", f"IMAGE_GENERATED path={target.relative_to(self.tool_workspace_root)} width=128 height=128 bytes={n_bytes}"
            except Exception as exc:
                return "image_generate", f"ERROR: {exc}"

        if tool_name == "audio_analyze":
            perm = self.governor.check_action_permission("file_read", {"tool": "audio_analyze", "path": arg})
            if not perm.get("allowed", False):
                return "audio_analyze", f"ERROR: {perm.get('reason', 'Audio analyze denied by governor')}"
            try:
                target = self._resolve_workspace_path(arg)
                if not target.is_file():
                    return "audio_analyze", f"ERROR: Audio file not found: {arg}"
                return "audio_analyze", self._inspect_wav_file(target)
            except Exception as exc:
                return "audio_analyze", f"ERROR: {exc}"

        if tool_name == "voice_generate":
            perm = self.governor.check_action_permission(
                "file_write",
                {"tool": "voice_generate", "user_confirmed": user_confirmed is True},
            )
            if not perm.get("allowed", False):
                return "voice_generate", f"ERROR: {perm.get('reason', 'Voice generation denied by governor')}"
            try:
                if "|" not in arg:
                    return "voice_generate", "ERROR: Expected 'voice_generate: <path> | <text>'"
                path_part, text_part = arg.split("|", 1)
                if not text_part.strip():
                    return "voice_generate", "ERROR: Empty voice text"
                target = self._resolve_workspace_path(path_part)
                n_bytes, dur = self._write_procedural_wav(target, text_part.strip())
                return "voice_generate", f"AUDIO_GENERATED path={target.relative_to(self.tool_workspace_root)} duration_sec={dur:.2f} bytes={n_bytes}"
            except Exception as exc:
                return "voice_generate", f"ERROR: {exc}"

        return tool_name, f"ERROR: Unknown tool '{tool_name}'"

    def _strip_special_tokens(self, text: str) -> str:
        """Delegates special-token stripping to the trained tokenizer while preserving word separation."""
        if not text:
            return ""
        spaced = text
        if "<|" in spaced:
            for st in self.tokenizer.registered_special_tokens:
                if st in spaced:
                    spaced = spaced.replace(st, " ")
        ids = self.tokenizer.encode(spaced, add_special_tokens=False)
        decoded = self.tokenizer.decode(ids, skip_special_tokens=True)
        return re.sub(r"[ \t]+", " ", decoded).strip()

    def _clean_post_thought_surface(self, text: str) -> str:
        """
        Strips nested `<|thought|>...` blocks, `<|tool_call|>...<|tool_response|>` blocks,
        orphan `<|tool_result|>...<|tool_response|>` spans, and ChatML role headers from
        user-facing text while preserving word boundaries (never gluing adjacent words).
        """
        cleaned = text
        while "<|thought|>" in cleaned:
            before_nested, rest_nested = cleaned.split("<|thought|>", 1)
            if "<|thought_end|>" in rest_nested:
                _, after_nested = rest_nested.split("<|thought_end|>", 1)
                cleaned = before_nested + " " + after_nested
            elif "<|im_end|>" in rest_nested:
                _, after_nested = rest_nested.split("<|im_end|>", 1)
                cleaned = before_nested + " " + after_nested
            else:
                cleaned = before_nested
                break

        # Strip orphan leading `<|tool_result|>...` segment appearing before any `<|tool_call|>`
        while "<|tool_result|>" in cleaned:
            res_idx = cleaned.find("<|tool_result|>")
            call_idx = cleaned.find("<|tool_call|>")
            if call_idx != -1 and call_idx < res_idx:
                break
            before_res = cleaned[:res_idx]
            after_marker = cleaned[res_idx + len("<|tool_result|>") :]
            if "<|tool_response|>" in after_marker:
                _, after_res = after_marker.split("<|tool_response|>", 1)
                cleaned = before_res + " " + after_res
            elif call_idx != -1:
                cleaned = before_res + " " + cleaned[call_idx:]
            else:
                cleaned = before_res
                break

        while "<|tool_call|>" in cleaned:
            before_tool, rest_tool = cleaned.split("<|tool_call|>", 1)
            if "<|tool_response|>" in rest_tool:
                _, after_tool = rest_tool.split("<|tool_response|>", 1)
                cleaned = before_tool + " " + after_tool
            else:
                cleaned = before_tool
                break

        for role_marker in ("<|im_start|>assistant\n", "<|im_start|>assistant", "<|im_start|>user\n", "<|im_start|>user"):
            cleaned = cleaned.replace(role_marker, " ")

        return self._strip_special_tokens(cleaned)

    def _parse_thought_and_response(self, raw_with_tokens: str, raw_response: str) -> Tuple[str, str]:
        if "<|thought|>" not in raw_with_tokens:
            source_text = raw_with_tokens if "<|tool_call|>" in raw_with_tokens else raw_response
            return "", self._clean_post_thought_surface(source_text)

        after_thought = raw_with_tokens.split("<|thought|>", 1)[1]
        # Prefer native `<|thought_end|>` delimiter (V3 ID 7) so thought never collides with eos_id `<|im_end|>`.
        if "<|thought_end|>" in after_thought:
            t_part, post_thought = after_thought.split("<|thought_end|>", 1)
        elif "<|im_end|>" in after_thought:
            t_part, post_thought = after_thought.split("<|im_end|>", 1)
        else:
            # Unclosed thought block: do not leak internal thought as user-facing response
            return self._strip_special_tokens(after_thought), ""

        thought = self._strip_special_tokens(t_part)
        response_text = self._clean_post_thought_surface(post_thought)
        return thought, response_text

    def deliberate(
        self,
        user_input: str,
        history: Optional[List[Dict[str, str]]] = None,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        max_action_steps: int = 4,
        auto_retrieve: bool = True,
        allow_external_tools: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes a bounded cognitive deliberation loop where the Brain itself can emit
        `<|thought|>...<|thought_end|>` and `<|tool_call|>tool: arg<|tool_result|>`,
        receive sandboxed observations inside `<|tool_response|>`, and continue until
        it emits its final answer (`<|im_end|>`) or hits `max_action_steps`.
        """
        if not isinstance(user_input, str) or not user_input.strip():
            return {
                "response": "",
                "thought": "",
                "raw_output": "",
                "memory_context": "",
                "knowledge_gaps": self.governor.analyze_knowledge_gaps(max_gaps=5),
                "tool_trace": [],
            }

        validated_history: List[Dict[str, str]] = []
        if history:
            for idx, msg in enumerate(history):
                if not isinstance(msg, dict) or not isinstance(msg.get("role"), str) or not isinstance(msg.get("content"), str):
                    raise ValueError(f"Invalid history entry at index {idx}: expected dict with 'role' and 'content' strings")
                validated_history.append({"role": msg["role"], "content": msg["content"]})

        # Optional initial Graph RAG retrieval (set auto_retrieve=False for 100% brain-initiated memory_search)
        memory_context = ""
        if auto_retrieve:
            prev_user = next((m["content"] for m in reversed(validated_history) if m["role"] == "user" and m["content"].strip()), "")
            retrieval_query = f"{prev_user} {user_input}".strip() if prev_user else user_input
            memory_context = self.retriever.build_context_narrative(retrieval_query, top_k=3)
        knowledge_gaps = self.governor.analyze_knowledge_gaps(max_gaps=5)

        if max_new_tokens <= 0:
            return {
                "response": "",
                "thought": "",
                "raw_output": "",
                "memory_context": memory_context,
                "knowledge_gaps": knowledge_gaps,
                "tool_trace": [],
            }

        # Construct ChatML prompt using trained user/assistant turns and trim to max_seq_len
        user_turn_content = f"Context:\n{memory_context}\n\n{user_input}" if memory_context else user_input
        current_user_turn = {"role": "user", "content": user_turn_content}

        model_max_seq = max(2, int(getattr(getattr(self.model, "config", None), "max_seq_len", 1024)))
        effective_new_tokens = min(int(max_new_tokens), model_max_seq - 1)
        max_prompt_tokens = max(1, model_max_seq - effective_new_tokens)

        trimmed_history = list(validated_history)
        active_turns = trimmed_history + [current_user_turn]
        prompt_ids = self.tokenizer.encode_chat(active_turns, add_generation_prompt=True)
        while len(prompt_ids) > max_prompt_tokens and trimmed_history:
            trimmed_history.pop(0)
            active_turns = trimmed_history + [current_user_turn]
            prompt_ids = self.tokenizer.encode_chat(active_turns, add_generation_prompt=True)

        if len(prompt_ids) > max_prompt_tokens and memory_context:
            current_user_turn = {"role": "user", "content": user_input}
            prompt_ids = self.tokenizer.encode_chat([current_user_turn], add_generation_prompt=True)

        if len(prompt_ids) > max_prompt_tokens:
            empty_wrapper_len = len(self.tokenizer.encode_chat([{"role": "user", "content": ""}], add_generation_prompt=True))
            content_budget = max(1, max_prompt_tokens - empty_wrapper_len)
            user_tokens = self.tokenizer.encode(user_input, add_special_tokens=False)[:content_budget]
            trimmed_user_text = self.tokenizer.decode(user_tokens, skip_special_tokens=True)
            prompt_ids = self.tokenizer.encode_chat([{"role": "user", "content": trimmed_user_text}], add_generation_prompt=True)
            if len(prompt_ids) > max_prompt_tokens:
                prompt_ids = prompt_ids[:max_prompt_tokens]

        if not prompt_ids:
            raise ValueError("Tokenizer returned empty prompt_ids")

        # Bounded closed-loop generation: Brain can emit `<|tool_call|>...<|tool_result|>`, observe output, and continue
        accumulated_ids = list(prompt_ids)
        base_prompt_len = len(prompt_ids)
        tool_trace: List[Dict[str, str]] = []
        steps_limit = max(1, int(max_action_steps))
        tool_result_id = self.tokenizer.get_optional_token_id("<|tool_result|>") if hasattr(self.tokenizer, "get_optional_token_id") else None

        for step_idx in range(steps_limit):
            remaining_budget = model_max_seq - len(accumulated_ids)
            if remaining_budget <= 0:
                break
            step_new_tokens = min(effective_new_tokens, remaining_budget)
            input_tensor = torch.tensor([accumulated_ids], dtype=torch.long, device=self.device)

            output_tensor = ArisInferenceEngine.generate(
                model=self.model,
                input_ids=input_tensor,
                max_new_tokens=step_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                eos_id=self.tokenizer.im_end_id,
                pad_id=self.tokenizer.pad_id,
            )
            step_gen_ids = output_tensor[0][len(accumulated_ids):].tolist()
            if not step_gen_ids:
                break

            step_raw = self.tokenizer.decode(step_gen_ids, skip_special_tokens=False)
            call_pos = step_raw.find("<|tool_call|>")
            res_pos = step_raw.find("<|tool_result|>", call_pos + len("<|tool_call|>")) if call_pos != -1 else -1
            if call_pos != -1:
                if res_pos != -1:
                    raw_call = step_raw[call_pos + len("<|tool_call|>") : res_pos]
                else:
                    tail = step_raw[call_pos + len("<|tool_call|>") :]
                    for stop_tok in ("<|tool_response|>", "<|im_end|>", "<|endoftext|>"):
                        s_idx = tail.find(stop_tok)
                        if s_idx != -1:
                            tail = tail[:s_idx]
                    raw_call = tail

                tool_name, tool_output = self._execute_tool_call(raw_call, user_confirmed=allow_external_tools)
                tool_trace.append({"tool": tool_name, "input": raw_call.strip(), "output": tool_output})

                # Cut at the FIRST `<|tool_result|>` AFTER `<|tool_call|>` so hallucinated tool outputs are NEVER kept.
                # If `<|tool_result|>` was split across subwords or omitted, rebuild the prefix cleanly up to `<|tool_result|>`.
                tool_call_id = self.tokenizer.get_optional_token_id("<|tool_call|>") if hasattr(self.tokenizer, "get_optional_token_id") else None
                if res_pos != -1 and tool_result_id is not None and tool_result_id in step_gen_ids:
                    start_search = step_gen_ids.index(tool_call_id) + 1 if (tool_call_id is not None and tool_call_id in step_gen_ids) else 0
                    try:
                        cut_pos = step_gen_ids.index(tool_result_id, start_search) + 1
                        accumulated_ids.extend(step_gen_ids[:cut_pos])
                    except ValueError:
                        prefix_text = step_raw[:res_pos]
                        accumulated_ids.extend(self.tokenizer.encode(prefix_text, add_special_tokens=False, allow_special=True))
                        accumulated_ids.extend(self.tokenizer.encode("<|tool_result|>", add_special_tokens=False, allow_special=True))
                else:
                    prefix_text = step_raw[:res_pos] if res_pos != -1 else f"{step_raw[:call_pos]}<|tool_call|>{raw_call}"
                    accumulated_ids.extend(self.tokenizer.encode(prefix_text, add_special_tokens=False, allow_special=True))
                    accumulated_ids.extend(self.tokenizer.encode("<|tool_result|>", add_special_tokens=False, allow_special=True))

                obs_ids = self.tokenizer.encode(str(tool_output), add_special_tokens=False, allow_special=False)
                obs_ids.extend(self.tokenizer.encode("<|tool_response|>", add_special_tokens=False, allow_special=True))
                accumulated_ids.extend(obs_ids)
                if len(accumulated_ids) >= model_max_seq or step_idx + 1 >= steps_limit:
                    break
                continue

            accumulated_ids.extend(step_gen_ids)
            break

        gen_ids = accumulated_ids[base_prompt_len:]
        raw_with_tokens = self.tokenizer.decode(gen_ids, skip_special_tokens=False).strip()
        raw_response = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        thought, response_text = self._parse_thought_and_response(raw_with_tokens, raw_response)

        # Continuous Memory Consolidation
        self.consolidate_knowledge(user_input, response_text)

        return {
            "response": response_text,
            "thought": thought,
            "raw_output": raw_response,
            "memory_context": memory_context,
            "knowledge_gaps": knowledge_gaps,
            "tool_trace": tool_trace,
        }

    def consolidate_knowledge(
        self,
        user_text: str,
        assistant_text: str,
        candidate_entities: Optional[List[str]] = None,
    ):
        """
        Stores salient entities into the knowledge graph under Epistemic Authority gating.
        All candidate evaluations are arbitrated by the Epistemic Governor and dense embeddings,
        strictly avoiding surface character checks, punctuation slicing, or hardcoded stopword guards.
        """
        if not isinstance(user_text, str) or not user_text.strip():
            return

        salience_map: Dict[str, float] = {}
        all_spans: List[Tuple[str, int, int]] = []
        if candidate_entities is not None:
            candidates = [c.strip() for c in candidate_entities if isinstance(c, str) and c.strip()]
        else:
            if self.tokenizer is None:
                return
            all_spans = self._extract_unicode_concept_spans(user_text)
            candidates = [c for c, _, _ in all_spans]
            salience_map = self._compute_concept_salience_map(user_text, all_spans)

        # Deduplicate candidates preserving occurrence order
        seen = set()
        unique_candidates = []
        for c in candidates:
            c_clean = c.strip()
            c_norm = c_clean.lower()
            if c_norm and c_norm not in seen:
                seen.add(c_norm)
                unique_candidates.append(c_clean)

        stored_ids: List[Tuple[str, float, int]] = []
        first_pos_by_norm: Dict[str, int] = {}
        for pos_idx, (c_txt, _, _) in enumerate(all_spans):
            first_pos_by_norm.setdefault(c_txt.strip().lower(), pos_idx)

        with self.retriever.graph_store.session():
            for order_idx, candidate in enumerate(unique_candidates):
                ent_id = candidate.lower()
                cand_salience = salience_map.get(ent_id) if candidate_entities is None and salience_map else None

                # Check Epistemic Governor authority (blocks low-salience closed-class tokens)
                gov_eval = self.governor.evaluate_candidate_memory(
                    candidate,
                    description=user_text,
                    salience=cand_salience,
                )
                if not gov_eval.get("permitted", False):
                    continue
                perm = self.governor.check_action_permission("memory_write", {"confidence": gov_eval["confidence"]})
                if not perm.get("allowed", False):
                    continue

                existing = self.retriever.graph_store.get_entity(ent_id) or self.retriever.graph_store.find_entity_by_name(candidate)
                if not existing:
                    emb = self.retriever.encode_text(candidate)
                    desc_ctx = user_text if len(user_text) <= 512 else user_text[:512]
                    node = EntityNode(
                        id=ent_id,
                        name=candidate,
                        entity_type=gov_eval["status"],
                        description=f"[{gov_eval['status'].upper()}] Observed in dialogue: {desc_ctx}",
                        embedding=emb,
                        access_count=1,
                    )
                    self.retriever.graph_store.add_entity(node)
                else:
                    ent_id = existing.id
                    if gov_eval["status"] == "verified":
                        existing.entity_type = "verified"
                    self.retriever.graph_store.add_entity(existing)
                span_pos = first_pos_by_norm.get(candidate.lower(), order_idx)
                stored_ids.append((ent_id, float(gov_eval["confidence"]), span_pos))

            # Wire structured relational triples between salient entities, preserving any bridging
            # relational tokens from the utterance as the predicate when available.
            for idx in range(len(stored_ids) - 1):
                src_id, src_conf, src_pos = stored_ids[idx]
                dst_id, dst_conf, dst_pos = stored_ids[idx + 1]
                if src_id != dst_id:
                    rel_conf = min(src_conf, dst_conf)
                    rel_perm = self.governor.check_action_permission("relation_create", {"confidence": rel_conf})
                    if not rel_perm.get("allowed", False):
                        continue
                    predicate = "related_to"
                    if all_spans and dst_pos > src_pos + 1 and (dst_pos - src_pos) <= 4:
                        bridge = "_".join(all_spans[k][0].strip().lower() for k in range(src_pos + 1, dst_pos) if all_spans[k][0].strip())
                        if bridge:
                            predicate = bridge
                    rel_snippet = user_text if len(user_text) <= 512 else user_text[:512]
                    edge = RelationEdge(
                        source_id=src_id,
                        predicate=predicate,
                        target_id=dst_id,
                        weight=rel_conf,
                        snippet=rel_snippet,
                    )
                    self.retriever.graph_store.add_relation(edge)

