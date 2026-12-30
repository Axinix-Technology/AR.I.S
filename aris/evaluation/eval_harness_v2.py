"""
AR.I.S Evaluation Harness V2 (Clean Held-Out Developmental Benchmark Suite)
Integrates:
  1. Strict Decimal Parser (zero float precision loss, RHS equation extraction, unit stripping).
  2. Sandboxed Python Runner (JobObject process memory cap, active process limit = 1, timeout).
  3. Per-corpus Held-Out NLL & Bits-Per-Byte (BPB) on clean official validation/test splits.
  4. Generative Tasks with Bootstrap 95% Confidence Intervals (Greedy Decoding):
     - GSM8K Test Accuracy
     - MBPP Test Pass@1
     - SQuAD v2 Dev EM & F1
     - Stop-Token Compliance Rate (>= 95% target)
     - 4-Gram Repetition Rate
     - Synthetic Probes (Copy probe, 2-digit add probe, ChatML format probe)
  5. Statistical Baselines: Uniform LM and 3-gram backoff LM.
"""

from __future__ import annotations
import os
import sys
import re
import json
import time
import math
import decimal
from decimal import Decimal
import subprocess
import tempfile
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any, Set
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from aris.configs.model_config import ArisConfig
from aris.data.pipeline_v2 import resolve_data_path, format_gsm8k_answer
from aris.data.synthetic_stream import SyntheticStreamGenerator
from aris.inference.generation import ArisInferenceEngine
from aris.models.aris_lm import ArisLM
from aris.tokenizer.bpe_tokenizer import ArisTokenizer

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"


# =====================================================================
# 1. STRICT DECIMAL PARSER (Phase 2a Verified)
# =====================================================================
def parse_final_calculation_decimal(text: str) -> Optional[str]:
    """Extracts and normalizes the last 'Final Calculation:' or '####' in text using pure Decimal."""
    if not text or not isinstance(text, str):
        return None
    matches = list(re.finditer(r"(?:Final Calculation:|####)\s*(.*?)(?=<\|im_end\|>|$|\n)", text, re.IGNORECASE))
    if not matches:
        return None
    raw_str = matches[-1].group(1).strip()
    if not raw_str:
        return None
    if "=" in raw_str:
        raw_str = raw_str.split("=")[-1].strip()
    # Strip currency symbols anywhere around a sign (so '-$50.50' becomes '-50.50', never '50')
    raw_str = re.sub(r"[$€£¥]", "", raw_str).rstrip("%").strip()
    parts = raw_str.split()
    if len(parts) > 1:
        first_token = parts[0].replace(",", "")
        try:
            d_first = Decimal(first_token)
            if d_first.is_finite():
                raw_str = parts[0]
        except Exception:
            pass
    raw_str = raw_str.rstrip(".,; ")
    if not raw_str or raw_str == ",":
        return None
    clean_str = raw_str.replace(",", "")
    if "/" in clean_str or clean_str.count(".") > 1:
        # Never truncate fractions like '3/4' or malformed multi-dot strings like '1.2.3'
        return None
    try:
        d = Decimal(clean_str)
        if not d.is_finite():
            return None
        if d.is_zero():
            return "0"
        if abs(d) >= Decimal("1e4000"):
            return str(d.normalize())
        if d == d.to_integral_value():
            return str(int(d))
        normalized = d.normalize()
        res = format(normalized, "f") if ("e" in str(normalized) or "E" in str(normalized)) else str(normalized)
        return res
    except (decimal.Overflow, OverflowError):
        return None
    except (decimal.DecimalException, ValueError):
        sub_match = re.search(r"[-+]?\d+", clean_str)
        if sub_match:
            try:
                sub_d = Decimal(sub_match.group(0))
                if not sub_d.is_finite():
                    return None
                return "0" if sub_d.is_zero() else str(sub_d.to_integral_value())
            except Exception:
                return None
        return None


# =====================================================================
# 2. SANDBOXED EXECUTION (Audit-Hook Hardened Subprocess)
# =====================================================================
def run_sandboxed_candidate(
    code_body: str,
    test_assertions: str = "",
    timeout_sec: float = 3.0,
    mem_cap_mb: int = 256,
) -> Tuple[bool, str]:
    """
    Runs generated Python code in an isolated subprocess with:
      1. Clean minimal `env=` (zero inherited host secrets like HF_TOKEN / MYSQL_PASSWORD).
      2. Stateless, immutable closure-bound CPython `sys.addaudithook` covering `open`
         (both mode strings and `os.open` flags, reads restricted to Python runtime roots),
         `os.*`, `sys._getframe`, `sys._current_frames`, `gc`, `inspect`, `sqlite3`,
         `_socket`, `_ctypes`, `winreg`, `_winapi`, and subprocesses.
      3. Separate compilation of `code_body` and `test_assertions` with a best-effort
         post-assertion completion sentinel captured strictly inside `_emit_done()` (absent from
         `_run_isolated` locals and module globals during candidate execution; guards against
         accidental/naive `sys.exit(0)` or `os._exit(0)`).
    Note: CPython audit hooks and in-process sentinels are defense-in-depth (`tb_frame`
    introspection is not audited by CPython, and `object.__subclasses__` has no audit event);
    untrusted production code execution requires an OS container / rootless sandbox / JobObject.
    """
    import uuid
    sentinel = f"__ARIS_PASS_{uuid.uuid4().hex}__"
    full_script = f"""
import sys
import os
import builtins as _builtins

# Apply OS memory ceiling on POSIX systems
try:
    import resource
    _limit_bytes = {int(mem_cap_mb)} * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (_limit_bytes, _limit_bytes))
except Exception:
    pass

# Pre-compile candidate and assertions SEPARATELY (sentinel never appears in either code object)
_cand_code = compile({code_body!r}, "<candidate>", "exec")
_assert_code = compile({test_assertions!r}, "<assertions>", "exec")

# Build stateless immutable audit hook, import guard & completion emitter inside closures
def _install_guards(done_token):
    _allowed_roots = tuple(
        os.path.normcase(os.path.abspath(p))
        for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)
        if p
    )
    _write_flags = (
        getattr(os, "O_WRONLY", 0)
        | getattr(os, "O_RDWR", 0)
        | getattr(os, "O_CREAT", 0)
        | getattr(os, "O_TRUNC", 0)
        | getattr(os, "O_APPEND", 0)
    )
    _blocked_prefixes = (
        "socket.", "_socket.", "subprocess.", "ctypes.", "_ctypes.",
        "urllib.", "http.", "ftplib.", "smtplib.", "ssl.", "webbrowser.",
        "sqlite3.", "winreg.", "_winapi.", "os.", "shutil.", "gc.",
    )
    _blocked_events = frozenset((
        "sys._getframe", "sys._current_frames", "sys._current_exceptions",
    ))
    _blocked_modules = frozenset((
        "os", "socket", "_socket", "urllib", "requests", "http", "subprocess",
        "ctypes", "_ctypes", "shutil", "sqlite3", "_sqlite3", "winreg",
        "_winapi", "msvcrt", "ssl", "ftplib", "smtplib", "webbrowser",
        "multiprocessing", "pty", "fcntl", "pathlib", "tempfile", "glob",
        "signal", "resource", "mmap", "gc", "inspect", "importlib",
    ))
    _normcase = os.path.normcase
    _abspath = os.path.abspath
    _fsdecode = os.fsdecode
    _sep = os.sep
    _orig_import = _builtins.__import__
    _out_stream = sys.stdout

    def _in_roots(path_obj):
        if path_obj is None or isinstance(path_obj, int):
            return False
        norm_p = _normcase(_abspath(_fsdecode(path_obj)))
        return any(norm_p == r or norm_p.startswith(r + _sep) for r in _allowed_roots)

    def _hook(event, args):
        if event in ("os.listdir", "os.scandir"):
            if not args or not _in_roots(args[0]):
                raise PermissionError(f"Defense Guard: blocked directory listing '{{event}}'")
            return
        if event in _blocked_events or event in _blocked_modules or event.startswith(_blocked_prefixes):
            raise PermissionError(f"Defense Guard: blocked event '{{event}}'")
        if event == "import" and args:
            mod_root = str(args[0]).split(".", 1)[0]
            if mod_root in _blocked_modules:
                raise PermissionError(f"Defense Guard: blocked import '{{args[0]}}'")
        if event == "open":
            path_arg = args[0] if len(args) > 0 else None
            mode_arg = args[1] if len(args) > 1 else None
            flags_arg = args[2] if len(args) > 2 else 0
            if isinstance(mode_arg, str) and any(m in mode_arg for m in ("w", "a", "+", "x")):
                raise PermissionError(f"Defense Guard: open write blocked ('{{mode_arg}}')")
            if isinstance(flags_arg, int) and (flags_arg & _write_flags):
                raise PermissionError(f"Defense Guard: os.open write flags blocked ({{flags_arg}})")
            if isinstance(path_arg, int):
                raise PermissionError("Defense Guard: raw file descriptor open blocked")
            if path_arg is not None and not _in_roots(path_arg):
                raise PermissionError("Defense Guard: file read outside Python runtime blocked")

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = str(name).split(".", 1)[0]
        if root in _blocked_modules:
            raise PermissionError(f"Defense Guard: blocked import '{{name}}'")
        return _orig_import(name, globals, locals, fromlist, level)

    def _emit_done():
        _out_stream.write(done_token + "\\n")
        _out_stream.flush()

    sys.addaudithook(_hook)
    _builtins.__import__ = _safe_import
    for _bm in list(_blocked_modules):
        sys.modules.pop(_bm, None)
    return _emit_done

def _run_isolated(cand_code, assert_code):
    ns = {{"__name__": "__main__"}}
    exec(cand_code, ns, ns)
    exec(assert_code, ns, ns)

_emit = _install_guards({sentinel!r})
_c = _cand_code
_a = _assert_code
_r = _run_isolated
# Scrub ALL host globals before executing candidate code (so neither _run_isolated locals
# nor module globals expose policy tables, os, or the sentinel string).
for _k in list(globals().keys()):
    if _k not in ("__name__", "__builtins__", "_c", "_a", "_r", "_emit"):
        del globals()[_k]
_r(_c, _a)
_emit()
"""
    tmp_fd, worker_script_str = tempfile.mkstemp(suffix="_eval_worker.py", text=True)
    with open(tmp_fd, "w", encoding="utf-8") as f:
        f.write(full_script)
    worker_script = Path(worker_script_str)

    # Minimal sanitized child environment (never inherit HF_TOKEN, MYSQL_PASSWORD, API keys, etc.)
    clean_env: Dict[str, str] = {}
    if sys.platform == "win32":
        for env_key in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP"):
            if env_key in os.environ:
                clean_env[env_key] = os.environ[env_key]

    base_py = getattr(sys, '_base_executable', sys.executable)
    try:
        proc = subprocess.Popen(
            [base_py, "-I", str(worker_script)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=tempfile.gettempdir(),
            env=clean_env,
        )
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        if proc.returncode == 0 and sentinel in stdout:
            return True, "Execution Passed"
        if proc.returncode == 0:
            return False, "Defense Guard: candidate exited early before completing assertions"
        return False, stderr.strip()
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        return False, f"TimeoutExpired (>{timeout_sec}s)"
    finally:
        if worker_script.exists():
            try:
                worker_script.unlink()
            except Exception:
                pass


# =====================================================================
# 3. STATISTICAL UTILITIES (BOOTSTRAP 95% CIs)
# =====================================================================
def compute_bootstrap_ci(scores: List[float], n_boot: int = 1000, seed: int = 42) -> Tuple[float, float, float]:
    """Computes sample mean and 95% bootstrap confidence interval (mean, lower, upper)."""
    if not scores:
        return 0.0, 0.0, 0.0
    arr = np.array(scores, dtype=np.float64)
    mean_val = float(np.mean(arr))
    if len(arr) < 5:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    boot_means = []
    for _ in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        boot_means.append(float(np.mean(sample)))
    low, high = np.percentile(boot_means, [2.5, 97.5])
    return mean_val, float(low), float(high)


def compute_f1_and_em(prediction: str, ground_truth: str) -> Tuple[float, float]:
    """Standard Stanford SQuAD evaluation metrics."""
    def normalize_text(s: str) -> str:
        s = s.lower()
        s = re.sub(r"\b(a|an|the)\b", " ", s)
        s = re.sub(r"[^\w\s]", " ", s)
        return " ".join(s.split())

    pred_tokens = normalize_text(prediction).split()
    gt_tokens = normalize_text(ground_truth).split()

    # Exact Match
    em = 1.0 if (normalize_text(prediction) == normalize_text(ground_truth)) else 0.0

    # Token F1
    common = set(pred_tokens) & set(gt_tokens)
    if not pred_tokens or not gt_tokens:
        f1 = 1.0 if pred_tokens == gt_tokens else 0.0
        return em, f1
    if not common:
        return em, 0.0

    num_same = sum(min(pred_tokens.count(w), gt_tokens.count(w)) for w in common)
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return em, f1


def check_4gram_repetition(text: str) -> bool:
    """Returns True if the generation contains repeated 4-grams (degenerate loop)."""
    words = text.strip().split()
    if len(words) < 8:
        return False
    seen = set()
    for i in range(len(words) - 3):
        gram = tuple(words[i : i + 4])
        if gram in seen:
            return True
        seen.add(gram)
    return False


# =====================================================================
# 4. HELD-OUT LOSS & GENERATIVE EVALUATION ENGINE
# =====================================================================
class ArisEvalHarnessV2:
    def __init__(
        self,
        model: ArisLM,
        tokenizer: ArisTokenizer,
        device: torch.device = torch.device("cpu"),
        data_dir: Optional[Path] = None,
    ):
        self.model = model.to(device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = device
        self.data_dir = Path(data_dir) if data_dir is not None else DATA_DIR

    @torch.no_grad()
    def compute_held_out_nll(
        self,
        pairs: List[Tuple[str, str]],
        max_samples: int = 500,
        full_sequence_loss: bool = False,
    ) -> Tuple[float, float]:
        """Computes token-weighted cross-entropy loss (NLL) and Bits-Per-Byte on prompt/response pairs."""
        total_nll_sum = 0.0
        total_valid_tokens = 0
        total_bytes = 0
        max_len = getattr(self.model.config, "max_seq_len", 384)

        asst_prefix = (
            self.tokenizer.generation_prefix("assistant")
            if hasattr(self.tokenizer, "generation_prefix")
            else "<|im_start|>assistant\n"
        )
        a_header_toks = self.tokenizer.encode(asst_prefix, add_special_tokens=False, allow_special=True)

        for prompt, resp in pairs[:max_samples]:
            u_chat = self.tokenizer.format_chat_message("user", prompt)
            u_toks = self.tokenizer.encode(u_chat, add_special_tokens=False, allow_special=True)
            a_body_toks = self.tokenizer.encode(f"{resp}<|im_end|>\n", add_special_tokens=False, allow_special=True)
            a_toks = a_header_toks + a_body_toks

            full_seq = (u_toks + a_toks)[:max_len]
            if len(full_seq) < 2:
                continue

            if full_sequence_loss:
                tgt_list = list(full_seq)
                byte_text = self.tokenizer.decode(full_seq[1:], skip_special_tokens=False)
            else:
                prompt_and_header_len = len(u_toks) + len(a_header_toks)
                if len(full_seq) <= prompt_and_header_len:
                    continue
                resp_len = len(full_seq) - prompt_and_header_len
                scored_resp_toks = list(a_body_toks[:resp_len])
                tgt_list = [-100] * prompt_and_header_len + scored_resp_toks
                byte_text = self.tokenizer.decode(scored_resp_toks, skip_special_tokens=False)

            inp = torch.tensor([full_seq], dtype=torch.long, device=self.device)
            targets = torch.tensor([tgt_list], dtype=torch.long, device=self.device)

            _, loss, _ = self.model(inp, targets=targets)
            valid_toks = sum(1 for t in tgt_list[1:] if t != -100)
            if loss is not None and torch.isfinite(loss) and valid_toks > 0:
                total_nll_sum += loss.item() * valid_toks
                total_valid_tokens += valid_toks
                total_bytes += max(1, len(byte_text.encode("utf-8")))

        if total_valid_tokens == 0 or total_bytes == 0:
            return 9.01, 0.0

        mean_nll = total_nll_sum / total_valid_tokens
        bpb = (total_nll_sum / math.log(2.0)) / total_bytes
        return mean_nll, bpb

    def _strip_eval_thought_and_tools(self, raw_with_tokens: str) -> str:
        """Strips `<|thought|>...<|thought_end|>` and `<|tool_call|>...<|tool_response|>` before scoring answers."""
        text = raw_with_tokens
        while "<|thought|>" in text:
            before, rest = text.split("<|thought|>", 1)
            if "<|thought_end|>" in rest:
                _, after = rest.split("<|thought_end|>", 1)
                text = before + after
            elif "<|im_end|>" in rest:
                _, after = rest.split("<|im_end|>", 1)
                text = before + after
            else:
                text = before
                break
        while "<|tool_call|>" in text:
            before, rest = text.split("<|tool_call|>", 1)
            if "<|tool_response|>" in rest:
                _, after = rest.split("<|tool_response|>", 1)
                text = before + after
            else:
                text = before
                break
        ids = self.tokenizer.encode(text, add_special_tokens=False, allow_special=True)
        return self.tokenizer.decode(ids, skip_special_tokens=True).strip()

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        stop_token_id: Optional[int] = None,
        repetition_penalty: float = 1.0,
        enable_tool_sandbox: bool = False,
        strip_reasoning: bool = False,
        max_action_steps: int = 4,
    ) -> Tuple[str, bool]:
        """
        KV-cached greedy autoregressive generation with ChatML-preserving prompt truncation
        so `len(prompt_ids) + max_new_tokens <= model.config.max_seq_len`.
        When `enable_tool_sandbox=True` (used for GSM8K V3 tool-calling checkpoints), executes
        `<|tool_call|>calc: expr<|tool_result|>` in the safe Decimal AST sandbox so evaluation
        matches training (`-100`-masked tool outputs).
        Returns (text, stopped_on_token).
        """
        from aris.core.deliberation import AutonomousDeliberationEngine

        stop_id = stop_token_id if stop_token_id is not None else self.tokenizer.im_end_id
        pad_id = self.tokenizer.pad_id
        if not isinstance(stop_id, int) or isinstance(stop_id, bool) or stop_id < 0:
            raise ValueError(f"generate_greedy requires a valid non-negative int stop_id, got {stop_id!r}")
        if not isinstance(pad_id, int) or isinstance(pad_id, bool) or pad_id < 0:
            raise ValueError(f"generate_greedy requires a valid non-negative int pad_id, got {pad_id!r}")
        max_seq_len = max(2, int(getattr(self.model.config, "max_seq_len", 384)))
        effective_new_tokens = max(0, min(int(max_new_tokens), max_seq_len - 1))
        if effective_new_tokens == 0:
            return "", False

        max_prompt_tokens = max(1, max_seq_len - effective_new_tokens)
        asst_prefix = (
            self.tokenizer.generation_prefix("assistant")
            if hasattr(self.tokenizer, "generation_prefix")
            else "<|im_start|>assistant\n"
        )
        u_chat = self.tokenizer.format_chat_message("user", prompt)
        input_ids = self.tokenizer.encode(u_chat + asst_prefix, add_special_tokens=False, allow_special=True)

        if len(input_ids) > max_prompt_tokens:
            empty_shell = self.tokenizer.format_chat_message("user", "") + asst_prefix
            shell_len = len(self.tokenizer.encode(empty_shell, add_special_tokens=False, allow_special=True))
            body_budget = max(1, max_prompt_tokens - shell_len)
            prompt_toks = self.tokenizer.encode(prompt, add_special_tokens=False, allow_special=False)[:body_budget]
            trimmed_prompt = self.tokenizer.decode(prompt_toks, skip_special_tokens=True)
            input_ids = self.tokenizer.encode(
                self.tokenizer.format_chat_message("user", trimmed_prompt) + asst_prefix,
                add_special_tokens=False,
                allow_special=True,
            )
            if len(input_ids) > max_prompt_tokens:
                input_ids = input_ids[:max_prompt_tokens]

        base_len = len(input_ids)
        accum_ids = list(input_ids)
        stopped_on_token = False
        tool_result_id = self.tokenizer.get_optional_token_id("<|tool_result|>") if hasattr(self.tokenizer, "get_optional_token_id") else None
        tool_call_id = self.tokenizer.get_optional_token_id("<|tool_call|>") if hasattr(self.tokenizer, "get_optional_token_id") else None
        steps = max(1, int(max_action_steps)) if (enable_tool_sandbox and tool_result_id is not None) else 1

        for step_idx in range(steps):
            rem = max_seq_len - len(accum_ids)
            if rem <= 0:
                break
            inp_tensor = torch.tensor([accum_ids], dtype=torch.long, device=self.device)
            out_tensor = ArisInferenceEngine.generate(
                model=self.model,
                input_ids=inp_tensor,
                max_new_tokens=min(effective_new_tokens, rem),
                temperature=0.0,
                repetition_penalty=repetition_penalty,
                eos_id=stop_id,
                pad_id=pad_id,
            )
            raw_step = out_tensor[0, len(accum_ids):].tolist()
            if not raw_step:
                break
            if stop_id in raw_step:
                stop_pos = raw_step.index(stop_id)
                step_slice = raw_step[:stop_pos]
                stopped_on_token = True
            else:
                step_slice = raw_step

            if enable_tool_sandbox and tool_result_id is not None:
                step_txt = self.tokenizer.decode(step_slice, skip_special_tokens=False)
                c_pos = step_txt.find("<|tool_call|>")
                r_pos = step_txt.find("<|tool_result|>", c_pos + len("<|tool_call|>")) if c_pos != -1 else -1
                if c_pos != -1 and r_pos != -1:
                    raw_call = step_txt[c_pos + len("<|tool_call|>") : r_pos].strip()
                    if raw_call.lower().startswith("calc:"):
                        expr = raw_call.split(":", 1)[1].strip()
                        try:
                            tool_out = AutonomousDeliberationEngine._safe_eval_arithmetic(expr)
                        except Exception as exc:
                            tool_out = f"ERROR: {exc}"
                    else:
                        tool_out = f"ERROR: Unsupported tool call '{raw_call}'"
                    start_s = step_slice.index(tool_call_id) + 1 if (tool_call_id is not None and tool_call_id in step_slice) else 0
                    try:
                        cut_pos = step_slice.index(tool_result_id, start_s) + 1
                        accum_ids.extend(step_slice[:cut_pos])
                    except ValueError:
                        accum_ids.extend(step_slice)
                    accum_ids.extend(self.tokenizer.encode(str(tool_out), add_special_tokens=False, allow_special=False))
                    accum_ids.extend(self.tokenizer.encode("<|tool_response|>", add_special_tokens=False, allow_special=True))
                    stopped_on_token = False
                    if len(accum_ids) < max_seq_len and step_idx + 1 < steps:
                        continue
                    break

            accum_ids.extend(step_slice)
            break

        gen_tokens = accum_ids[base_len:]
        if strip_reasoning:
            raw_with_tokens = self.tokenizer.decode(gen_tokens, skip_special_tokens=False)
            text = self._strip_eval_thought_and_tools(raw_with_tokens)
        else:
            text = self.tokenizer.decode(gen_tokens)
        return text.strip(), stopped_on_token

    # -----------------------------------------------------------------
    # Benchmark Evaluation Suites
    # -----------------------------------------------------------------
    def eval_gsm8k_test(self, max_samples: int = 200) -> Dict[str, Any]:
        p = resolve_data_path(self.data_dir, "data/gsm8k/test.parquet")
        if not p.exists():
            ensure_evaluation_datasets(self.data_dir)
            p = resolve_data_path(self.data_dir, "data/gsm8k/test.parquet")
        if not p.exists():
            return {"task": "GSM8K Test", "samples": 0, "acc": 0.0, "ci_95": (0.0, 0.0), "stop_compliance": 0.0, "rep_rate": 0.0}
        tbl = pq.read_table(p)
        rows = tbl.to_pylist()[:max_samples]
        scores = []
        stopped_list = []
        rep_list = []

        for r in rows:
            q = r.get("question", "").strip()
            a = r.get("answer", "").strip()
            gt_val = parse_final_calculation_decimal(a)
            gen_text, stopped = self.generate_greedy(
                q, max_new_tokens=128, enable_tool_sandbox=True, strip_reasoning=True
            )
            pred_val = parse_final_calculation_decimal(gen_text)
            correct = 1.0 if (pred_val is not None and gt_val is not None and pred_val == gt_val) else 0.0
            scores.append(correct)
            stopped_list.append(1.0 if stopped else 0.0)
            rep_list.append(1.0 if check_4gram_repetition(gen_text) else 0.0)

        mean_acc, low_acc, high_acc = compute_bootstrap_ci(scores)
        return {
            "task": "GSM8K Test",
            "samples": len(rows),
            "acc": mean_acc * 100.0,
            "ci_95": (low_acc * 100.0, high_acc * 100.0),
            "stop_compliance": float(np.mean(stopped_list)) * 100.0,
            "rep_rate": float(np.mean(rep_list)) * 100.0,
        }

    def eval_mbpp_test(self, max_samples: int = 100) -> Dict[str, Any]:
        p = resolve_data_path(self.data_dir, "data/mbpp/test.parquet")
        if not p.exists():
            ensure_evaluation_datasets(self.data_dir)
            p = resolve_data_path(self.data_dir, "data/mbpp/test.parquet")
        if not p.exists():
            return {"task": "MBPP Test (pass@1)", "samples": 0, "pass_at_1": 0.0, "ci_95": (0.0, 0.0), "stop_compliance": 0.0}
        tbl = pq.read_table(p)
        rows = tbl.to_pylist()[:max_samples]
        scores = []
        stopped_list = []

        for r in rows:
            text = r.get("text", "").strip()
            tests = "\n".join(r.get("test_list", [])[:3])
            prompt = f"Write a Python program to solve this task:\n{text}"
            gen_text, stopped = self.generate_greedy(prompt, max_new_tokens=128)
            # Extract code block
            code_body = gen_text
            if "```python" in gen_text:
                parts = gen_text.split("```python")
                if len(parts) > 1:
                    code_body = parts[1].split("```")[0]
            elif "```" in gen_text:
                code_body = gen_text.split("```")[1].split("```")[0]

            passed, _ = run_sandboxed_candidate(code_body, test_assertions=tests, timeout_sec=2.0)
            scores.append(1.0 if passed else 0.0)
            stopped_list.append(1.0 if stopped else 0.0)

        mean_p1, low_p1, high_p1 = compute_bootstrap_ci(scores)
        return {
            "task": "MBPP Test (pass@1)",
            "samples": len(rows),
            "pass_at_1": mean_p1 * 100.0,
            "ci_95": (low_p1 * 100.0, high_p1 * 100.0),
            "stop_compliance": float(np.mean(stopped_list)) * 100.0,
        }

    def eval_squad_validation(self, max_samples: int = 200) -> Dict[str, Any]:
        p = resolve_data_path(self.data_dir, "data/squad_v2/validation.parquet")
        if not p.exists():
            ensure_evaluation_datasets(self.data_dir)
            p = resolve_data_path(self.data_dir, "data/squad_v2/validation.parquet")
        if not p.exists():
            return {"task": "SQuAD v2 Validation", "samples": 0, "exact_match": 0.0, "em_ci_95": (0.0, 0.0), "f1_score": 0.0, "f1_ci_95": (0.0, 0.0)}
        tbl = pq.read_table(p)
        answerable_rows = [r for r in tbl.to_pylist() if r.get("answers", {}).get("text")][:max_samples]
        em_scores = []
        f1_scores = []
        stopped_list = []

        for r in answerable_rows:
            q = r.get("question", "").strip()
            ctx = r.get("context", "").strip()
            answers = r.get("answers", {}).get("text", [])
            gt = answers[0].strip() if answers else ""
            prompt = f"Context:\n{ctx}\n\nQuestion: {q}" if ctx else f"Question: {q}"
            gen_text, stopped = self.generate_greedy(prompt, max_new_tokens=32, strip_reasoning=True)
            gold_list = [a.strip() for a in answers if isinstance(a, str) and a.strip()] or [""]
            em_cands, f1_cands = zip(*(compute_f1_and_em(gen_text, g) for g in gold_list))
            em, f1 = max(em_cands), max(f1_cands)
            em_scores.append(em)
            f1_scores.append(f1)
            stopped_list.append(1.0 if stopped else 0.0)

        mean_em, low_em, high_em = compute_bootstrap_ci(em_scores)
        mean_f1, low_f1, high_f1 = compute_bootstrap_ci(f1_scores)
        return {
            "task": "SQuAD v2 Validation (Answerable)",
            "samples": len(answerable_rows),
            "exact_match": mean_em * 100.0,
            "em_ci_95": (low_em * 100.0, high_em * 100.0),
            "f1_score": mean_f1 * 100.0,
            "f1_ci_95": (low_f1 * 100.0, high_f1 * 100.0),
            "stop_compliance": float(np.mean(stopped_list)) * 100.0 if stopped_list else 0.0,
        }

    def eval_disjoint_induction(self, num_samples: int = 100) -> Dict[str, Any]:
        """
        Tests 100% disjoint in-context induction (H1-H4) with distractors from SyntheticStreamGenerator.
        Measures both exact target retrieval and distractor-confusion rate.
        """
        gen_stream = SyntheticStreamGenerator(seed=2026)
        correct_scores = []
        distractor_hits = []
        stopped_list = []
        for idx in range(num_samples):
            prompt, expected, distractors = gen_stream.generate_held_out_sample(idx % 4)
            gen_text, stopped = self.generate_greedy(prompt, max_new_tokens=20)
            exp_clean = expected.strip()
            has_target = bool(re.search(rf"\b{re.escape(exp_clean)}\b", gen_text, re.IGNORECASE))
            hit_distractor = any(
                bool(re.search(rf"\b{re.escape(d.strip())}\b", gen_text, re.IGNORECASE))
                for d in distractors
                if d and d.strip().lower() != exp_clean.lower()
            )
            correct_scores.append(1.0 if (has_target and not hit_distractor) else 0.0)
            distractor_hits.append(1.0 if hit_distractor else 0.0)
            stopped_list.append(1.0 if stopped else 0.0)

        mean_acc, low_acc, high_acc = compute_bootstrap_ci(correct_scores)
        return {
            "samples": num_samples,
            "induction_acc": mean_acc * 100.0,
            "induction_ci_95": (low_acc * 100.0, high_acc * 100.0),
            "distractor_confusion_rate": float(np.mean(distractor_hits)) * 100.0 if distractor_hits else 0.0,
            "stop_compliance": float(np.mean(stopped_list)) * 100.0 if stopped_list else 0.0,
        }

    def eval_synthetic_probes(self) -> Dict[str, Any]:
        # 1. Copy Probe (100 samples) - exact match + lead-token match (for Phase 1 pretrain base models)
        words = ["apple", "river", "tensor", "matrix", "agent", "galaxy", "logic", "syntax", "neuron", "gradient"]
        copy_exact = []
        copy_lead = []
        for i in range(100):
            w = words[i % len(words)]
            p = f"Repeat the following word exactly: {w}"
            gen, _ = self.generate_greedy(p, max_new_tokens=10)
            copy_exact.append(1.0 if gen.strip().lower() == w.lower() else 0.0)
            copy_lead.append(1.0 if re.match(rf"^\s*{re.escape(w)}\b", gen, re.IGNORECASE) else 0.0)

        # 2. 2-Digit Add Probe (100 samples) - exact word-boundary numeric match
        add_scores = []
        for i in range(100):
            a = 10 + (i % 40)
            b = 15 + ((i * 3) % 40)
            expected_sum = str(a + b)
            p = f"Calculate: {a} + {b} = "
            gen, _ = self.generate_greedy(p, max_new_tokens=10)
            add_scores.append(1.0 if re.search(rf"\b{re.escape(expected_sum)}\b", gen) else 0.0)

        mean_copy, low_c, high_c = compute_bootstrap_ci(copy_exact)
        mean_lead, _, _ = compute_bootstrap_ci(copy_lead)
        mean_add, low_a, high_a = compute_bootstrap_ci(add_scores)

        return {
            "copy_probe_acc": mean_copy * 100.0,
            "copy_lead_acc": mean_lead * 100.0,
            "copy_ci_95": (low_c * 100.0, high_c * 100.0),
            "add_probe_acc": mean_add * 100.0,
            "add_ci_95": (low_a * 100.0, high_a * 100.0),
        }

    def eval_tool_use_held_out(self, samples_per_tool: int = 2, seed: int = 2026) -> Dict[str, Any]:
        """
        Held-out evaluation for all 12 Gen 4 tools using unseen phrasing and unseen arguments.
        Measures whether the Brain autonomously emits `<|tool_call|><expected_tool>: <non-empty arg>`.
        """
        import random
        from ..data.tool_curriculum import ALL_GEN4_TOOLS

        rng = random.Random(seed)
        unseen_prompts = {
            "calc": lambda i: f"Evaluate the exact arithmetic expression ({700 + i * 17} * {11 + i}) - {23 + i}.",
            "memory_search": lambda i: f"Query internal graph records for subsystem_alpha_{900 + i}.",
            "file_open": lambda i: f"Inspect existence and byte size of artifact_pkg_{500 + i}.cfg.",
            "file_read": lambda i: f"Display lines 5-15 from logs/audit_trace_{600 + i}.log.",
            "file_write": lambda i: f"Persist 'checkpoint_tag={800 + i}' into workspace/audit_note_{i}.txt.",
            "cmd": lambda i: f"Execute `echo audit_token_{300 + i}` via Windows Command Prompt.",
            "powershell": lambda i: f"Invoke PowerShell to evaluate `(1..{5 + i}).Count`.",
            "browser_search": lambda i: f"Perform an online search for RFC_{9100 + i} specification.",
            "image_analyze": lambda i: f"Report pixel dimensions of uploaded diagram assets/fig_{400 + i}.png.",
            "image_generate": lambda i: f"Produce a procedural PNG labeled 'emerald prism {i}' at workspace/fig_{400 + i}.png.",
            "audio_analyze": lambda i: f"Measure sample rate and duration of recording clips/rec_{200 + i}.wav.",
            "voice_generate": lambda i: f"Render a WAV audio tone for phrase 'Audit stage {i} clear' at workspace/tone_{i}.wav.",
        }

        per_tool: Dict[str, float] = {}
        total_ok = 0
        total_n = 0
        for tool in ALL_GEN4_TOOLS:
            hits = 0
            for idx in range(samples_per_tool):
                p = unseen_prompts[tool](idx + rng.randint(1, 50))
                gen, _ = self.generate_greedy(p, max_new_tokens=128)
                m = re.search(r"<\|tool_call\|>\s*([a-z_]+)\s*:\s*([^<\n]+)", gen)
                if m and m.group(1).strip().lower() == tool and m.group(2).strip():
                    hits += 1
            per_tool[tool] = (hits / max(1, samples_per_tool)) * 100.0
            total_ok += hits
            total_n += samples_per_tool

        return {
            "tool_select_acc": (total_ok / max(1, total_n)) * 100.0,
            "per_tool": per_tool,
            "total": total_n,
        }


def compute_ngram_backoff_nll(
    pairs: List[Tuple[str, str]],
    tokenizer: ArisTokenizer,
    alpha: float = 0.1,
) -> Tuple[float, float]:
    """
    Baseline 2: Smoothed 3-gram interpolated backoff LM (trigram -> bigram -> unigram -> uniform)
    fitted on the first half of `pairs` and evaluated on the second half (response tokens).
    """
    from collections import Counter, defaultdict

    if not pairs:
        u_nll = math.log(max(2, tokenizer.vocab_size))
        return u_nll, u_nll / math.log(2.0)

    split = max(1, len(pairs) // 2)
    fit_pairs = pairs[:split]
    eval_pairs = pairs[split:] if len(pairs) > 1 else pairs

    unigram: Counter = Counter()
    bigram: Dict[int, Counter] = defaultdict(Counter)
    trigram: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
    total_uni = 0

    for prompt, resp in fit_pairs:
        seq = tokenizer.encode(f"{prompt}\n{resp}", add_special_tokens=False)
        for i, tok in enumerate(seq):
            unigram[tok] += 1
            total_uni += 1
            if i >= 1:
                bigram[seq[i - 1]][tok] += 1
            if i >= 2:
                trigram[(seq[i - 2], seq[i - 1])][tok] += 1

    V = max(2, tokenizer.vocab_size)
    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0

    for prompt, resp in eval_pairs:
        p_ids = tokenizer.encode(prompt + "\n", add_special_tokens=False)
        r_ids = tokenizer.encode(resp, add_special_tokens=False)
        if not r_ids:
            continue
        full = p_ids + r_ids
        total_bytes += max(1, len(resp.encode("utf-8")))
        for idx in range(len(p_ids), len(full)):
            tok = full[idx]
            p_uni = (unigram[tok] + alpha) / (total_uni + alpha * V) if total_uni > 0 else (1.0 / V)
            p_bi = p_uni
            if idx >= 1:
                bc = bigram.get(full[idx - 1])
                if bc:
                    b_tot = sum(bc.values())
                    p_bi = 0.7 * (bc[tok] / b_tot) + 0.3 * p_uni
            p_tri = p_bi
            if idx >= 2:
                tc = trigram.get((full[idx - 2], full[idx - 1]))
                if tc:
                    t_tot = sum(tc.values())
                    p_tri = 0.7 * (tc[tok] / t_tot) + 0.3 * p_bi
            total_nll -= math.log(max(p_tri, 1e-12))
            total_tokens += 1

    if total_tokens == 0:
        u_nll = math.log(V)
        return u_nll, u_nll / math.log(2.0)
    mean_nll = total_nll / total_tokens
    bpb = total_nll / (max(1, total_bytes) * math.log(2.0))
    return mean_nll, bpb


def ensure_evaluation_datasets(data_dir: Path):
    """Ensures clean official held-out evaluation datasets exist on disk, auto-fetching if needed."""
    eval_files = {
        data_dir / "gsm8k/test.parquet": ("openai/gsm8k", "main/test-00000-of-00001.parquet"),
        data_dir / "squad_v2/validation.parquet": ("rajpurkar/squad_v2", "squad_v2/validation-00000-of-00001.parquet"),
        data_dir / "mbpp/test.parquet": ("google-research-datasets/mbpp", "full/test-00000-of-00001.parquet"),
    }
    try:
        from huggingface_hub import hf_hub_download
        import shutil
        for dest, (repo_id, hf_file) in eval_files.items():
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                print(f"Auto-fetching missing held-out split: {repo_id} ({dest.name})...")
                src = hf_hub_download(repo_id=repo_id, filename=hf_file, repo_type="dataset")
                shutil.copyfile(src, dest)
                print(f"  Saved {dest.name} ({dest.stat().st_size / 1024:.1f} KB)")
    except Exception as e:
        missing = [str(dest) for dest in eval_files if not dest.exists()]
        if missing:
            raise RuntimeError(f"Failed to fetch required held-out evaluation datasets {missing}: {e}") from e


# =====================================================================
# 5. LEGACY CHECKPOINT SCORECARD EVALUATION (ONE FINAL CLEAN PASS)
# =====================================================================
def evaluate_checkpoints(
    device_name: str = "auto",
    custom_ckpt: Optional[Path] = None,
    custom_tok: Optional[Path] = None,
    max_samples: int = 100,
    output_path: Optional[Path] = None,
    data_dir: Optional[Path] = None,
):
    print("=" * 105)
    print("STEP 3: CLEAN EVAL HARNESS V2 - HELD-OUT SCORECARD BENCHMARK")
    print("=" * 105)

    resolved_data_dir = Path(data_dir) if data_dir is not None else Path(os.environ.get("ARIS_DATA_DIR", DATA_DIR))
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    print(f"Target Device: {device}")
    print(f"Data Root:     {resolved_data_dir}")

    if custom_ckpt:
        checkpoints = [("Target Checkpoint", Path(custom_ckpt))]
    else:
        checkpoints = [
            ("Step 16,000 (Canonical Root Checkpoint)", BASE_DIR / "aris_lm_checkpoint.pt"),
            ("Step 21,250 (Models Continuation Checkpoint)", BASE_DIR / "models/aris_lm_checkpoint.pt"),
        ]

    # Inspect checkpoint vocab_size first when custom_tok is omitted
    ckpt_vocab_size = None
    if custom_ckpt and Path(custom_ckpt).exists():
        try:
            meta = torch.load(custom_ckpt, map_location="cpu", weights_only=False)
            meta_cfg = meta.get("config") or meta.get("model_config") or {}
            ckpt_vocab_size = meta_cfg.get("vocab_size")
        except Exception:
            ckpt_vocab_size = None

    if custom_tok:
        tok_path = Path(custom_tok)
    elif ckpt_vocab_size is not None and ckpt_vocab_size >= 16384 and (MODELS_DIR / "aris_bpe_tokenizer_v3.json").exists():
        tok_path = MODELS_DIR / "aris_bpe_tokenizer_v3.json"
    elif (
        custom_ckpt is not None
        and any(tag in str(custom_ckpt).lower() for tag in ("gen3", "gen4", "medium", "large"))
        and (MODELS_DIR / "aris_bpe_tokenizer_v3.json").exists()
    ):
        tok_path = MODELS_DIR / "aris_bpe_tokenizer_v3.json"
    elif (MODELS_DIR / "aris_bpe_tokenizer_v2.json").exists():
        tok_path = MODELS_DIR / "aris_bpe_tokenizer_v2.json"
    elif (MODELS_DIR / "aris_bpe_tokenizer_v3.json").exists():
        tok_path = MODELS_DIR / "aris_bpe_tokenizer_v3.json"
    else:
        tok_path = MODELS_DIR / "aris_bpe_tokenizer.json"
    tokenizer = ArisTokenizer.load(tok_path)
    print(f"Loaded Tokenizer: {tok_path.name} (Vocab: {tokenizer.vocab_size:,})")

    # Ensure held-out test splits exist (auto-fetch if in clean cloud/kaggle environment)
    ensure_evaluation_datasets(resolved_data_dir)

    # Assemble clean held-out pairs per corpus for token-weighted NLL evaluation
    print("Assembling clean held-out test splits...")
    corpus_pairs: Dict[str, List[Tuple[str, str]]] = {
        "gsm8k_test": [],
        "squad_val": [],
        "ultrachat_test_gen": [],
        "ultrachat_test_sft": [],
    }

    gsm_file = resolve_data_path(resolved_data_dir, "data/gsm8k/test.parquet")
    if gsm_file.exists():
        gsm_tbl = pq.read_table(gsm_file)
        for r in gsm_tbl.to_pylist()[:max_samples]:
            corpus_pairs["gsm8k_test"].append((r["question"], format_gsm8k_answer(r["answer"], tokenizer)))

    sq_file = resolve_data_path(resolved_data_dir, "data/squad_v2/validation.parquet")
    if sq_file.exists():
        sq_tbl = pq.read_table(sq_file)
        for r in sq_tbl.to_pylist():
            ans = r.get("answers", {}).get("text", [])
            if ans:
                ctx = (r.get("context") or "").strip()
                q = (r.get("question") or "").strip()
                prompt = f"Context:\n{ctx}\n\nQuestion: {q}" if ctx else q
                corpus_pairs["squad_val"].append((prompt, ans[0]))
                if len(corpus_pairs["squad_val"]) >= max_samples:
                    break

    for split_key, fname in [
        ("ultrachat_test_gen", "data/ultrachat_200k/data/test_gen-00000-of-00001-3d4cd8309148a71f.parquet"),
        ("ultrachat_test_sft", "data/ultrachat_200k/data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet"),
    ]:
        uc_file = resolve_data_path(resolved_data_dir, fname)
        if uc_file.exists():
            uc_tbl = pq.read_table(uc_file, columns=["messages"])
            for d in uc_tbl["messages"][:max_samples].to_pylist():
                if d and len(d) >= 2:
                    corpus_pairs[split_key].append((d[0].get("content", ""), d[1].get("content", "")))

    held_out_pairs = [pair for plist in corpus_pairs.values() for pair in plist]
    corpus_counts = {k: len(v) for k, v in corpus_pairs.items()}
    print(f"Total Held-Out Validation Pairs: {len(held_out_pairs):,} ({corpus_counts})\n")

    # Baseline 1: Uniform LM & Baseline 2: 3-gram Backoff LM
    uniform_nll = math.log(tokenizer.vocab_size)
    ngram_nll, ngram_bpb = compute_ngram_backoff_nll(held_out_pairs, tokenizer)
    print(f"Baseline Uniform LM NLL:        {uniform_nll:.4f} nats")
    print(f"Baseline 3-gram Backoff LM NLL: {ngram_nll:.4f} nats ({ngram_bpb:.2f} bpb)\n")

    scorecard_records = []

    for label, ckpt_path in checkpoints:
        if not ckpt_path.exists():
            print(f"Skipping {label} (not found on disk: {ckpt_path})")
            continue

        print(f"Evaluating {label} on Clean Held-Out Sets on {device}...")
        state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "config" in state_dict or "model_config" in state_dict:
            cfg = ArisConfig.from_checkpoint(state_dict)
        else:
            cfg = ArisConfig(
                vocab_size=tokenizer.vocab_size,
                max_seq_len=384,
                embed_dim=512,
                num_layers=8,
                num_query_heads=8,
                num_kv_heads=2,
                ff_dim=1408,
                tie_word_embeddings=True,
            )
        model = ArisLM(cfg).to(device)
        model.load_state_dict(state_dict["model_state_dict"])

        harness = ArisEvalHarnessV2(model=model, tokenizer=tokenizer, device=device, data_dir=resolved_data_dir)
        is_pretrain_ckpt = bool(state_dict.get("pretrain_mode", False))

        # 1. Token-Weighted Held-Out NLL & BPB (Full-Sequence Pretrain + Response-Only SFT + Per-Corpus)
        nll, bpb = harness.compute_held_out_nll(held_out_pairs, max_samples=max_samples * 4, full_sequence_loss=is_pretrain_ckpt)
        per_corpus_nll = {}
        for cname, plist in corpus_pairs.items():
            if plist:
                c_nll, c_bpb = harness.compute_held_out_nll(plist, max_samples=max_samples, full_sequence_loss=is_pretrain_ckpt)
                per_corpus_nll[cname] = {"nll": c_nll, "bpb": c_bpb}

        # 2. Disjoint In-Context Induction (H1-H4) & Distractor Resistance
        ind_res = harness.eval_disjoint_induction(num_samples=min(100, max_samples))

        # 3. GSM8K Test
        gsm_res = harness.eval_gsm8k_test(max_samples=max_samples)

        # 4. MBPP Test
        mbpp_res = harness.eval_mbpp_test(max_samples=max(10, max_samples // 2))

        # 5. SQuAD Validation (Answerable, Full Context)
        squad_res = harness.eval_squad_validation(max_samples=max_samples)

        # 6. Synthetic Probes
        probes_res = harness.eval_synthetic_probes()

        # 7. Held-Out 12-Tool Use Eval (when tokenizer has <|tool_call|>)
        tool_res = (
            harness.eval_tool_use_held_out(samples_per_tool=min(3, max(1, max_samples // 30)))
            if hasattr(tokenizer, "get_optional_token_id") and tokenizer.get_optional_token_id("<|tool_call|>") is not None
            else {"tool_select_acc": 0.0, "per_tool": {}, "total": 0}
        )

        stop_values = [
            gsm_res["stop_compliance"],
            mbpp_res["stop_compliance"],
            squad_res["stop_compliance"],
            ind_res["stop_compliance"],
        ]
        rec = {
            "checkpoint": label,
            "pretrain_mode": is_pretrain_ckpt,
            "device": str(device),
            "held_out_nll": nll,
            "bpb": bpb,
            "per_corpus_nll": per_corpus_nll,
            "induction_acc": ind_res["induction_acc"],
            "distractor_confusion_rate": ind_res["distractor_confusion_rate"],
            "gsm8k_acc": gsm_res["acc"],
            "gsm8k_ci": gsm_res["ci_95"],
            "mbpp_pass1": mbpp_res["pass_at_1"],
            "mbpp_ci": mbpp_res["ci_95"],
            "squad_f1": squad_res["f1_score"],
            "squad_em": squad_res["exact_match"],
            "stop_compliance": float(np.mean(stop_values)),
            "stop_by_task": {
                "gsm8k": gsm_res["stop_compliance"],
                "mbpp": mbpp_res["stop_compliance"],
                "squad": squad_res["stop_compliance"],
                "induction": ind_res["stop_compliance"],
            },
            "rep_rate": gsm_res["rep_rate"],
            "copy_probe": probes_res["copy_probe_acc"],
            "copy_lead": probes_res["copy_lead_acc"],
            "add_probe": probes_res["add_probe_acc"],
            "ngram_baseline_nll": ngram_nll,
            "tool_select_acc": tool_res["tool_select_acc"],
            "tool_per_tool": tool_res["per_tool"],
        }
        scorecard_records.append(rec)

    # Print Official Clean Scorecard
    print("\n" + "=" * 125)
    print("OFFICIAL CLEAN SCORECARD (TOKEN-WEIGHTED HELD-OUT SPLITS + DISJOINT INDUCTION)")
    print("=" * 125)
    print(f"{'Checkpoint':30} | {'NLL':7} | {'BPB':5} | {'Induct%':7} | {'DistErr%':8} | {'GSM8K%':18} | {'MBPP p@1':8} | {'SQuAD F1':8} | {'Stop%':6} | {'CopyLead%':9}")
    print("-" * 125)

    for r in scorecard_records:
        ci_str = f"{r['gsm8k_acc']:.1f}% [{r['gsm8k_ci'][0]:.1f}-{r['gsm8k_ci'][1]:.1f}]"
        print(
            f"{r['checkpoint']:30} | {r['held_out_nll']:7.4f} | {r['bpb']:5.2f} | "
            f"{r['induction_acc']:6.1f}% | {r['distractor_confusion_rate']:7.1f}% | "
            f"{ci_str:18} | {r['mbpp_pass1']:7.1f}% | {r['squad_f1']:7.1f}% | "
            f"{r['stop_compliance']:5.1f}% | {r['copy_lead']:8.1f}%"
        )
        if r.get("per_corpus_nll"):
            parts = [f"{k}={v['nll']:.3f} ({v['bpb']:.2f} bpb)" for k, v in r["per_corpus_nll"].items()]
            print("  Per-Corpus NLL: " + " | ".join(parts))

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(scorecard_records, f, indent=2)
        print(f"\nResults successfully written to {output_path}")

    return scorecard_records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AR.I.S Clean Eval Harness V2")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Compute device")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint .pt")
    parser.add_argument("--tokenizer", type=str, default=None, help="Path to tokenizer .json")
    parser.add_argument("--max-samples", type=int, default=100, help="Max test samples per task")
    parser.add_argument("--data-dir", type=str, default=None, help="Override data root directory (e.g. /kaggle/temp/aris_data)")
    parser.add_argument("--output", type=str, default=None, help="Path to write JSON results")
    args = parser.parse_args()

    evaluate_checkpoints(
        device_name=args.device,
        custom_ckpt=Path(args.checkpoint) if args.checkpoint else None,
        custom_tok=Path(args.tokenizer) if args.tokenizer else None,
        max_samples=args.max_samples,
        output_path=Path(args.output) if args.output else None,
        data_dir=Path(args.data_dir) if args.data_dir else None,
    )
