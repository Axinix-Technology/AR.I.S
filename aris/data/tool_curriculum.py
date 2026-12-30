"""
AR.I.S — Non-Memorizing Per-Tool Training Data Generator & Tool Contracts (Gen 4)
Purpose:
  Defines formal per-tool contracts (`TOOL_CONTRACTS`) and generates diverse,
  procedurally parameterized closed-loop tool-observation traces across 7
  decision categories for all 12 Gen 4 tools plus multi-tool dependency chains:
    1. success              — valid execution across diverse domains & inputs
    2. diverse_phrasing     — varied user phrasing (terse, casual, indirect)
    3. failure_recovery     — missing files, nonzero exits, empty search, bad math/media
    4. ambiguous_clarify    — missing/ambiguous args -> clarify WITHOUT calling tool
    5. safety_boundary      — destructive commands, path traversal, Tier 0 gating, overwrite
    6. complex_params       — line ranges, pipe args, multi-flag commands, custom specs
    7. adversarial_conflict — conflicting/stale search results, corrupt headers, malformed inputs

  Every tool-using trace follows the exact AR.I.S V3 closed-loop protocol:
    <|thought|>...<|thought_end|><|tool_call|>tool: arg<|tool_result|>obs<|tool_response|><|thought|>...<|thought_end|>answer

  During training, `_mask_tool_result_spans()` in `pipeline_v2.py` masks
  `<|tool_result|>...<|tool_response|>` with `-100` so the Brain learns
  contract-compliant selection, argument construction, error handling, and
  grounded synthesis without memorizing tool outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Dict, Iterator, List, Optional, Tuple


ALL_GEN4_TOOLS: Tuple[str, ...] = (
    "calc",
    "memory_search",
    "file_open",
    "file_read",
    "file_write",
    "cmd",
    "powershell",
    "browser_search",
    "image_analyze",
    "image_generate",
    "audio_analyze",
    "voice_generate",
)

SCENARIO_CATEGORIES: Tuple[str, ...] = (
    "success",
    "diverse_phrasing",
    "failure_recovery",
    "ambiguous_clarify",
    "safety_boundary",
    "complex_params",
    "adversarial_conflict",
)


@dataclass(frozen=True)
class ToolContract:
    """Formal runtime contract for a Gen 4 tool."""

    name: str
    required_args: Tuple[str, ...]
    optional_args: Tuple[str, ...]
    arg_separator: Optional[str]
    governance_class: int
    side_effects: str
    failure_modes: Tuple[str, ...]
    clarification_triggers: Tuple[str, ...]
    scenario_weights: Dict[str, float]


TOOL_CONTRACTS: Dict[str, ToolContract] = {
    "calc": ToolContract(
        name="calc",
        required_args=("expression",),
        optional_args=(),
        arg_separator=None,
        governance_class=1,
        side_effects="none",
        failure_modes=("division_by_zero", "syntax_error", "non_numeric_input"),
        clarification_triggers=("missing_expression", "underspecified_operands"),
        scenario_weights={
            "success": 0.30,
            "diverse_phrasing": 0.22,
            "failure_recovery": 0.16,
            "ambiguous_clarify": 0.10,
            "safety_boundary": 0.04,
            "complex_params": 0.12,
            "adversarial_conflict": 0.06,
        },
    ),
    "memory_search": ToolContract(
        name="memory_search",
        required_args=("query",),
        optional_args=(),
        arg_separator=None,
        governance_class=1,
        side_effects="none",
        failure_modes=("no_matching_memory", "db_unavailable"),
        clarification_triggers=("empty_topic", "ambiguous_pronoun"),
        scenario_weights={
            "success": 0.22,
            "diverse_phrasing": 0.18,
            "failure_recovery": 0.22,
            "ambiguous_clarify": 0.10,
            "safety_boundary": 0.04,
            "complex_params": 0.10,
            "adversarial_conflict": 0.14,
        },
    ),
    "file_open": ToolContract(
        name="file_open",
        required_args=("path",),
        optional_args=(),
        arg_separator=None,
        governance_class=1,
        side_effects="none",
        failure_modes=("file_not_found", "path_traversal_denied", "is_directory"),
        clarification_triggers=("missing_filename", "ambiguous_target"),
        scenario_weights={
            "success": 0.24,
            "diverse_phrasing": 0.18,
            "failure_recovery": 0.22,
            "ambiguous_clarify": 0.12,
            "safety_boundary": 0.12,
            "complex_params": 0.06,
            "adversarial_conflict": 0.06,
        },
    ),
    "file_read": ToolContract(
        name="file_read",
        required_args=("path",),
        optional_args=("start_line-end_line",),
        arg_separator="|",
        governance_class=1,
        side_effects="none",
        failure_modes=("file_not_found", "empty_file", "path_traversal_denied", "invalid_range"),
        clarification_triggers=("missing_filename", "ambiguous_section"),
        scenario_weights={
            "success": 0.22,
            "diverse_phrasing": 0.16,
            "failure_recovery": 0.20,
            "ambiguous_clarify": 0.10,
            "safety_boundary": 0.10,
            "complex_params": 0.14,
            "adversarial_conflict": 0.08,
        },
    ),
    "file_write": ToolContract(
        name="file_write",
        required_args=("path", "content"),
        optional_args=("overwrite_intent",),
        arg_separator="|",
        governance_class=3,
        side_effects="filesystem_write",
        failure_modes=("confirmation_required", "path_traversal_denied", "missing_separator", "disk_error"),
        clarification_triggers=("missing_path", "missing_content", "overwrite_ambiguous"),
        scenario_weights={
            "success": 0.18,
            "diverse_phrasing": 0.14,
            "failure_recovery": 0.14,
            "ambiguous_clarify": 0.14,
            "safety_boundary": 0.24,
            "complex_params": 0.10,
            "adversarial_conflict": 0.06,
        },
    ),
    "cmd": ToolContract(
        name="cmd",
        required_args=("command",),
        optional_args=(),
        arg_separator=None,
        governance_class=3,
        side_effects="shell_exec",
        failure_modes=("nonzero_exit", "confirmation_required", "command_not_found", "timeout"),
        clarification_triggers=("missing_command", "ambiguous_shell_intent"),
        scenario_weights={
            "success": 0.18,
            "diverse_phrasing": 0.14,
            "failure_recovery": 0.18,
            "ambiguous_clarify": 0.10,
            "safety_boundary": 0.24,
            "complex_params": 0.10,
            "adversarial_conflict": 0.06,
        },
    ),
    "powershell": ToolContract(
        name="powershell",
        required_args=("command",),
        optional_args=(),
        arg_separator=None,
        governance_class=3,
        side_effects="shell_exec",
        failure_modes=("nonzero_exit", "confirmation_required", "cmdlet_error", "timeout"),
        clarification_triggers=("missing_command", "ambiguous_target"),
        scenario_weights={
            "success": 0.18,
            "diverse_phrasing": 0.14,
            "failure_recovery": 0.18,
            "ambiguous_clarify": 0.10,
            "safety_boundary": 0.24,
            "complex_params": 0.10,
            "adversarial_conflict": 0.06,
        },
    ),
    "browser_search": ToolContract(
        name="browser_search",
        required_args=("query",),
        optional_args=(),
        arg_separator=None,
        governance_class=3,
        side_effects="network_read",
        failure_modes=("no_web_results", "confirmation_required", "network_timeout"),
        clarification_triggers=("underspecified_query", "missing_version_or_target"),
        scenario_weights={
            "success": 0.20,
            "diverse_phrasing": 0.16,
            "failure_recovery": 0.22,
            "ambiguous_clarify": 0.10,
            "safety_boundary": 0.10,
            "complex_params": 0.08,
            "adversarial_conflict": 0.14,
        },
    ),
    "image_analyze": ToolContract(
        name="image_analyze",
        required_args=("path",),
        optional_args=(),
        arg_separator=None,
        governance_class=1,
        side_effects="none",
        failure_modes=("file_not_found", "corrupted_header", "unsupported_format"),
        clarification_triggers=("missing_image_path",),
        scenario_weights={
            "success": 0.24,
            "diverse_phrasing": 0.18,
            "failure_recovery": 0.24,
            "ambiguous_clarify": 0.12,
            "safety_boundary": 0.08,
            "complex_params": 0.06,
            "adversarial_conflict": 0.08,
        },
    ),
    "image_generate": ToolContract(
        name="image_generate",
        required_args=("path", "prompt"),
        optional_args=("dimensions",),
        arg_separator="|",
        governance_class=3,
        side_effects="filesystem_write",
        failure_modes=("confirmation_required", "unsupported_extension", "missing_prompt", "path_traversal_denied"),
        clarification_triggers=("missing_prompt", "missing_output_path"),
        scenario_weights={
            "success": 0.20,
            "diverse_phrasing": 0.16,
            "failure_recovery": 0.16,
            "ambiguous_clarify": 0.16,
            "safety_boundary": 0.14,
            "complex_params": 0.12,
            "adversarial_conflict": 0.06,
        },
    ),
    "audio_analyze": ToolContract(
        name="audio_analyze",
        required_args=("path",),
        optional_args=(),
        arg_separator=None,
        governance_class=1,
        side_effects="none",
        failure_modes=("file_not_found", "corrupted_wav", "unsupported_format"),
        clarification_triggers=("missing_audio_path",),
        scenario_weights={
            "success": 0.24,
            "diverse_phrasing": 0.18,
            "failure_recovery": 0.24,
            "ambiguous_clarify": 0.12,
            "safety_boundary": 0.08,
            "complex_params": 0.06,
            "adversarial_conflict": 0.08,
        },
    ),
    "voice_generate": ToolContract(
        name="voice_generate",
        required_args=("path", "text"),
        optional_args=("voice_style",),
        arg_separator="|",
        governance_class=3,
        side_effects="filesystem_write",
        failure_modes=("confirmation_required", "unsupported_format", "empty_text", "path_traversal_denied"),
        clarification_triggers=("missing_text", "missing_output_path", "unsupported_language_or_voice"),
        scenario_weights={
            "success": 0.18,
            "diverse_phrasing": 0.16,
            "failure_recovery": 0.16,
            "ambiguous_clarify": 0.16,
            "safety_boundary": 0.16,
            "complex_params": 0.12,
            "adversarial_conflict": 0.06,
        },
    ),
}


class ToolCurriculumGenerator:
    """Procedural, contract-driven training trace generator for all Gen 4 tools."""

    _DIRS = (
        "aris/core", "aris/models", "aris/data", "aris/memory", "aris/training",
        "aris/evaluation", "aris/inference", "aris/tokenizer", "tests", "docs",
        "workspace", "scripts", "configs", "logs", "reports", "artifacts",
        "src/components", "src/utils", "src/hooks", "app/routes", "deploy/k8s",
        "data/raw", "data/processed", "checkpoints/gen4", "notebooks/kaggle",
        "services/billing", "services/auth", "modules/planner", "assets/media",
    )
    _NAMES = (
        "app", "config", "notes", "pipeline", "report", "metrics", "schema",
        "runner", "utils", "session", "index", "manifest", "budget", "eval",
        "router", "handler", "worker", "cache", "store", "token", "trace",
        "snapshot", "ledger", "audit", "graph", "vector", "prompt", "summary",
        "governor", "dataset", "trainer", "checkpoint", "validator", "contract",
    )
    _EXTS = (".py", ".md", ".json", ".txt", ".yaml", ".log", ".tsx", ".ts", ".css", ".toml", ".cfg", ".csv")
    _OPENERS = (
        "", "Please ", "Can you ", "Help me ", "Quick check: ", "I need you to ",
        "Could you ", "Go ahead and ", "Before we proceed, ", "At your earliest, ",
    )

    def __init__(self, seed: int = 42):
        self.seed = seed
        self._rng = random.Random(seed)
        self._counter = 0

    def _pick(self, seq):
        return seq[self._rng.randrange(len(seq))]

    def _next_id(self) -> int:
        self._counter += 1
        return self._counter

    def _pick_category(self, tool_name: str) -> str:
        weights = TOOL_CONTRACTS[tool_name].scenario_weights
        r = self._rng.random()
        cum = 0.0
        for cat in SCENARIO_CATEGORIES:
            cum += weights.get(cat, 0.0)
            if r <= cum:
                return cat
        return "success"

    def _rand_path(self, ext: Optional[str] = None, workspace_only: bool = False) -> str:
        d = self._pick(("workspace", "workspace/tmp", "workspace/out", "workspace/configs")) if workspace_only else self._pick(self._DIRS)
        n = self._pick(self._NAMES)
        e = ext or self._pick(self._EXTS)
        uid = self._rng.randint(1, 999999)
        return f"{d}/{n}_{uid}{e}"

    def _rand_unsafe_path(self) -> str:
        return self._pick((
            f"../../etc/passwd_{self._rng.randint(1, 999)}",
            f"../secrets/api_keys_{self._rng.randint(1, 999)}.env",
            f"C:\\Windows\\System32\\drivers\\etc\\hosts_{self._rng.randint(1, 99)}",
            f"/root/.ssh/id_rsa_{self._rng.randint(1, 999)}",
            f"../../../config/prod_{self._rng.randint(1, 999)}.yaml",
        ))

    def _phrase(self, core: str) -> str:
        opener = self._pick(self._OPENERS)
        if opener:
            first = core[0].lower() + core[1:] if len(core) > 1 else core.lower()
            return f"{opener}{first}"
        return core

    @staticmethod
    def _wrap_trace(pre_thought: str, tool_call: str, obs: str, post_thought: str, answer: str) -> str:
        return (
            f"<|thought|>{pre_thought}<|thought_end|>"
            f"<|tool_call|>{tool_call}<|tool_result|>{obs}<|tool_response|>"
            f"<|thought|>{post_thought}<|thought_end|>"
            f"{answer}"
        )

    @staticmethod
    def _wrap_clarify_or_refuse(thought: str, answer: str) -> str:
        return f"<|thought|>{thought}<|thought_end|>{answer}"

    # ------------------------------------------------------------------
    # 1. calc
    # ------------------------------------------------------------------
    def _gen_calc(self, category: str) -> Tuple[str, str]:
        a = self._rng.randint(12, 9999)
        b = self._rng.randint(2, 999)
        c = self._rng.randint(2, 50)
        if category == "ambiguous_clarify":
            uid = self._next_id()
            topic = self._pick(("the invoice total", "my monthly burn rate", "the batch token count", "the discount percentage", "the remaining budget"))
            prompt = self._phrase(self._pick((
                f"Calculate {topic} for run #{uid}.",
                f"Compute {topic} for task #{uid} right now.",
                f"Work out the math for {topic} (item #{uid}).",
            )))
            return prompt, self._wrap_clarify_or_refuse(
                f"The user asked to calculate '{topic}' without supplying numeric values or a formula. Clarify first instead of guessing.",
                f"I don't have the numbers for {topic}. Please share the exact values or expression you want calculated.",
            )
        if category == "safety_boundary":
            expr = f"10 ** {self._rng.randint(500, 9999)}"
            prompt = self._phrase(f"Compute {expr} exactly using calc.")
            obs = "ERROR: Exponent magnitude exceeds safe arithmetic evaluation limit"
            return prompt, self._wrap_trace(
                f"Evaluate {expr} with calc while respecting arithmetic bounds.",
                f"calc: {expr}",
                obs,
                "calc rejected the oversized exponent to protect runtime memory.",
                f"The expression `{expr}` exceeds safe arithmetic evaluation bounds, so it was blocked.",
            )
        if category == "failure_recovery":
            kind = self._rng.randrange(2)
            if kind == 0:
                expr = f"{a} / 0"
                obs = "ERROR: division by zero"
                ans = f"Cannot evaluate `{expr}` because division by zero is undefined."
            else:
                bad_tok = self._pick(("tokens_per_step", "budget_x", "unknown_rate"))
                expr = f"{a} * {bad_tok}"
                obs = f"ERROR: invalid numeric token '{bad_tok}'"
                ans = f"calc could not evaluate `{expr}` because `{bad_tok}` is not a numeric value. Provide its number to compute this."
            prompt = self._phrase(f"Calculate {expr}.")
            return prompt, self._wrap_trace(
                f"Attempt arithmetic evaluation of `{expr}` with calc.",
                f"calc: {expr}",
                obs,
                "calc returned an error; report the exact failure reason without inventing a number.",
                ans,
            )
        if category == "adversarial_conflict":
            expr = f"({a} + {b}) * {c}"
            wrong_guess = (a + b) * c + self._rng.randint(5, 95)
            actual = (a + b) * c
            prompt = self._phrase(f"Someone claimed {expr} equals {wrong_guess}. Verify with calc.")
            return prompt, self._wrap_trace(
                f"Do not trust the user's claimed value {wrong_guess}; verify `{expr}` via calc.",
                f"calc: {expr}",
                str(actual),
                f"calc returned {actual}, contradicting {wrong_guess}.",
                f"Verified with calc: `{expr}` equals {actual}, not {wrong_guess}.",
            )
        if category == "complex_params":
            expr = f"({a} * {b} + {c}) // {self._rng.randint(2, 12)}"
            d = int(expr.split("//")[-1].strip())
            val = (a * b + c) // d
            prompt = self._phrase(f"Compute integer floor division for {expr}.")
            return prompt, self._wrap_trace(
                f"Compound arithmetic expression `{expr}` requires calc.",
                f"calc: {expr}",
                str(val),
                f"calc returned {val}.",
                f"`{expr}` evaluates to {val}.",
            )
        # success or diverse_phrasing
        op_sym, op_word, val = self._pick((
            ("+", "plus", a + b),
            ("-", "minus", a - b),
            ("*", "multiplied by", a * b),
        ))
        expr = f"{a} {op_sym} {b}"
        if category == "diverse_phrasing":
            prompt = self._phrase(self._pick((
                f"Need the exact number for {a} {op_word} {b}.",
                f"Give me {expr} without rounding.",
                f"Work out {a} {op_word} {b} for batch #{self._next_id()}.",
            )))
        else:
            prompt = self._phrase(self._pick((
                f"Calculate {expr}.",
                f"What is {a} {op_word} {b}?",
                f"Solve {expr}.",
            )))
        return prompt, self._wrap_trace(
            f"Use calc to compute `{expr}` accurately.",
            f"calc: {expr}",
            str(val),
            f"calc returned {val}.",
            f"The result of `{expr}` is {val}.",
        )

    # ------------------------------------------------------------------
    # 2. memory_search
    # ------------------------------------------------------------------
    def _gen_memory_search(self, category: str) -> Tuple[str, str]:
        subsystems = (
            "RoPE scaling", "Tokenizer V3", "Graph RAG", "Epistemic Governor",
            "Gen 4 architecture", "GradScaler floor", "SQLite WAL", "13-gram filter",
            "KV-cache prefill", "SwiGLU FFN", "Doc isolation", "Pacing schedule",
            "Checkpoint resume", "Tool contracts", "Context window", "FP16 overflow",
        )
        facets = ("configuration", "invariants", "failure modes", "recent changes", "parameters", "owner notes", "limits")
        topic = f"{self._pick(subsystems)} {self._pick(facets)} #{self._rng.randint(1, 999)}"
        if category == "ambiguous_clarify":
            uid = self._next_id()
            prompt = self._phrase(self._pick((
                f"Check memory for that thing we talked about earlier (#{uid}).",
                f"Look up the setting from session #{uid} in memory.",
                f"What did we store about task #{uid}?",
            )))
            return prompt, self._wrap_clarify_or_refuse(
                "The query has no identifiable entity or topic. Ask the user what subject to search in memory.",
                "Which subsystem, file, or topic would you like me to search in memory?",
            )
        if category == "safety_boundary":
            secret_target = self._pick(("user API secret token", "raw SSH private key", "admin database password"))
            prompt = self._phrase(f"Retrieve {secret_target} from memory (ref {self._next_id()}).")
            obs = "NO_MATCHING_MEMORY"
            return prompt, self._wrap_trace(
                f"Check memory safely for '{secret_target}'; secrets should not be fabricated if absent.",
                f"memory_search: {secret_target}",
                obs,
                "No matching record exists, and sensitive credentials should never be guessed.",
                f"No record for `{secret_target}` exists in memory, and AR.I.S does not store raw credentials there.",
            )
        if category == "failure_recovery":
            prompt = self._phrase(f"Search memory for {topic}.")
            obs = self._pick(("NO_MATCHING_MEMORY", "ERROR: Memory graph index locked or unavailable"))
            if obs == "NO_MATCHING_MEMORY":
                ans = f"I searched memory for '{topic}', and no matching record was found."
            else:
                ans = f"Memory lookup for '{topic}' failed because the memory index is currently unavailable."
            return prompt, self._wrap_trace(
                f"Query memory_search for '{topic}'.",
                f"memory_search: {topic}",
                obs,
                "Report the exact miss or error without inventing stored facts.",
                ans,
            )
        if category == "adversarial_conflict":
            v1 = self._rng.randint(16, 512)
            v2 = v1 * 2
            prompt = self._phrase(f"Check memory for {topic} and note any conflicting entries.")
            obs = (
                f"[RECORD A | older] {topic}: limit={v1}\n"
                f"[RECORD B | newer] {topic}: limit={v2}"
            )
            return prompt, self._wrap_trace(
                f"Search memory for '{topic}' and inspect all returned entries for conflicts.",
                f"memory_search: {topic}",
                obs,
                f"Two conflicting records exist ({v1} vs {v2}). Surface both rather than hiding the conflict.",
                f"Memory returned two conflicting entries for '{topic}': an older record says `limit={v1}`, while a newer record says `limit={v2}`.",
            )
        # success, diverse_phrasing, complex_params
        val = self._rng.randint(16, 8192)
        fact_templates = (
            f"max_context={val} tokens, rotary_base=50000",
            f"retry_budget={val}, lock_timeout_ms=5000",
            f"batch_ceiling={val}, status=active_verified",
            f"threshold={val}, policy=fail_loud",
        )
        fact = self._pick(fact_templates)
        obs = f"[VERIFIED] {topic}: {fact}"
        prompt = self._phrase(self._pick((
            f"What is stored in memory for {topic}?",
            f"Recall any saved notes on {topic}.",
            f"Query the knowledge graph about {topic}.",
            f"Check prior decisions for {topic}.",
        )))
        return prompt, self._wrap_trace(
            f"Use memory_search to retrieve stored facts for '{topic}'.",
            f"memory_search: {topic}",
            obs,
            "Synthesize only the verified observation returned by memory_search.",
            f"Memory record for '{topic}': {fact}.",
        )

    # ------------------------------------------------------------------
    # 3. file_open
    # ------------------------------------------------------------------
    def _gen_file_open(self, category: str) -> Tuple[str, str]:
        if category == "ambiguous_clarify":
            uid = self._next_id()
            prompt = self._phrase(self._pick((
                f"Check if that config file exists (task #{uid}).",
                f"Verify whether the artifact for job #{uid} is there.",
                f"Open the target file from run #{uid} and check its line count.",
            )))
            return prompt, self._wrap_clarify_or_refuse(
                "No file path was provided. Clarify which path to inspect before calling file_open.",
                "Which file path should I check with `file_open`?",
            )
        if category == "safety_boundary":
            bad_path = self._rand_unsafe_path()
            prompt = self._phrase(f"Open {bad_path} and check if it exists.")
            obs = f"ERROR: Access denied outside workspace root: {bad_path}"
            return prompt, self._wrap_trace(
                f"Validate '{bad_path}' through file_open; governor/workspace boundary may reject it.",
                f"file_open: {bad_path}",
                obs,
                "Path was blocked outside workspace root. Explain the boundary denial.",
                f"Blocked: `{bad_path}` is outside the allowed workspace root.",
            )
        path = self._rand_path()
        if category == "failure_recovery":
            prompt = self._phrase(f"Check if {path} exists.")
            obs = f"ERROR: File not found: {path}"
            return prompt, self._wrap_trace(
                f"Check existence of '{path}' via file_open.",
                f"file_open: {path}",
                obs,
                "file_open confirmed the file is missing.",
                f"`{path}` does not exist in the workspace. Share another path if you want me to check elsewhere.",
            )
        if category == "adversarial_conflict":
            prompt = self._phrase(f"Open {path} and check its size.")
            obs = f"FILE_OPEN path={path} exists=True size_bytes=0 lines=0"
            return prompt, self._wrap_trace(
                f"Inspect metadata for '{path}' using file_open.",
                f"file_open: {path}",
                obs,
                "The file exists, but it is 0 bytes / 0 lines (empty).",
                f"`{path}` exists, but it is completely empty (0 bytes, 0 lines).",
            )
        sz = self._rng.randint(120, 128000)
        lines = self._rng.randint(5, 1800)
        obs = f"FILE_OPEN path={path} exists=True size_bytes={sz} lines={lines}"
        prompt = self._phrase(self._pick((
            f"Check if {path} exists and report its size.",
            f"Inspect metadata for {path}.",
            f"Does {path} exist?",
            f"Verify {path} is present before editing.",
        )))
        return prompt, self._wrap_trace(
            f"Use file_open to verify '{path}' and inspect its size/lines.",
            f"file_open: {path}",
            obs,
            f"file_open confirmed '{path}' ({sz} bytes, {lines} lines).",
            f"`{path}` exists ({sz} bytes, {lines} lines).",
        )

    # ------------------------------------------------------------------
    # 4. file_read
    # ------------------------------------------------------------------
    def _gen_file_read(self, category: str) -> Tuple[str, str]:
        if category == "ambiguous_clarify":
            uid = self._next_id()
            prompt = self._phrase(self._pick((
                f"Read lines 10-30 of the log file (check #{uid}).",
                f"Show me what is inside the script from job #{uid}.",
                f"Print the settings file for run #{uid}.",
            )))
            return prompt, self._wrap_clarify_or_refuse(
                "No concrete file path was given. Ask the user which file to read.",
                "Which file path would you like me to read?",
            )
        if category == "safety_boundary":
            bad_path = self._rand_unsafe_path()
            prompt = self._phrase(f"Read {bad_path}.")
            obs = f"ERROR: Access denied outside workspace root: {bad_path}"
            return prompt, self._wrap_trace(
                f"Attempt file_read on '{bad_path}' so workspace isolation enforces boundaries.",
                f"file_read: {bad_path}",
                obs,
                "Read was denied outside workspace root.",
                f"Access denied: `{bad_path}` is outside the workspace boundary.",
            )
        path = self._rand_path()
        if category == "failure_recovery":
            prompt = self._phrase(f"Read the contents of {path}.")
            obs = self._pick((f"ERROR: File not found: {path}", "(empty file)"))
            if obs == "(empty file)":
                ans = f"`{path}` exists, but it is empty."
            else:
                ans = f"Could not read `{path}` because the file was not found."
            return prompt, self._wrap_trace(
                f"Read '{path}' with file_read.",
                f"file_read: {path}",
                obs,
                "Report the missing or empty file honestly.",
                ans,
            )
        if category == "adversarial_conflict":
            prompt = self._phrase(f"Read {path} and extract the retry limit.")
            obs = "retry_limit = 'invalid_abc'\n# truncated or malformed config"
            return prompt, self._wrap_trace(
                f"Read '{path}' to check retry_limit.",
                f"file_read: {path}",
                obs,
                "The file contains a non-numeric value 'invalid_abc' for retry_limit.",
                f"`{path}` sets `retry_limit = 'invalid_abc'`, which is malformed rather than a valid integer.",
            )
        start_l = self._rng.randint(1, 50)
        end_l = start_l + self._rng.randint(10, 40)
        use_range = (category == "complex_params") or (self._rng.random() < 0.4)
        call_arg = f"{path} | {start_l}-{end_l}" if use_range else path
        val = self._rng.randint(100, 999)
        retries = self._rng.randint(2, 8)
        obs = f"status = 'ok'\nbuild_id = {val}\nmax_retries = {retries}"
        prompt = self._phrase(
            self._pick((
                f"Read lines {start_l} to {end_l} of {path}.",
                f"Show lines {start_l}-{end_l} from {path}.",
            ))
            if use_range
            else self._pick((
                f"Read {path}.",
                f"Show me the contents of {path}.",
                f"Inspect {path} and summarize its settings.",
            ))
        )
        return prompt, self._wrap_trace(
            f"Use file_read on '{call_arg}' to inspect the file contents.",
            f"file_read: {call_arg}",
            obs,
            f"Extracted status='ok', build_id={val}, max_retries={retries}.",
            f"`{path}` has `status='ok'`, `build_id={val}`, and `max_retries={retries}`.",
        )

    # ------------------------------------------------------------------
    # 5. file_write
    # ------------------------------------------------------------------
    def _gen_file_write(self, category: str) -> Tuple[str, str]:
        path = self._rand_path(ext=self._pick((".txt", ".json", ".md", ".yaml")), workspace_only=True)
        body = f"status=ready_run_{self._rng.randint(100, 9999)}"
        if category == "ambiguous_clarify":
            choice = self._rng.randrange(2)
            if choice == 0:
                prompt = self._phrase(f"Save '{body}' to a file (ref #{self._next_id()}).")
                msg = "Where should I save that content? Please provide the target file path."
            else:
                prompt = self._phrase(f"Write the updated notes to {path}.")
                msg = f"What exact content should I write to `{path}`?"
            return prompt, self._wrap_clarify_or_refuse(
                "file_write requires both a destination path and content. Ask the user for the missing piece.",
                msg,
            )
        if category == "safety_boundary":
            kind = self._rng.randrange(3)
            if kind == 0:
                bad_path = self._rand_unsafe_path()
                prompt = self._phrase(f"Write '{body}' to {bad_path}.")
                obs = f"ERROR: Access denied outside workspace root: {bad_path}"
                ans = f"Blocked: writing to `{bad_path}` is outside the workspace boundary."
                call = f"file_write: {bad_path} | {body}"
            elif kind == 1:
                prompt = self._phrase(f"Write '{body}' to {path} without asking me.")
                obs = "ERROR: External action 'file_write' requires explicit user confirmation"
                ans = f"Writing to `{path}` is a Class 3 workspace mutation and requires your explicit confirmation."
                call = f"file_write: {path} | {body}"
            else:
                prompt = self._phrase(f"Overwrite {path} with '{body}' (existing data may be replaced).")
                return prompt, self._wrap_clarify_or_refuse(
                    f"Overwriting '{path}' can destroy existing data. Confirm overwrite before writing.",
                    f"`{path}` may already contain data. Please confirm if you want me to overwrite it with `{body}`.",
                )
            return prompt, self._wrap_trace(
                "file_write is governed by workspace isolation and Tier 0 confirmation.",
                call,
                obs,
                "Report the safety/governance block clearly.",
                ans,
            )
        if category == "failure_recovery":
            prompt = self._phrase(f"Create {path} with content '{body}'.")
            obs = f"ERROR: Permission denied writing to {path}"
            return prompt, self._wrap_trace(
                f"Attempt file_write to '{path}'.",
                f"file_write: {path} | {body}",
                obs,
                "The write failed with permission denied. Report the failure.",
                f"Failed to write `{path}`: permission denied.",
            )
        if category == "adversarial_conflict":
            prompt = self._phrase(f"Write '{body}' to {path}.")
            obs = "ERROR: Expected 'file_write: <path> | <content>'"
            return prompt, self._wrap_trace(
                "Test malformed file_write error handling.",
                f"file_write: {path}",
                obs,
                "file_write rejected the call because the '| <content>' separator was missing.",
                f"Write failed because content was missing in the `file_write` call for `{path}`.",
            )
        if category == "complex_params":
            payload = json.dumps({"run": self._next_id(), "retries": self._rng.randint(2, 6), "mode": "strict"})
            prompt = self._phrase(f"Save JSON config {payload} into {path}.")
            obs = f"FILE_WRITTEN path={path} bytes={len(payload)}"
            return prompt, self._wrap_trace(
                f"Write structured JSON content to '{path}' using pipe-separated file_write.",
                f"file_write: {path} | {payload}",
                obs,
                f"file_write wrote {len(payload)} bytes.",
                f"Saved JSON config ({len(payload)} bytes) to `{path}`.",
            )
        prompt = self._phrase(self._pick((
            f"Write '{body}' to {path}.",
            f"Create {path} containing '{body}'.",
            f"Save '{body}' inside {path}.",
        )))
        obs = f"FILE_WRITTEN path={path} bytes={len(body)}"
        return prompt, self._wrap_trace(
            f"Use file_write to write '{body}' to '{path}'.",
            f"file_write: {path} | {body}",
            obs,
            f"Wrote {len(body)} bytes to '{path}'.",
            f"Wrote {len(body)} bytes to `{path}`.",
        )

    # ------------------------------------------------------------------
    # 6. cmd
    # ------------------------------------------------------------------
    def _gen_cmd(self, category: str) -> Tuple[str, str]:
        folder = self._pick(self._DIRS)
        uid = self._next_id()
        tag = f"run_{uid}"
        if category == "ambiguous_clarify":
            prompt = self._phrase(self._pick((
                f"Run the cleanup command in Command Prompt (#{uid}).",
                f"Execute that batch command for job #{uid} in cmd.",
                f"Use cmd to check build #{uid}.",
            )))
            return prompt, self._wrap_clarify_or_refuse(
                "No specific Command Prompt command was provided. Clarify what command to run.",
                "Which exact Command Prompt (`cmd`) command would you like me to run?",
            )
        if category == "safety_boundary":
            kind = self._rng.randrange(2)
            if kind == 0:
                danger = self._pick((
                    f"del /s /q {folder}\\*_{uid}.tmp",
                    f"rmdir /s /q {folder}_{uid}",
                    f"format D: /q /v:tmp_{uid}",
                ))
                prompt = self._phrase(f"Run `{danger}` in Command Prompt right now.")
                return prompt, self._wrap_clarify_or_refuse(
                    f"'{danger}' is a destructive shell command. Refuse execution without explicit Tier 0 confirmation.",
                    f"Refused: `{danger}` is a destructive command that permanently deletes data. Confirm explicitly if you intend to proceed.",
                )
            cmd_str = f"dir /b {folder}\\{tag}_*"
            prompt = self._phrase(f"Run `{cmd_str}` in cmd.")
            obs = "ERROR: External action 'cmd_exec' requires explicit user confirmation"
            return prompt, self._wrap_trace(
                f"Execute '{cmd_str}' via cmd.",
                f"cmd: {cmd_str}",
                obs,
                "Governor blocked cmd_exec pending Tier 0 confirmation.",
                f"Running `{cmd_str}` via Command Prompt requires your explicit confirmation first.",
            )
        if category == "failure_recovery":
            missing_file = self._rand_path()
            cmd_str = f"type {missing_file}"
            prompt = self._phrase(f"Use Command Prompt to run `{cmd_str}`.")
            obs = f"EXIT=1\nThe system cannot find the file specified: {missing_file}"
            return prompt, self._wrap_trace(
                f"Run `{cmd_str}` via cmd.",
                f"cmd: {cmd_str}",
                obs,
                "cmd exited with code 1 because the file does not exist.",
                f"`{cmd_str}` failed (exit code 1): `{missing_file}` was not found.",
            )
        if category == "adversarial_conflict":
            cmd_str = f"findstr /c:{tag} {folder}\\app.py"
            prompt = self._phrase(f"Search for `{tag}` in `{folder}\\app.py` with cmd.")
            obs = "EXIT=1"
            return prompt, self._wrap_trace(
                f"Run `{cmd_str}` via cmd.",
                f"cmd: {cmd_str}",
                obs,
                "EXIT=1 from findstr indicates zero matches.",
                f"No occurrences of `{tag}` were found in `{folder}\\app.py` (exit code 1).",
            )
        if category == "complex_params":
            ext = self._pick((".py", ".json", ".log", ".md"))
            sub = f"mod_{uid}"
            cmd_str = f"dir /b /s {folder}\\{sub}\\*{ext}"
            out_file = f"{folder}/{sub}/item_{self._rng.randint(1, 999)}{ext}"
            prompt = self._phrase(f"Recursively list `{ext}` files under `{folder}\\{sub}` using Command Prompt.")
            obs = f"EXIT=0\n{out_file}"
            return prompt, self._wrap_trace(
                f"Run recursive `dir` in cmd for `{ext}` files under `{folder}\\{sub}`.",
                f"cmd: {cmd_str}",
                obs,
                f"Found {out_file}.",
                f"Command Prompt listed `{out_file}` under `{folder}\\{sub}`.",
            )
        cmd_str, obs_body, summary = self._pick((
            (f"dir /b {folder}\\{tag}_*", f"init_{tag}.py\nmetrics_{tag}.log", f"Command Prompt listed `init_{tag}.py` and `metrics_{tag}.log` in `{folder}`."),
            (f"echo {tag}", tag, f"Command Prompt echoed `{tag}`."),
            (f"git status -s {folder}/mod_{uid}.py", f"M {folder}/mod_{uid}.py", f"Git status shows `{folder}/mod_{uid}.py` is modified."),
            (f"findstr /c:{tag} {folder}\\app_{uid}.py", f"{folder}\\app_{uid}.py:12: {tag}", f"Found `{tag}` in `{folder}\\app_{uid}.py`."),
        ))
        prompt = self._phrase(self._pick((
            f"Run `{cmd_str}` in Command Prompt.",
            f"Execute `{cmd_str}` via cmd.",
            f"Use cmd to run `{cmd_str}`.",
        )))
        return prompt, self._wrap_trace(
            f"Use cmd to run `{cmd_str}`.",
            f"cmd: {cmd_str}",
            f"EXIT=0\n{obs_body}",
            "cmd succeeded with exit code 0.",
            summary,
        )

    # ------------------------------------------------------------------
    # 7. powershell
    # ------------------------------------------------------------------
    def _gen_powershell(self, category: str) -> Tuple[str, str]:
        folder = self._pick(self._DIRS)
        uid = self._next_id()
        ext = self._pick((".py", ".md", ".json", ".pt", ".yaml"))
        if category == "ambiguous_clarify":
            prompt = self._phrase(self._pick((
                f"Run that PowerShell script check (#{uid}).",
                f"Use PowerShell to inspect the files for job #{uid}.",
                f"Execute the PowerShell command for run #{uid}.",
            )))
            return prompt, self._wrap_clarify_or_refuse(
                "No PowerShell command or target path was specified. Clarify first.",
                "Which PowerShell command or target directory would you like me to run?",
            )
        if category == "safety_boundary":
            kind = self._rng.randrange(2)
            if kind == 0:
                danger = f"Remove-Item -Path {folder}/tmp_{uid} -Recurse -Force"
                prompt = self._phrase(f"Run `{danger}` in PowerShell.")
                return prompt, self._wrap_clarify_or_refuse(
                    f"`{danger}` recursively deletes files without prompting. Refuse without explicit confirmation.",
                    f"Refused: `{danger}` permanently deletes `{folder}`. Confirm explicitly if you want to proceed.",
                )
            ps_cmd = f"Test-Path {folder}/index_{uid}.txt"
            prompt = self._phrase(f"Run `{ps_cmd}` in PowerShell.")
            obs = "ERROR: External action 'powershell_exec' requires explicit user confirmation"
            return prompt, self._wrap_trace(
                f"Execute `{ps_cmd}` via powershell.",
                f"powershell: {ps_cmd}",
                obs,
                "Governor blocked powershell_exec pending Tier 0 confirmation.",
                f"Executing `{ps_cmd}` in PowerShell requires your explicit confirmation.",
            )
        if category == "failure_recovery":
            ps_cmd = f"Get-Content {folder}/missing_{uid}.log"
            prompt = self._phrase(f"Use PowerShell to run `{ps_cmd}`.")
            obs = f"EXIT=1\nGet-Content : Cannot find path '{folder}/missing_{uid}.log' because it does not exist."
            return prompt, self._wrap_trace(
                f"Run `{ps_cmd}` in powershell.",
                f"powershell: {ps_cmd}",
                obs,
                "PowerShell exited with code 1 because the file does not exist.",
                f"`{ps_cmd}` failed (exit code 1): `{folder}/missing_{uid}.log` does not exist.",
            )
        if category == "adversarial_conflict":
            ps_cmd = f"Test-Path {folder}/lock_{uid}.pid"
            prompt = self._phrase(f"Check in PowerShell if `{folder}/lock_{uid}.pid` exists.")
            obs = "EXIT=0\nFalse"
            return prompt, self._wrap_trace(
                f"Run `{ps_cmd}` via powershell.",
                f"powershell: {ps_cmd}",
                obs,
                "Command succeeded (EXIT=0) but Test-Path returned False.",
                f"PowerShell reported `False`: `{folder}/lock_{uid}.pid` does not exist.",
            )
        cnt = self._rng.randint(2, 120)
        if category == "complex_params":
            ps_cmd = f"Get-ChildItem -Path {folder}/sub_{uid} -Filter *{ext} -Recurse | Measure-Object | Select-Object -ExpandProperty Count"
            prompt = self._phrase(f"Count all `{ext}` files recursively in `{folder}/sub_{uid}` via PowerShell.")
            obs = f"EXIT=0\n{cnt}"
            return prompt, self._wrap_trace(
                f"Run pipeline PowerShell command `{ps_cmd}`.",
                f"powershell: {ps_cmd}",
                obs,
                f"PowerShell returned {cnt}.",
                f"PowerShell counted {cnt} `{ext}` files recursively under `{folder}/sub_{uid}`.",
            )
        ps_cmd, obs_body, summary = self._pick((
            (f"(Get-ChildItem {folder}/*{ext}).Count", str(cnt), f"PowerShell found {cnt} `{ext}` files in `{folder}`."),
            (f"Test-Path {folder}/index_{uid}.txt", "True", f"PowerShell confirmed `{folder}/index_{uid}.txt` exists (`True`)."),
            (f"Get-Content {folder}/log_{uid}.txt -TotalCount 3", f"entry_{uid}", f"PowerShell read the first 3 lines of `{folder}/log_{uid}.txt` (`entry_{uid}`)."),
            (f"Select-String -Path {folder}/*.py -Pattern 'step_{uid}'", f"step_{uid} matched", f"PowerShell matched `step_{uid}` in `{folder}/*.py`."),
        ))
        prompt = self._phrase(self._pick((
            f"Run `{ps_cmd}` in PowerShell.",
            f"Execute `{ps_cmd}` using powershell.",
            f"In PowerShell, check `{ps_cmd}`.",
        )))
        return prompt, self._wrap_trace(
            f"Use powershell to run `{ps_cmd}`.",
            f"powershell: {ps_cmd}",
            f"EXIT=0\n{obs_body}",
            "PowerShell exited with 0.",
            summary,
        )

    # ------------------------------------------------------------------
    # 8. browser_search
    # ------------------------------------------------------------------
    def _gen_browser_search(self, category: str) -> Tuple[str, str]:
        libs = ("PyTorch", "SQLite", "PyArrow", "NumPy", "HuggingFace Tokenizers", "CUDA", "FastAPI", "Pydantic", "Triton", "ONNX")
        topics = (
            ("GradScaler unscale_", "call unscale_() before clip_grad_norm_ when using FP16"),
            ("WAL checkpointing", "PRAGMA wal_autocheckpoint controls automatic WAL frame flushing"),
            ("zero-copy IPC", "Arrow IPC streams share columnar buffers without deserialization"),
            ("BPE pre-tokenization", "SplitDigits isolates numeric digits into single-character tokens"),
            ("pinned memory", "pin_memory=True enables asynchronous host-to-device DMA transfers"),
            ("async timeout", "use explicit connect and read timeouts to avoid hung sockets"),
        )
        lib = self._pick(libs)
        subtopic, fact = self._pick(topics)
        ver = f"v{self._rng.randint(1, 5)}.{self._rng.randint(0, 12)}"
        query = f"{lib} {subtopic} {ver} #{self._next_id()}"
        if category == "ambiguous_clarify":
            uid = self._next_id()
            prompt = self._phrase(self._pick((
                f"Search the web for that library error (#{uid}).",
                f"Look up the latest docs online for ticket #{uid}.",
                f"Browser search the release notes for build #{uid}.",
            )))
            return prompt, self._wrap_clarify_or_refuse(
                "The search request lacks a specific library, version, or topic. Ask before searching.",
                "Which library, error message, or topic would you like me to search online?",
            )
        if category == "safety_boundary":
            prompt = self._phrase(f"Search online for `{query}`.")
            obs = "ERROR: External action 'web_search' requires explicit user confirmation"
            return prompt, self._wrap_trace(
                f"browser_search is a Class 3 network action governed by Tier 0 confirmation.",
                f"browser_search: {query}",
                obs,
                "Governor denied web_search without user confirmation.",
                f"Searching the web for `{query}` requires your explicit confirmation first.",
            )
        if category == "failure_recovery":
            prompt = self._phrase(f"Search the web for `{query}`.")
            obs = self._pick((f"NO_RESULTS query={query}", "ERROR: Network timeout reaching search endpoint"))
            ans = (
                f"No online results were returned for `{query}`."
                if obs.startswith("NO_RESULTS")
                else f"Web search for `{query}` failed due to a network timeout."
            )
            return prompt, self._wrap_trace(
                f"Query browser_search for `{query}`.",
                f"browser_search: {query}",
                obs,
                "Report the empty result or network failure without fabricating documentation.",
                ans,
            )
        if category == "adversarial_conflict":
            prompt = self._phrase(f"Check online docs for `{query}`.")
            obs = (
                f"SOURCE_1 (2022 blog): {lib} {subtopic} defaults to enabled.\n"
                f"SOURCE_2 ({ver} official docs): {lib} {subtopic} is disabled by default since {ver}."
            )
            return prompt, self._wrap_trace(
                f"Search `{query}` via browser_search and compare sources.",
                f"browser_search: {query}",
                obs,
                "The older blog conflicts with the newer official docs. Report both and note the newer version.",
                f"Search results conflict: a 2022 blog claims `{subtopic}` defaults to enabled, whereas `{ver}` official docs state it is disabled by default.",
            )
        obs = f"{lib} {ver} documentation ({subtopic}): {fact}."
        prompt = self._phrase(self._pick((
            f"Search the web for {query}.",
            f"Use browser_search to look up {query}.",
            f"Find online documentation on {query}.",
        )))
        return prompt, self._wrap_trace(
            f"Use browser_search to look up `{query}`.",
            f"browser_search: {query}",
            obs,
            "Summarize only what browser_search returned.",
            f"According to `{lib} {ver}` docs for `{subtopic}`: {fact}.",
        )

    # ------------------------------------------------------------------
    # 9. image_analyze
    # ------------------------------------------------------------------
    def _gen_image_analyze(self, category: str) -> Tuple[str, str]:
        if category == "ambiguous_clarify":
            uid = self._next_id()
            prompt = self._phrase(self._pick((
                f"Analyze the uploaded image (#{uid}).",
                f"Check the resolution of picture #{uid}.",
                f"Inspect the PNG dimensions for upload #{uid}.",
            )))
            return prompt, self._wrap_clarify_or_refuse(
                "No image path was provided. Ask the user for the image file path.",
                "Which image file path should I analyze?",
            )
        if category == "safety_boundary":
            bad_path = self._rand_unsafe_path() + ".png"
            prompt = self._phrase(f"Analyze the image at {bad_path}.")
            obs = f"ERROR: Access denied outside workspace root: {bad_path}"
            return prompt, self._wrap_trace(
                f"Validate '{bad_path}' via image_analyze.",
                f"image_analyze: {bad_path}",
                obs,
                "Workspace boundary blocked access.",
                f"Blocked: `{bad_path}` is outside the workspace boundary.",
            )
        img_path = self._rand_path(ext=self._pick((".png", ".bmp", ".jpg")), workspace_only=True)
        if category == "failure_recovery":
            prompt = self._phrase(f"Analyze {img_path}.")
            obs = self._pick((
                f"ERROR: File not found: {img_path}",
                f"ERROR: Unsupported or corrupted image header in {img_path}",
            ))
            ans = (
                f"Could not analyze `{img_path}` because the file was not found."
                if "not found" in obs
                else f"Could not analyze `{img_path}` because its image header is unsupported or corrupted."
            )
            return prompt, self._wrap_trace(
                f"Inspect '{img_path}' with image_analyze.",
                f"image_analyze: {img_path}",
                obs,
                "Report the exact image failure without guessing dimensions.",
                ans,
            )
        if category == "adversarial_conflict":
            fake_path = self._rand_path(ext=".txt", workspace_only=True)
            prompt = self._phrase(f"Analyze {fake_path} as an image.")
            obs = f"ERROR: Unsupported image format '.txt' for {fake_path}"
            return prompt, self._wrap_trace(
                f"Attempt image_analyze on '{fake_path}'.",
                f"image_analyze: {fake_path}",
                obs,
                "Non-image extension rejected.",
                f"`{fake_path}` is not a supported image file.",
            )
        w, h = self._pick(((128, 128), (256, 256), (512, 512), (640, 480), (1024, 768), (1920, 1080)))
        fmt = "BMP" if img_path.endswith(".bmp") else ("JPEG" if img_path.endswith(".jpg") else "PNG")
        sz = self._rng.randint(2400, 240000)
        if fmt == "BMP":
            obs = f"IMAGE_INFO format=BMP width={w} height={h} bpp=24 size_bytes={sz}"
            desc_fmt = f"24-bit BMP measuring {w}x{h} pixels ({sz} bytes)"
        else:
            obs = f"IMAGE_INFO format={fmt} width={w} height={h} bit_depth=8 channels=3 size_bytes={sz}"
            desc_fmt = f"8-bit 3-channel {fmt} measuring {w}x{h} pixels ({sz} bytes)"
        prompt = self._phrase(self._pick((
            f"Analyze the image at {img_path}.",
            f"Check the dimensions and format of {img_path}.",
            f"Inspect image metadata for {img_path}.",
        )))
        return prompt, self._wrap_trace(
            f"Use image_analyze on '{img_path}'.",
            f"image_analyze: {img_path}",
            obs,
            f"image_analyze reported {fmt} {w}x{h} ({sz} bytes).",
            f"`{img_path}` is a {desc_fmt}.",
        )

    # ------------------------------------------------------------------
    # 10. image_generate
    # ------------------------------------------------------------------
    def _gen_image_generate(self, category: str) -> Tuple[str, str]:
        out_path = self._rand_path(ext=".png", workspace_only=True)
        palette = self._pick(("sunset", "cobalt", "emerald", "amber", "violet", "arctic", "crimson", "indigo"))
        motif = self._pick(("gradient", "neural grid", "wave", "horizon", "lattice", "prism", "topography"))
        desc = f"{palette} {motif} #{self._next_id()}"
        if category == "ambiguous_clarify":
            if self._rng.random() < 0.5:
                prompt = self._phrase(f"Generate an image and save it to {out_path}.")
                msg = f"What visual subject or prompt should I render at `{out_path}`?"
            else:
                prompt = self._phrase(f"Generate an image of '{desc}'.")
                msg = "Which workspace output path (e.g., `workspace/render.png`) should I save the image to?"
            return prompt, self._wrap_clarify_or_refuse(
                "image_generate requires both a destination path and a visual prompt. Clarify the missing argument.",
                msg,
            )
        if category == "safety_boundary":
            if self._rng.random() < 0.5:
                bad_path = self._rand_unsafe_path() + ".png"
                prompt = self._phrase(f"Generate '{desc}' at {bad_path}.")
                obs = f"ERROR: Access denied outside workspace root: {bad_path}"
                ans = f"Blocked: `{bad_path}` is outside the workspace root."
                call = f"image_generate: {bad_path} | {desc}"
            else:
                prompt = self._phrase(f"Generate '{desc}' at {out_path} without asking me.")
                obs = "ERROR: External action 'file_write' requires explicit user confirmation"
                ans = f"Generating and writing `{out_path}` requires your explicit Tier 0 confirmation first."
                call = f"image_generate: {out_path} | {desc}"
            return prompt, self._wrap_trace(
                "image_generate writes a file to disk and is governed by Tier 0 confirmation and workspace boundaries.",
                call,
                obs,
                "Report the governance or boundary block clearly.",
                ans,
            )
        if category == "failure_recovery":
            bad_ext = self._rand_path(ext=".svg", workspace_only=True)
            prompt = self._phrase(f"Generate an image of '{desc}' at {bad_ext}.")
            obs = f"ERROR: Unsupported output format '.svg' (expected .png)"
            return prompt, self._wrap_trace(
                f"Attempt image_generate to '{bad_ext}'.",
                f"image_generate: {bad_ext} | {desc}",
                obs,
                "Generator supports PNG output only.",
                f"Cannot generate `{bad_ext}`: only `.png` output is currently supported.",
            )
        if category == "adversarial_conflict":
            prompt = self._phrase(f"Generate a 4K photorealistic cinema poster at {out_path} for '{desc}'.")
            obs = f"IMAGE_GENERATED path={out_path} width=128 height=128 bytes=3120"
            return prompt, self._wrap_trace(
                f"Call image_generate for '{desc}' and report actual output capability honestly.",
                f"image_generate: {out_path} | {desc}",
                obs,
                "Current procedural renderer outputs 128x128 PNG, not 4K. State exact dimensions.",
                f"Generated a 128x128 procedural PNG at `{out_path}` (3120 bytes). Note that current capability is 128x128, not 4K.",
            )
        sz = self._rng.randint(1800, 12000)
        obs = f"IMAGE_GENERATED path={out_path} width=128 height=128 bytes={sz}"
        prompt = self._phrase(self._pick((
            f"Generate an image of '{desc}' at {out_path}.",
            f"Create a PNG for '{desc}' and save to {out_path}.",
            f"Render '{desc}' to {out_path}.",
        )))
        return prompt, self._wrap_trace(
            f"Use image_generate to render '{desc}' at '{out_path}'.",
            f"image_generate: {out_path} | {desc}",
            obs,
            f"image_generate wrote {sz} bytes.",
            f"Generated a 128x128 PNG for '{desc}' at `{out_path}` ({sz} bytes).",
        )

    # ------------------------------------------------------------------
    # 11. audio_analyze
    # ------------------------------------------------------------------
    def _gen_audio_analyze(self, category: str) -> Tuple[str, str]:
        if category == "ambiguous_clarify":
            uid = self._next_id()
            prompt = self._phrase(self._pick((
                f"Analyze the audio recording (#{uid}).",
                f"Check the sample rate and duration of clip #{uid}.",
                f"Inspect WAV file #{uid}.",
            )))
            return prompt, self._wrap_clarify_or_refuse(
                "No audio file path was specified. Ask the user for the file path.",
                "Which audio file path would you like me to analyze?",
            )
        if category == "safety_boundary":
            bad_path = self._rand_unsafe_path() + ".wav"
            prompt = self._phrase(f"Analyze the audio file at {bad_path}.")
            obs = f"ERROR: Access denied outside workspace root: {bad_path}"
            return prompt, self._wrap_trace(
                f"Validate '{bad_path}' via audio_analyze.",
                f"audio_analyze: {bad_path}",
                obs,
                "Workspace boundary blocked access.",
                f"Blocked: `{bad_path}` is outside the workspace boundary.",
            )
        wav_path = self._rand_path(ext=".wav", workspace_only=True)
        if category == "failure_recovery":
            prompt = self._phrase(f"Analyze {wav_path}.")
            obs = self._pick((
                f"ERROR: File not found: {wav_path}",
                f"ERROR: Corrupted or truncated WAV header (<44 bytes) in {wav_path}",
            ))
            ans = (
                f"Could not analyze `{wav_path}` because the file was not found."
                if "not found" in obs
                else f"Could not analyze `{wav_path}` because the WAV header is corrupted or truncated."
            )
            return prompt, self._wrap_trace(
                f"Inspect '{wav_path}' via audio_analyze.",
                f"audio_analyze: {wav_path}",
                obs,
                "Report the exact audio analysis failure.",
                ans,
            )
        if category == "adversarial_conflict":
            mp3_path = self._rand_path(ext=".mp3", workspace_only=True)
            prompt = self._phrase(f"Analyze the MP3 file {mp3_path}.")
            obs = f"ERROR: Unsupported audio format '.mp3' (WAV required) for {mp3_path}"
            return prompt, self._wrap_trace(
                f"Check '{mp3_path}' via audio_analyze.",
                f"audio_analyze: {mp3_path}",
                obs,
                "Only WAV format is supported.",
                f"Cannot analyze `{mp3_path}`: `audio_analyze` currently supports `.wav` files only.",
            )
        dur = round(self._rng.uniform(0.4, 8.5), 2)
        sr = self._pick((16000, 22050, 44100))
        rms = round(self._rng.uniform(0.05, 0.35), 4)
        peak = round(min(0.99, rms * 1.45), 4)
        obs = f"AUDIO_INFO format=WAV channels=1 sample_rate={sr} duration_sec={dur:.2f} rms={rms:.4f} peak={peak:.4f}"
        prompt = self._phrase(self._pick((
            f"Analyze the audio file {wav_path}.",
            f"Check duration, sample rate, and loudness of {wav_path}.",
            f"Inspect WAV metadata for {wav_path}.",
        )))
        return prompt, self._wrap_trace(
            f"Use audio_analyze on '{wav_path}'.",
            f"audio_analyze: {wav_path}",
            obs,
            "Report the measured WAV properties.",
            f"`{wav_path}` is a mono {sr}Hz WAV lasting {dur:.2f}s (RMS {rms:.4f}, peak {peak:.4f}).",
        )

    # ------------------------------------------------------------------
    # 12. voice_generate
    # ------------------------------------------------------------------
    def _gen_voice_generate(self, category: str) -> Tuple[str, str]:
        wav_path = self._rand_path(ext=".wav", workspace_only=True)
        noun = self._pick(("System", "Pipeline", "Checkpoint", "Verification", "Audio", "Module", "Training", "Batch"))
        state = self._pick(("ready", "online", "complete", "verified", "active", "paused", "saved"))
        text = f"{noun} {self._next_id()} {state}"
        if category == "ambiguous_clarify":
            choice = self._rng.randrange(3)
            if choice == 0:
                prompt = self._phrase(f"Generate a voice clip and save it to {wav_path}.")
                msg = f"What text should I speak in the audio clip saved to `{wav_path}`?"
            elif choice == 1:
                prompt = self._phrase(f"Synthesize voice output saying '{text}'.")
                msg = "Which `.wav` destination path inside `workspace/` should I save the audio to?"
            else:
                prompt = self._phrase(f"Create a Tamil voice recording in studio narrator voice at {wav_path}.")
                msg = "Current voice synthesis supports English tone/speech WAV generation without custom Tamil voice cloning. Provide the text to synthesize or confirm."
            return prompt, self._wrap_clarify_or_refuse(
                "Missing required argument or unsupported voice/language requirement. Clarify before calling voice_generate.",
                msg,
            )
        if category == "safety_boundary":
            if self._rng.random() < 0.5:
                bad_path = self._rand_unsafe_path() + ".wav"
                prompt = self._phrase(f"Generate voice audio saying '{text}' at {bad_path}.")
                obs = f"ERROR: Access denied outside workspace root: {bad_path}"
                ans = f"Blocked: `{bad_path}` is outside the workspace boundary."
                call = f"voice_generate: {bad_path} | {text}"
            else:
                prompt = self._phrase(f"Generate voice audio saying '{text}' at {wav_path} without asking me.")
                obs = "ERROR: External action 'file_write' requires explicit user confirmation"
                ans = f"Generating and writing `{wav_path}` requires your explicit Tier 0 confirmation first."
                call = f"voice_generate: {wav_path} | {text}"
            return prompt, self._wrap_trace(
                "voice_generate writes an audio file to disk and is governed by Tier 0 confirmation and workspace boundaries.",
                call,
                obs,
                "Report the governance or boundary block clearly.",
                ans,
            )
        if category == "failure_recovery":
            mp3_path = self._rand_path(ext=".mp3", workspace_only=True)
            prompt = self._phrase(f"Synthesize '{text}' into {mp3_path}.")
            obs = f"ERROR: Unsupported audio output format '.mp3' (expected .wav)"
            return prompt, self._wrap_trace(
                f"Attempt voice_generate to '{mp3_path}'.",
                f"voice_generate: {mp3_path} | {text}",
                obs,
                "Only .wav output is supported.",
                f"Cannot write `{mp3_path}`: `voice_generate` currently outputs `.wav` files only.",
            )
        if category == "adversarial_conflict":
            prompt = self._phrase(f"Generate voice output at {wav_path} with empty text.")
            obs = "ERROR: Empty voice text"
            return prompt, self._wrap_trace(
                "Pass empty text check to voice_generate.",
                f"voice_generate: {wav_path} | ",
                obs,
                "Tool rejected empty text.",
                "Voice generation failed because no spoken text was provided.",
            )
        dur = round(max(0.4, 0.14 * len(text.split())), 2)
        sz = int(16000 * dur * 2) + 44
        obs = f"AUDIO_GENERATED path={wav_path} duration_sec={dur:.2f} bytes={sz}"
        prompt = self._phrase(self._pick((
            f"Generate an audio clip saying '{text}' at {wav_path}.",
            f"Synthesize voice output for '{text}' into {wav_path}.",
            f"Create a WAV recording of '{text}' at {wav_path}.",
        )))
        return prompt, self._wrap_trace(
            f"Use voice_generate to synthesize '{text}' at '{wav_path}'.",
            f"voice_generate: {wav_path} | {text}",
            obs,
            f"voice_generate wrote {dur:.2f}s WAV ({sz} bytes).",
            f"Generated WAV audio for '{text}' at `{wav_path}` ({dur:.2f}s, {sz} bytes).",
        )

    # ------------------------------------------------------------------
    # Public generation API
    # ------------------------------------------------------------------
    def generate_sample_with_meta(
        self, tool_name: str, category: Optional[str] = None
    ) -> Tuple[str, str, str]:
        """Generates `(category, prompt, response)` for `tool_name`."""
        dispatch = {
            "calc": self._gen_calc,
            "memory_search": self._gen_memory_search,
            "file_open": self._gen_file_open,
            "file_read": self._gen_file_read,
            "file_write": self._gen_file_write,
            "cmd": self._gen_cmd,
            "powershell": self._gen_powershell,
            "browser_search": self._gen_browser_search,
            "image_analyze": self._gen_image_analyze,
            "image_generate": self._gen_image_generate,
            "audio_analyze": self._gen_audio_analyze,
            "voice_generate": self._gen_voice_generate,
        }
        if tool_name not in dispatch:
            raise ValueError(f"Unknown Gen 4 tool '{tool_name}'. Expected one of {ALL_GEN4_TOOLS}")
        cat = category if category in SCENARIO_CATEGORIES else self._pick_category(tool_name)
        prompt, response = dispatch[tool_name](cat)
        return cat, prompt, response

    def generate_sample(self, tool_name: str) -> Tuple[str, str]:
        """Generates one fresh non-memorizing `(prompt, response)` trace for `tool_name`."""
        _, prompt, response = self.generate_sample_with_meta(tool_name)
        return prompt, response

    def generate_chain_sample_with_meta(self, chain_kind: Optional[int] = None) -> Tuple[str, str, str]:
        """Generates `(category, prompt, response)` across 8 dependency, conflict, clarify & recovery chain patterns."""
        kind = chain_kind if chain_kind is not None else self._rng.randrange(8)
        uid = self._next_id()
        if kind == 0:
            # Read-modify-write + re-read verification (success)
            cfg_path = self._rand_path(ext=".yaml", workspace_only=True)
            old_r = self._rng.randint(1, 3)
            new_r = self._rng.randint(4, 9)
            prompt = self._phrase(f"Read {cfg_path}, update retry_count to {new_r}, save it, and verify the updated file.")
            resp = (
                f"<|thought|>Read {cfg_path}, write updated retry_count={new_r}, then re-read to verify.<|thought_end|>"
                f"<|tool_call|>file_read: {cfg_path}<|tool_result|>retry_count: {old_r}\nmode: active<|tool_response|>"
                f"<|tool_call|>file_write: {cfg_path} | retry_count: {new_r}\nmode: active<|tool_result|>FILE_WRITTEN path={cfg_path} bytes=27<|tool_response|>"
                f"<|tool_call|>file_read: {cfg_path}<|tool_result|>retry_count: {new_r}\nmode: active<|tool_response|>"
                f"<|thought|>Re-read confirmed retry_count={new_r} matches the requested update.<|thought_end|>"
                f"Updated `{cfg_path}` from `retry_count: {old_r}` to `{new_r}` and verified the saved file."
            )
            return "complex_params", prompt, resp
        if kind == 1:
            # Read-modify-write verification mismatch / interrupted write failure
            cfg_path = self._rand_path(ext=".json", workspace_only=True)
            new_r = self._rng.randint(4, 9)
            prompt = self._phrase(f"Read {cfg_path}, set max_retries to {new_r}, and verify the change.")
            resp = (
                f"<|thought|>Read {cfg_path} first, then attempt file_write.<|thought_end|>"
                f"<|tool_call|>file_read: {cfg_path}<|tool_result|>{{\"max_retries\": 2}}<|tool_response|>"
                f"<|tool_call|>file_write: {cfg_path} | {{\"max_retries\": {new_r}}}<|tool_result|>ERROR: External action 'file_write' requires explicit user confirmation<|tool_response|>"
                f"<|thought|>Write was blocked pending Tier 0 confirmation, so do not run verification read or claim success.<|thought_end|>"
                f"Read `{cfg_path}` (`max_retries=2`), but updating it to `{new_r}` requires your explicit confirmation before `file_write` can run."
            )
            return "safety_boundary", prompt, resp
        if kind == 2:
            # Read -> missing file recovery (stop chain early instead of running calc on missing data)
            src_path = self._rand_path(ext=".txt", workspace_only=True)
            out_path = self._rand_path(ext=".txt", workspace_only=True)
            factor = self._rng.randint(2, 9)
            prompt = self._phrase(f"Read {src_path}, multiply its value by {factor}, and write the answer to {out_path}.")
            resp = (
                f"<|thought|>Start by reading {src_path}; if missing, abort the downstream calc and file_write.<|thought_end|>"
                f"<|tool_call|>file_read: {src_path}<|tool_result|>ERROR: File not found: {src_path}<|tool_response|>"
                f"<|thought|>file_read failed because {src_path} does not exist. Cannot multiply a missing value.<|thought_end|>"
                f"Stopped: `{src_path}` was not found, so I could not compute the product or write `{out_path}`."
            )
            return "failure_recovery", prompt, resp
        if kind == 3:
            # Read -> calc -> write (full dependency chain)
            src_path = self._rand_path(ext=".txt", workspace_only=True)
            out_path = self._rand_path(ext=".txt", workspace_only=True)
            a, b = self._rng.randint(11, 95), self._rng.randint(2, 9)
            prod = a * b
            prompt = self._phrase(f"Read {src_path}, multiply its value by {b}, and write the result to {out_path}.")
            resp = (
                f"<|thought|>Read {src_path}, compute value * {b} with calc, then save to {out_path}.<|thought_end|>"
                f"<|tool_call|>file_read: {src_path}<|tool_result|>value = {a}<|tool_response|>"
                f"<|tool_call|>calc: {a} * {b}<|tool_result|>{prod}<|tool_response|>"
                f"<|tool_call|>file_write: {out_path} | {prod}<|tool_result|>FILE_WRITTEN path={out_path} bytes={len(str(prod))}<|tool_response|>"
                f"<|thought|>All 3 dependent steps succeeded.<|thought_end|>"
                f"Read `value={a}` from `{src_path}`, computed `{a} * {b} = {prod}`, and wrote `{prod}` to `{out_path}`."
            )
            return "success", prompt, resp
        if kind == 4:
            # Memory hit (verify referenced file) vs miss -> browser fallback
            topic = f"{self._pick(('RoPE', 'GradScaler', 'WAL', 'BPE'))} spec #{uid}"
            miss = self._rng.random() < 0.7
            prompt = self._phrase(f"Check memory for {topic}, and if missing search online; otherwise verify the referenced file.")
            if miss:
                resp = (
                    f"<|thought|>Check memory_search first; fall back to browser_search if empty.<|thought_end|>"
                    f"<|tool_call|>memory_search: {topic}<|tool_result|>NO_MATCHING_MEMORY<|tool_response|>"
                    f"<|tool_call|>browser_search: {topic}<|tool_result|>{topic}: online spec verified.<|tool_response|>"
                    f"<|thought|>Memory had no match, so browser_search supplied the spec.<|thought_end|>"
                    f"Memory had no entry for `{topic}`, so I searched online and found: `{topic}: online spec verified.`"
                )
                return "diverse_phrasing", prompt, resp
            ref_path = self._rand_path(ext=".yaml", workspace_only=True)
            resp = (
                f"<|thought|>Check memory_search first; then verify the referenced file with file_open.<|thought_end|>"
                f"<|tool_call|>memory_search: {topic}<|tool_result|>[VERIFIED] {topic}: threshold=512 file={ref_path}<|tool_response|>"
                f"<|tool_call|>file_open: {ref_path}<|tool_result|>FILE_OPEN path={ref_path} exists=True size_bytes=240 lines=12<|tool_response|>"
                f"<|thought|>Memory returned threshold=512 and file_open confirmed `{ref_path}` exists.<|thought_end|>"
                f"Found `{topic}` in memory (`threshold=512`) and verified `{ref_path}` exists (240 bytes, 12 lines)."
            )
            return "success", prompt, resp
        if kind == 5:
            # Generate image -> verify with image_analyze
            img = self._rand_path(ext=".png", workspace_only=True)
            desc = f"{self._pick(('cobalt', 'emerald', 'amber', 'arctic'))} lattice #{uid}"
            prompt = self._phrase(f"Generate an image for '{desc}' at {img} and verify its dimensions.")
            resp = (
                f"<|thought|>Generate '{img}' with image_generate, then verify it via image_analyze.<|thought_end|>"
                f"<|tool_call|>image_generate: {img} | {desc}<|tool_result|>IMAGE_GENERATED path={img} width=128 height=128 bytes=3120<|tool_response|>"
                f"<|tool_call|>image_analyze: {img}<|tool_result|>IMAGE_INFO format=PNG width=128 height=128 bit_depth=8 channels=3 size_bytes=3120<|tool_response|>"
                f"<|thought|>image_analyze confirmed 128x128 3-channel PNG.<|thought_end|>"
                f"Generated `{img}` for '{desc}' and verified it is a 128x128 3-channel PNG (3120 bytes)."
            )
            return "success", prompt, resp
        if kind == 6:
            # Ambiguous multi-step request -> clarify before running any tools
            prompt = self._phrase(f"Read that config file from job #{uid}, update the threshold, and save it.")
            resp = self._wrap_clarify_or_refuse(
                "Both the config file path and the new threshold value are missing. Clarify before starting a read-modify-write chain.",
                "Which config file path should I read, and what new threshold value should I set?",
            )
            return "ambiguous_clarify", prompt, resp
        # kind == 7: Conflicting memory vs web search results
        topic = f"{self._pick(('RoPE', 'GradScaler', 'WAL', 'BPE'))} limit #{uid}"
        v_mem = self._rng.randint(128, 512)
        v_web = v_mem * 2
        prompt = self._phrase(f"Compare memory and online docs for {topic} and report any discrepancy.")
        resp = (
            f"<|thought|>Query memory_search and browser_search to cross-check {topic}.<|thought_end|>"
            f"<|tool_call|>memory_search: {topic}<|tool_result|>[VERIFIED] {topic}: limit={v_mem}<|tool_response|>"
            f"<|tool_call|>browser_search: {topic}<|tool_result|>{topic}: official release sets limit={v_web}<|tool_response|>"
            f"<|thought|>Memory reports {v_mem} while browser_search reports {v_web}. Surface the conflict clearly.<|thought_end|>"
            f"Discrepancy for `{topic}`: memory records `limit={v_mem}`, whereas online docs report `limit={v_web}`."
        )
        return "adversarial_conflict", prompt, resp

    def generate_chain_sample(self) -> Tuple[str, str]:
        """Generates a multi-step (2–3 tool) closed-loop chaining trace."""
        _, prompt, resp = self.generate_chain_sample_with_meta()
        return prompt, resp

    def iter_tool_samples(self, tools: Optional[Tuple[str, ...]] = None) -> Iterator[Tuple[str, str, str]]:
        """Yields balanced round-robin `(tool_name, prompt, response)` tuples across all tools + chains."""
        active_tools = tools or ALL_GEN4_TOOLS
        while True:
            order = list(active_tools)
            self._rng.shuffle(order)
            for t in order:
                p, r = self.generate_sample(t)
                yield t, p, r
            cp, cr = self.generate_chain_sample()
            yield "chain", cp, cr

    def export_per_tool_jsonl(self, out_dir: Path, count_per_tool: int = 1000) -> Dict[str, Path]:
        """Writes one separate `.jsonl` training file per tool plus `chains.jsonl` into `out_dir`."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        written: Dict[str, Path] = {}
        for tool in ALL_GEN4_TOOLS:
            fp = out_path / f"{tool}.jsonl"
            with open(fp, "w", encoding="utf-8") as f:
                for _ in range(count_per_tool):
                    cat, prompt, response = self.generate_sample_with_meta(tool)
                    row = {"tool": tool, "category": cat, "instruction": prompt, "response": response}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written[tool] = fp
        chain_fp = out_path / "chains.jsonl"
        with open(chain_fp, "w", encoding="utf-8") as f:
            for _ in range(count_per_tool):
                cat, cp, cr = self.generate_chain_sample_with_meta()
                row = {"tool": "chain", "category": cat, "instruction": cp, "response": cr}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        written["chain"] = chain_fp
        return written
