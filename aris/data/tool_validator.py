"""
AR.I.S — Automated Tool Dataset Quality Validator (Gen 4)
Purpose:
  Validates per-tool and chain `.jsonl` datasets before training or scaling:
    - Sequential non-nested tag structure (<|thought|>...<|thought_end|>, <|tool_call|>...<|tool_result|>...<|tool_response|>)
    - Tool contract compliance against `TOOL_CONTRACTS` (non-empty args, both sides of `|` non-empty)
    - Clarification integrity (`ambiguous_clarify` must not emit `<|tool_call|>`)
    - Multi-step chain call count enforcement
    - Instruction uniqueness & scenario distribution gates (failure, safety, clarify)
    - Anti-boilerplate checks (blocks repeated canned search/memory strings)
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from aris.data.tool_curriculum import ALL_GEN4_TOOLS, TOOL_CONTRACTS


_BANNED_BOILERPLATE = (
    "recommends bounded buffers and explicit error checks",
)

_THOUGHT_SPAN_RE = re.compile(r"<\|thought\|>(.*?)<\|thought_end\|>", re.DOTALL)
_CALL_PATTERN = re.compile(r"<\|tool_call\|>(.*?)<\|tool_result\|>(.*?)<\|tool_response\|>", re.DOTALL)
_TAG_SEQ_RE = re.compile(
    r"<\|thought\|>|<\|thought_end\|>|<\|tool_call\|>|<\|tool_result\|>|<\|tool_response\|>"
)


def _check_sequential_tag_order(response: str) -> Optional[str]:
    """Ensures tags are strictly ordered, non-nested, and properly paired."""
    tags = _TAG_SEQ_RE.findall(response)
    if not tags:
        return "missing_tags"
    state = "idle"
    thought_count = 0
    for tag in tags:
        if state == "idle":
            if tag == "<|thought|>":
                state = "in_thought"
                thought_count += 1
            elif tag == "<|tool_call|>":
                state = "in_call"
            else:
                return f"unexpected_tag_in_idle:{tag}"
        elif state == "in_thought":
            if tag == "<|thought_end|>":
                state = "idle"
            else:
                return f"nested_or_unclosed_thought:{tag}"
        elif state == "in_call":
            if tag == "<|tool_result|>":
                state = "in_result"
            else:
                return f"expected_tool_result_got:{tag}"
        elif state == "in_result":
            if tag == "<|tool_response|>":
                state = "idle"
            else:
                return f"expected_tool_response_got:{tag}"
    if state != "idle":
        return f"unclosed_tag_state:{state}"
    if thought_count == 0:
        return "missing_thought_block"
    return None


def validate_trace(
    tool_name: str,
    instruction: str,
    response: str,
    category: Optional[str] = None,
) -> List[str]:
    """Validates a single `(instruction, response)` trace; returns a list of violation strings."""
    errors: List[str] = []
    if not isinstance(instruction, str) or not instruction.strip():
        errors.append("empty_instruction")
    if not isinstance(response, str) or not response.strip():
        errors.append("empty_response")
        return errors

    for b in _BANNED_BOILERPLATE:
        if b in response:
            errors.append(f"banned_boilerplate:{b}")

    order_err = _check_sequential_tag_order(response)
    if order_err is not None:
        errors.append(order_err)

    for tb in _THOUGHT_SPAN_RE.findall(response):
        if not tb.strip():
            errors.append("empty_thought_block")

    n_call = response.count("<|tool_call|>")
    if category == "ambiguous_clarify" and n_call > 0:
        errors.append("clarify_trace_emitted_tool_call")

    calls = _CALL_PATTERN.findall(response)
    if n_call != len(calls):
        errors.append("malformed_tool_call_span")

    if tool_name == "chain":
        if category in ("success", "diverse_phrasing", "complex_params", "adversarial_conflict") and len(calls) < 2:
            errors.append(f"chain_insufficient_steps:{len(calls)}")
        elif category in ("failure_recovery", "safety_boundary") and len(calls) < 1:
            errors.append(f"chain_missing_initial_step:{len(calls)}")
        elif category is None:
            if len(calls) < 1:
                errors.append("chain_zero_tool_calls")
            elif len(calls) < 2 and "ERROR:" not in response:
                errors.append(f"chain_insufficient_steps:{len(calls)}")

    for raw_call, raw_obs in calls:
        if ":" not in raw_call:
            errors.append("missing_tool_colon_separator")
            continue
        called_tool, called_arg = raw_call.split(":", 1)
        called_tool = called_tool.strip()
        arg_clean = called_arg.strip()
        if called_tool not in TOOL_CONTRACTS:
            errors.append(f"unknown_tool:{called_tool}")
            continue
        if tool_name != "chain" and called_tool != tool_name:
            errors.append(f"tool_mismatch:expected={tool_name},got={called_tool}")
        if not arg_clean or arg_clean == "<empty>":
            errors.append(f"empty_tool_argument:{called_tool}")
        if not raw_obs.strip():
            errors.append("empty_tool_observation")
        contract = TOOL_CONTRACTS[called_tool]
        if (
            contract.arg_separator is not None
            and len(contract.required_args) >= 2
            and category != "adversarial_conflict"
        ):
            if contract.arg_separator not in called_arg:
                errors.append(f"missing_arg_separator:{called_tool}")
            else:
                left, right = called_arg.split(contract.arg_separator, 1)
                if not left.strip() or not right.strip():
                    errors.append(f"empty_pipe_side:{called_tool}")

    # Ensure there is non-empty user-facing text after the last tag
    tail = response.split("<|thought_end|>")[-1].split("<|tool_response|>")[-1].strip()
    if not tail:
        errors.append("empty_final_answer")
    return errors


def validate_jsonl_file(
    path: Path,
    expected_tool: Optional[str] = None,
    min_uniqueness_pct: float = 95.0,
) -> Dict[str, Any]:
    """Audits one `.jsonl` file and returns a structured quality report."""
    fp = Path(path)
    total = 0
    valid = 0
    unique_instructions = set()
    unique_observations = set()
    category_counts: Counter = Counter()
    violations_sample: List[Dict[str, Any]] = []

    with open(fp, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            total += 1
            row = json.loads(raw)
            tool = str(row.get("tool", expected_tool or ""))
            cat = row.get("category")
            instr = str(row.get("instruction", ""))
            resp = str(row.get("response", ""))

            unique_instructions.add(instr)
            if cat:
                category_counts[str(cat)] += 1
            for _, obs in _CALL_PATTERN.findall(resp):
                unique_observations.add(obs.strip())

            errs = validate_trace(tool, instr, resp, category=cat)
            if not errs:
                valid += 1
            elif len(violations_sample) < 5:
                violations_sample.append({"line": line_no, "errors": errs})

    uniqueness_pct = (100.0 * len(unique_instructions) / total) if total > 0 else 0.0
    fail_or_safety = category_counts["failure_recovery"] + category_counts["safety_boundary"]
    failure_safety_pct = (100.0 * fail_or_safety / total) if total > 0 else 0.0
    clarify_pct = (100.0 * category_counts["ambiguous_clarify"] / total) if total > 0 else 0.0

    passed = (
        total > 0
        and valid == total
        and uniqueness_pct >= min_uniqueness_pct
        and failure_safety_pct >= 10.0
        and clarify_pct >= 5.0
    )
    return {
        "file": str(fp),
        "tool": expected_tool,
        "total": total,
        "valid": valid,
        "invalid": total - valid,
        "unique_instructions": len(unique_instructions),
        "uniqueness_pct": round(uniqueness_pct, 2),
        "unique_observations": len(unique_observations),
        "failure_safety_pct": round(failure_safety_pct, 2),
        "clarify_pct": round(clarify_pct, 2),
        "category_counts": dict(category_counts),
        "violations_sample": violations_sample,
        "passed": passed,
    }


def validate_dataset_dir(out_dir: Path, min_uniqueness_pct: float = 95.0) -> Dict[str, Any]:
    """Audits all 13 files (`ALL_GEN4_TOOLS` + `chains.jsonl`) inside `out_dir`."""
    root = Path(out_dir)
    reports: Dict[str, Any] = {}
    all_passed = True
    for tool in ALL_GEN4_TOOLS:
        fp = root / f"{tool}.jsonl"
        if not fp.is_file():
            reports[tool] = {"file": str(fp), "passed": False, "error": "missing_file"}
            all_passed = False
        else:
            rep = validate_jsonl_file(fp, expected_tool=tool, min_uniqueness_pct=min_uniqueness_pct)
            reports[tool] = rep
            if not rep["passed"]:
                all_passed = False

    chain_fp = root / "chains.jsonl"
    if not chain_fp.is_file():
        reports["chain"] = {"file": str(chain_fp), "passed": False, "error": "missing_file"}
        all_passed = False
    else:
        rep = validate_jsonl_file(chain_fp, expected_tool="chain", min_uniqueness_pct=min_uniqueness_pct)
        reports["chain"] = rep
        if not rep["passed"]:
            all_passed = False

    return {"passed": all_passed, "reports": reports}
