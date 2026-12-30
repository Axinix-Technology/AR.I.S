"""
Generates and validates separate per-tool non-memorizing Gen 4 training `.jsonl`
files under `data/tools/<tool_name>.jsonl` for all 12 tools + `chains.jsonl`.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aris.data.tool_curriculum import ToolCurriculumGenerator
from aris.data.tool_validator import validate_dataset_dir


def main():
    parser = argparse.ArgumentParser(description="Generate and validate per-tool Gen 4 training datasets")
    parser.add_argument("--out-dir", type=str, default="data/tools")
    parser.add_argument("--per-tool", type=int, default=1000, help="Stage 1 default: 1000 x 13 files = 13,000 traces")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-uniqueness", type=float, default=95.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    gen = ToolCurriculumGenerator(seed=args.seed)
    files = gen.export_per_tool_jsonl(out_dir, count_per_tool=args.per_tool)
    for tool, path in files.items():
        print(f"Generated {args.per_tool} traces for '{tool}' -> {path}")

    summary = validate_dataset_dir(out_dir, min_uniqueness_pct=args.min_uniqueness)
    print("\n=== DATASET QUALITY VALIDATOR SCORECARD ===")
    print(f"{'Tool':<16} | {'Total':>6} | {'Valid':>6} | {'Unique%':>7} | {'Fail/Safe%':>10} | {'Clarify%':>8} | {'Status'}")
    print("-" * 78)
    for tool, rep in summary["reports"].items():
        if "error" in rep:
            print(f"{tool:<16} | {'0':>6} | {'0':>6} | {'0.00':>7} | {'0.00':>10} | {'0.00':>8} | FAIL ({rep['error']})")
            continue
        status = "PASS" if rep["passed"] else "FAIL"
        print(
            f"{tool:<16} | {rep['total']:>6} | {rep['valid']:>6} | {rep['uniqueness_pct']:>6.2f}% | "
            f"{rep['failure_safety_pct']:>9.2f}% | {rep['clarify_pct']:>7.2f}% | {status}"
        )
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
