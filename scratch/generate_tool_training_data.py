"""
Generates separate per-tool non-memorizing Gen 4 training `.jsonl` files
under `data/tools/<tool_name>.jsonl` for all 8 mandatory tools.
"""

import argparse
from pathlib import Path
from aris.data.tool_curriculum import ToolCurriculumGenerator


def main():
    parser = argparse.ArgumentParser(description="Generate separate per-tool Gen 4 training datasets")
    parser.add_argument("--out-dir", type=str, default="data/tools")
    parser.add_argument("--per-tool", type=int, default=80000, help="80k x 13 files = 1,040,000 unique traces")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    gen = ToolCurriculumGenerator(seed=args.seed)
    files = gen.export_per_tool_jsonl(Path(args.out_dir), count_per_tool=args.per_tool)
    for tool, path in files.items():
        print(f"Generated {args.per_tool} traces for '{tool}' -> {path}")


if __name__ == "__main__":
    main()
