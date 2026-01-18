"""run all eval datasets and dump a summary table."""
from __future__ import annotations

import json
from pathlib import Path

from evals.harness import run

EVAL_DIR = Path("evals/datasets")


def main() -> None:
    summary = {}
    for f in sorted(EVAL_DIR.glob("*.jsonl")):
        summary[f.stem] = run(f)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
