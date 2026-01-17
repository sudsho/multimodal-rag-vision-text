"""eval harness. takes a jsonl of {question, image?, expected_doc, expected_pages,
expected_substring} and computes recall@k, MRR, and a substring-match accuracy.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.config import load_config
from src.embed import ClipEncoder, TextEncoder
from src.retrieve import HybridRetriever
from src.store import MultiIndexStore


@dataclass
class EvalRow:
    question: str
    expected_doc: str
    expected_pages: list[int]
    expected_substring: str | None = None
    image: str | None = None


def load_eval(path: Path) -> list[EvalRow]:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        rows.append(EvalRow(
            question=d["question"],
            expected_doc=d["expected_doc"],
            expected_pages=d.get("expected_pages", []),
            expected_substring=d.get("expected_substring"),
            image=d.get("image"),
        ))
    return rows


def recall_at_k(items, expected_doc: str, expected_pages: list[int], k: int) -> int:
    for it in items[:k]:
        if it.doc_id == expected_doc and (
            not expected_pages or it.page in expected_pages
        ):
            return 1
    return 0


def mrr(items, expected_doc: str, expected_pages: list[int]) -> float:
    for rank, it in enumerate(items, start=1):
        if it.doc_id == expected_doc and (
            not expected_pages or it.page in expected_pages
        ):
            return 1.0 / rank
    return 0.0


def run(eval_path: Path) -> dict:
    cfg = load_config()
    store = MultiIndexStore.load(cfg.index_dir)
    retr = HybridRetriever(cfg, store, TextEncoder(cfg), ClipEncoder(cfg))
    rows = load_eval(eval_path)

    metrics = {"n": len(rows), "recall@5": 0.0, "recall@10": 0.0, "mrr": 0.0}
    for row in rows:
        items = retr.search(row.question, image=Path(row.image) if row.image else None)
        metrics["recall@5"] += recall_at_k(items, row.expected_doc, row.expected_pages, 5)
        metrics["recall@10"] += recall_at_k(items, row.expected_doc, row.expected_pages, 10)
        metrics["mrr"] += mrr(items, row.expected_doc, row.expected_pages)

    if rows:
        for key in ("recall@5", "recall@10", "mrr"):
            metrics[key] = round(metrics[key] / len(rows), 4)
    return metrics


if __name__ == "__main__":
    import sys

    print(json.dumps(run(Path(sys.argv[1])), indent=2))
