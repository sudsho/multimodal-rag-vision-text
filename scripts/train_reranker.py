"""fine-tune a small cross-encoder on (query, passage, relevance) triples.

input format (jsonl): {"query": "...", "passage": "...", "label": 0|1}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sentence_transformers import CrossEncoder, InputExample
from torch.utils.data import DataLoader


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--triples", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--base", default="cross-encoder/ms-marco-MiniLM-L-12-v2")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    examples: list[InputExample] = []
    for line in args.triples.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        examples.append(InputExample(texts=[d["query"], d["passage"]], label=float(d["label"])))

    model = CrossEncoder(args.base, num_labels=1)
    loader = DataLoader(examples, batch_size=args.batch_size, shuffle=True)

    args.out.mkdir(parents=True, exist_ok=True)
    model.fit(
        train_dataloader=loader,
        epochs=args.epochs,
        warmup_steps=100,
        output_path=str(args.out),
        show_progress_bar=True,
    )


if __name__ == "__main__":
    main()
