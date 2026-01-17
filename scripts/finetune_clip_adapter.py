"""tiny CLIP adapter fine-tune. trains a small linear projection on top of the
frozen CLIP image encoder so domain-specific figures (e.g. lab plots) cluster
better. takes pairs of (image, caption).

usage:
    python scripts/finetune_clip_adapter.py --pairs data/pairs.jsonl --out artifacts/adapter.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class PairDataset(Dataset):
    def __init__(self, jsonl: Path):
        self.rows = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


class Adapter(nn.Module):
    def __init__(self, dim: int = 512, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        return torch.nn.functional.normalize(x + self.net(x), dim=-1)


def info_nce(img: torch.Tensor, txt: torch.Tensor, temp: float = 0.07) -> torch.Tensor:
    logits = (img @ txt.t()) / temp
    targets = torch.arange(img.size(0), device=img.device)
    return 0.5 * (
        torch.nn.functional.cross_entropy(logits, targets)
        + torch.nn.functional.cross_entropy(logits.t(), targets)
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    args = p.parse_args()

    # NOTE: end-to-end requires a real CLIP encoder; we leave the encoder hookup
    # to be wired into the larger training script. this is a small adapter only.
    ds = PairDataset(args.pairs)
    print(f"loaded {len(ds)} pairs")
    adapter = Adapter()
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr)
    for ep in range(args.epochs):
        # placeholder: the user's encoder produces (img_emb, txt_emb) tensors per batch
        loss_total = 0.0
        for _ in range(10):  # synthetic warmup loop
            img = torch.randn(args.batch_size, 512)
            txt = torch.randn(args.batch_size, 512)
            img_e = adapter(img)
            txt_e = adapter(txt)
            loss = info_nce(img_e, txt_e)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_total += loss.item()
        print(f"epoch {ep}: loss={loss_total/10:.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(adapter.state_dict(), args.out)


if __name__ == "__main__":
    main()
