from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import build_baseline
from src.datasets import build_dataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["sts", "audeo", "transformer"])
    parser.add_argument("--pianoyt-root", type=Path, default=Path("dataset/PianoYT"))
    parser.add_argument("--cache-root", type=Path, default=Path("cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/baselines"))
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--midi-offset-frames", type=int, default=-2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


DEFAULTS = {
    "sts": {"batch_size": 24, "epochs": 500, "lr": 0.001, "weight_decay": 0.0},
    "audeo": {"batch_size": 64, "epochs": 10, "lr": 0.001, "weight_decay": 0.0},
    "transformer": {"batch_size": 16, "epochs": 100, "lr": 3.13e-5, "weight_decay": 0.05},
}


def main():
    args = parse_args()
    cfg = DEFAULTS[args.model]
    batch_size = args.batch_size or cfg["batch_size"]
    epochs = args.epochs or cfg["epochs"]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_dataset(args.model, "pianoyt-train", args.pianoyt_root, args.cache_root, train=True, midi_offset_frames=args.midi_offset_frames)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=args.num_workers)
    device = torch.device(args.device)
    model = build_baseline(args.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total_steps = max(1, len(loader) * epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps)

    for epoch in range(epochs):
        model.train()
        progress = tqdm(loader, desc=f"{args.model} epoch {epoch + 1}")
        for x, y in progress:
            x = x.to(device)
            y = y.to(device)
            outputs = model(pixel_values=x) if args.model == "transformer" else model(x)
            loss = F.binary_cross_entropy(outputs, y, weight=(y * 2) + 1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            progress.set_postfix(loss=f"{loss.item():.4f}")
        torch.save({"model": model.state_dict(), "epoch": epoch, "optimizer": optimizer.state_dict()}, args.output_dir / f"{args.model}_epoch{epoch + 1}.pt")


if __name__ == "__main__":
    main()
