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

from src.datasets import build_dataset
from src.vptnet_model import PianoModelSmallSelf


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pianoyt-root", type=Path, default=Path("dataset/PianoYT"))
    parser.add_argument("--cache-root", type=Path, default=Path("cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/vptnet"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--stage1-epochs", type=int, default=4)
    parser.add_argument("--stage2-epochs", type=int, default=3)
    parser.add_argument("--midi-offset-frames", type=int, default=-2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def train_epoch(model, loader, optimizer, scheduler, loss_fn, device, epoch):
    model.train()
    progress = tqdm(loader, desc=f"epoch {epoch}")
    for x, y in progress:
        logits = model(x.to(device), do_sigmoid=False)
        loss = loss_fn(logits, y.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        progress.set_postfix(loss=f"{loss.item():.4f}")


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = PianoModelSmallSelf(k=15).to(device)

    stage1 = build_dataset("vptnet", "pianoyt-train", args.pianoyt_root, args.cache_root, train=True, midi_offset_frames=args.midi_offset_frames)
    loader = DataLoader(stage1, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    model.set_phase(1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, len(loader) * args.stage1_epochs)
    loss_fn = lambda pred, target: F.binary_cross_entropy_with_logits(pred, target, weight=(target * 2) + 1)
    for epoch in range(args.stage1_epochs):
        train_epoch(model, loader, optimizer, scheduler, loss_fn, device, epoch + 1)
        torch.save({"model": model.state_dict(), "epoch": epoch, "stage": 1}, args.output_dir / f"vptnet_stage1_epoch{epoch + 1}.pt")

    stage2 = build_dataset("vptnet", "pianoyt-train", args.pianoyt_root, args.cache_root, train=True, midi_offset_frames=args.midi_offset_frames)
    loader = DataLoader(stage2, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    model.set_phase(2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, len(loader) * args.stage2_epochs)
    loss_fn = lambda pred, target: F.binary_cross_entropy_with_logits(pred, target, pos_weight=torch.tensor(9.0, device=pred.device))
    for epoch in range(args.stage2_epochs):
        train_epoch(model, loader, optimizer, scheduler, loss_fn, device, args.stage1_epochs + epoch + 1)
        torch.save({"model": model.state_dict(), "epoch": args.stage1_epochs + epoch, "stage": 2}, args.output_dir / f"vptnet_stage2_epoch{epoch + 1}.pt")


if __name__ == "__main__":
    main()
