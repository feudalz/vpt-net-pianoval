from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import build_baseline
from src.datasets import build_dataset
from src.evaluation import evaluate_onset_f1, postprocess_preds
from src.vptnet_model import PianoModelSmallSelf


CONFIG = {
    "vptnet": {"threshold": 0.8, "fps": 30, "batch": 16},
    "sts": {"threshold": 0.2, "fps": 30, "batch": 16},
    "audeo": {"threshold": 0.4, "fps": 25, "batch": 8},
    "transformer": {"threshold": 0.5, "fps": 30, "batch": 8, "gaussian_radius": 16},
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=CONFIG)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", choices=["pianoyt-test", "pianoval"], default="pianoval")
    parser.add_argument("--pianoyt-root", type=Path, default=Path("dataset/PianoYT"))
    parser.add_argument("--pianoval-root", type=Path, default=Path("dataset/PianoVal"))
    parser.add_argument("--cache-root", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("results/evaluation.csv"))
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_model(name: str, checkpoint: Path, device):
    state = torch.load(checkpoint, map_location=device)
    state = state["model"] if isinstance(state, dict) and "model" in state else state
    state = {key.replace("module.", ""): value for key, value in state.items()}
    if name == "vptnet":
        model = PianoModelSmallSelf(k=15)
        model.load_state_dict(state, strict=False)
        model.set_phase(2)
    else:
        model = build_baseline(name)
        model.load_state_dict(state, strict=False)
    return model.to(device).eval()


def main():
    args = parse_args()
    cfg = CONFIG[args.model]
    root = args.pianoval_root if args.dataset == "pianoval" else args.pianoyt_root
    dataset = build_dataset(args.model, args.dataset, root, args.cache_root, train=False)
    loader = DataLoader(dataset, batch_size=cfg["batch"], shuffle=False, num_workers=args.num_workers)
    device = torch.device(args.device)
    model = load_model(args.model, args.checkpoint, device)
    gt_parts, pred_parts = [], []
    with torch.no_grad():
        for x, y in tqdm(loader, desc="evaluate"):
            x = x.to(device)
            outputs = model(pixel_values=x) if args.model == "transformer" else model(x)
            gt_parts.append(y.numpy())
            pred_parts.append(outputs.cpu().numpy())
    gt = np.concatenate(gt_parts)
    pred = np.concatenate(pred_parts)
    pred = postprocess_preds(pred, threshold=cfg["threshold"], gaussian_radius=cfg.get("gaussian_radius"))
    metrics = evaluate_onset_f1(gt, pred, fps=cfg["fps"], tolerance=0.1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    exists = args.output.exists()
    with args.output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "dataset", "precision", "recall", "f1", "overlap", "gt_events", "pred_events"])
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "model": args.model,
                "dataset": args.dataset,
                "precision": f"{metrics['precision'] * 100:.4f}",
                "recall": f"{metrics['recall'] * 100:.4f}",
                "f1": f"{metrics['f1'] * 100:.4f}",
                "overlap": f"{metrics['overlap'] * 100:.4f}",
                "gt_events": int(gt.sum()),
                "pred_events": int(pred.sum()),
            }
        )
    print(metrics)


if __name__ == "__main__":
    main()
