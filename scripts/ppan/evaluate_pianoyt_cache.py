from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.io as tvio
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluation import evaluate_onset_f1, postprocess_preds

FRAME_H5 = "r3s_processed.hdf5"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/ppan_pianoyt_processed_shift_minus2"))
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/ppan_pianoyt_test.csv"))
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def preprocess(video):
    video = video.float().div(255.0)
    video = video.mean(dim=1, keepdim=True).repeat(1, 3, 1, 1)
    pad_h = max(0, 122 - video.shape[-2])
    pad_w = max(0, 720 - video.shape[-1])
    if pad_h or pad_w:
        video = F.pad(video, (0, pad_w, 0, pad_h))
    top = max(0, (video.shape[-2] - 122) // 2)
    left = max(0, (video.shape[-1] - 720) // 2)
    video = video[..., top:top + 122, left:left + 720]
    video = F.interpolate(video, size=(64, 784), mode="nearest")
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=video.dtype).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=video.dtype).view(1, 3, 1, 1)
    return (video - mean) / std


class PPANCacheDataset(Dataset):
    def __init__(self, split_dir: Path, window_size=6):
        self.h5_path = split_dir / FRAME_H5
        self.window_size = window_size
        self.half = window_size // 2
        self.h5 = None
        self.samples = []
        with h5py.File(self.h5_path, "r") as h5:
            for group in sorted(h5.keys(), key=lambda x: int(x) if x.isdigit() else x):
                n = h5[group]["frames"].shape[0]
                self.samples.extend((group, idx) for idx in range(self.half, n - self.half))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if self.h5 is None:
            self.h5 = h5py.File(self.h5_path, "r")
        group, center = self.samples[idx]
        h5_group = self.h5[group]
        frames = [tvio.decode_jpeg(torch.from_numpy(h5_group["frames"][center + offset][...])) for offset in range(-self.half, self.window_size - self.half)]
        x = preprocess(torch.stack(frames))
        y = torch.from_numpy(h5_group["onsets"][center].astype(np.float32))
        return x, y


def main():
    args = parse_args()
    from ppan.model import PPANModel

    device = torch.device(args.device)
    model = PPANModel.from_pretrained(str(args.checkpoint_dir)).to(device).eval()
    dataset = PPANCacheDataset(args.dataset_dir / "test")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    gt_parts, pred_parts = [], []
    with torch.no_grad():
        for x, y in tqdm(loader, desc="ppan-pianoyt"):
            logits = model(x.to(device))["logits"]
            pred_parts.append(torch.sigmoid(logits[:, 0]).cpu().numpy())
            gt_parts.append(y.numpy())
    gt = np.concatenate(gt_parts)
    pred = postprocess_preds(np.concatenate(pred_parts), threshold=0.5, gaussian_sigma=0.2, trunc_runs=True)
    metrics = evaluate_onset_f1(gt, pred, fps=30, tolerance=0.1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["precision", "recall", "f1", "overlap", "gt_events", "pred_events"])
        writer.writeheader()
        writer.writerow({**{key: f"{value * 100:.4f}" for key, value in metrics.items()}, "gt_events": int(gt.sum()), "pred_events": int(pred.sum())})
    print(metrics)


if __name__ == "__main__":
    main()
