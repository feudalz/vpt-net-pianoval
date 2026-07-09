from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.datasets import PIANOVAL_CROP_XYXY, midi_onset_roll
from src.evaluation import evaluate_onset_f1, postprocess_preds


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pianoval-root", type=Path, default=Path("dataset/PianoVal"))
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/ppan_pianoval.csv"))
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def preprocess(frames, device):
    x1, y1, x2, y2 = PIANOVAL_CROP_XYXY
    cropped = [frame[y1:y2, x1:x2, :] for frame in frames]
    video = torch.from_numpy(np.stack(cropped)).permute(0, 3, 1, 2)
    video = torch.flip(video, dims=(-2, -1))
    height, width = video.shape[-2:]
    video = TF.resize(video, [int(round(height * 720 / width)), 720], interpolation=InterpolationMode.BILINEAR)
    pad_h = max(0, 122 - video.shape[-2])
    if pad_h:
        video = TF.pad(video, [0, 0, 0, pad_h])
    top = max(0, (video.shape[-2] - 122) // 2)
    video = TF.crop(video, top, 0, 122, 720)
    video = TF.rgb_to_grayscale(video, num_output_channels=3)
    video = TF.resize(video, [64, 784], interpolation=InterpolationMode.NEAREST)
    video = video.float().div(255.0)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=video.dtype).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=video.dtype).view(1, 3, 1, 1)
    return ((video - mean) / std).to(device)


def read_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = []
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, fps


def infer_video(model, frames, device, batch_size):
    window = int(model.config.num_frames)
    half = window // 2
    pred = np.zeros((len(frames), 88), dtype=np.float32)
    encoded = preprocess(frames, device)
    batches, centers = [], []
    with torch.no_grad():
        for center in range(half, len(frames) - half):
            batches.append(encoded[center - half:center - half + window])
            centers.append(center)
            if len(batches) == batch_size:
                logits = model(torch.stack(batches))["logits"]
                for idx, out in zip(centers, torch.sigmoid(logits[:, 0]).cpu().numpy()):
                    pred[idx] = out
                batches, centers = [], []
        if batches:
            logits = model(torch.stack(batches))["logits"]
            for idx, out in zip(centers, torch.sigmoid(logits[:, 0]).cpu().numpy()):
                pred[idx] = out
    return pred


def main():
    args = parse_args()
    from ppan.model import PPANModel

    device = torch.device(args.device)
    model = PPANModel.from_pretrained(str(args.checkpoint_dir)).to(device).eval()
    gt_parts, pred_parts = [], []
    fps_values = []
    for idx in tqdm(range(1, 11), desc="ppan-pianoval"):
        frames, fps = read_frames(args.pianoval_root / f"video{idx}.mp4")
        raw = infer_video(model, frames, device, args.batch_size)
        pred = postprocess_preds(raw, threshold=0.5, gaussian_sigma=0.2, trunc_runs=True)
        gt = midi_onset_roll(args.pianoval_root / f"video{idx}.mid", len(frames), fps, 0)
        gt_parts.append(gt)
        pred_parts.append(pred)
        fps_values.append(fps)
    gt = np.concatenate(gt_parts)
    pred = np.concatenate(pred_parts)
    metrics = evaluate_onset_f1(gt, pred, fps=round(float(np.mean(fps_values))), tolerance=0.1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["precision", "recall", "f1", "overlap", "gt_events", "pred_events"])
        writer.writeheader()
        writer.writerow({**{key: f"{value * 100:.4f}" for key, value in metrics.items()}, "gt_events": int(gt.sum()), "pred_events": int(pred.sum())})
    print(metrics)


if __name__ == "__main__":
    main()
