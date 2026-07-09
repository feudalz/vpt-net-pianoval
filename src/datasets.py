from __future__ import annotations

import csv
import subprocess
from dataclasses import dataclass
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from mido import MidiFile
from torch.utils.data import Dataset


PIANOVAL_CROP_XYXY = (43, 303, 625, 415)


@dataclass(frozen=True)
class VideoSpec:
    video_path: Path
    midi_path: Path
    crop: tuple[float, float, float, float] | None
    target_fps: float | None
    midi_offset_frames: int
    skip_first: int = 0
    skip_last: int = 0


def read_pianoyt_csv(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row:
                continue
            rows.append(
                {
                    "id": row[0],
                    "url": row[1],
                    "split": row[2],
                    "crop": (
                        float(row[3]) / 1080,
                        float(row[4]) / 1080,
                        float(row[5]) / 1920,
                        float(row[6]) / 1920,
                    ),
                }
            )
    return rows


def midi_onset_roll(midi_path: Path, n_frames: int, fps: float, offset_frames: int, dilate: int = 0) -> np.ndarray:
    mid = MidiFile(midi_path, clip=True)
    tempo = next((msg.tempo for msg in mid.tracks[0] if msg.type == "set_tempo"), None)
    if tempo is None:
        raise ValueError(f"No tempo event found in {midi_path}")
    roll = np.zeros((n_frames, 88), dtype=np.float32)
    cur_time = offset_frames / fps
    for msg in mid.tracks[1]:
        cur_time += tempo * msg.time / mid.ticks_per_beat / 1_000_000
        if msg.type != "note_on" or msg.velocity == 0:
            continue
        key = int(msg.note) - 21
        frame = int(round(cur_time * fps))
        if 0 <= key < 88 and 0 <= frame < n_frames:
            roll[frame, key] = 1.0
    if dilate > 0:
        kernel = np.ones(dilate * 2 + 1, dtype=np.float32)
        for key in range(88):
            roll[:, key] = np.convolve(roll[:, key], kernel, mode="same")
        roll[roll > 0] = 1.0
    return roll


def cache_video(spec: VideoSpec, cache_root: Path) -> tuple[list[Path], np.ndarray, float]:
    cache_root.mkdir(parents=True, exist_ok=True)
    stem = f"{spec.video_path.stem}_{spec.target_fps or 'native'}"
    out_dir = cache_root / stem
    frames_dir = out_dir / "frames"
    audio_path = out_dir / "audio.wav"
    fps_video_path = out_dir / "resampled.mp4"
    if not frames_dir.exists() or not any(frames_dir.glob("*.png")):
        frames_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(spec.video_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        source_path = spec.video_path
        if spec.target_fps is not None and abs(fps - spec.target_fps) > 0.01:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(spec.video_path), "-filter:v", f"fps={spec.target_fps}", str(fps_video_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            source_path = fps_video_path
        cap = cv2.VideoCapture(str(source_path))
        idx = 0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if spec.crop is not None:
                y1, y2, x1, x2 = spec.crop
                frame = frame[int(frame.shape[0] * y1):int(frame.shape[0] * y2), int(frame.shape[1] * x1):int(frame.shape[1] * x2)]
            cv2.imwrite(str(frames_dir / f"{idx:09d}.png"), frame)
            idx += 1
        cap.release()
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(source_path), str(audio_path)],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    frames = sorted(frames_dir.glob("*.png"))
    cap = cv2.VideoCapture(str(fps_video_path if fps_video_path.exists() else spec.video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    if spec.target_fps is not None:
        fps = float(spec.target_fps)
    notes = midi_onset_roll(spec.midi_path, len(frames), fps, spec.midi_offset_frames)
    return frames, notes, fps


class WindowedPianoDataset(Dataset):
    def __init__(
        self,
        specs: list[VideoSpec],
        cache_root: Path,
        window_size: int,
        image_size: tuple[int, int],
        mode: str,
        train: bool,
        keep_silent_fraction: float | None = None,
        dilate_notes: int = 0,
    ):
        self.window_size = window_size
        self.half = window_size // 2
        self.image_size = image_size
        self.mode = mode
        self.train = train
        self.samples: list[tuple[int, int]] = []
        self.frames: list[list[Path]] = []
        self.notes: list[np.ndarray] = []
        self.transforms = build_transforms(mode, window_size) if train else None
        for spec in specs:
            frames, roll, _ = cache_video(spec, cache_root)
            if dilate_notes > 0:
                kernel = np.ones(dilate_notes * 2 + 1, dtype=np.float32)
                for key in range(88):
                    roll[:, key] = np.convolve(roll[:, key], kernel, mode="same")
                roll[roll > 0] = 1.0
            video_index = len(self.frames)
            self.frames.append(frames)
            self.notes.append(roll)
            start = max(self.half, spec.skip_first)
            end = len(frames) - max(self.window_size - self.half, spec.skip_last)
            self.samples.extend((video_index, frame) for frame in range(start, max(start, end)))
        if keep_silent_fraction is not None:
            self.samples = subsample_silent_windows(self.samples, self.notes, keep_silent_fraction)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        video_idx, center = self.samples[idx]
        offsets = range(-self.half, self.window_size - self.half)
        frames = [cv2.imread(str(self.frames[video_idx][center + offset]), cv2.IMREAD_GRAYSCALE) for offset in offsets]
        frames = [cv2.resize(frame, self.image_size[::-1]) for frame in frames]
        frames = apply_transforms(frames, self.transforms)
        x = format_frames(frames, self.mode)
        y = torch.from_numpy(self.notes[video_idx][center].astype(np.float32))
        return x, y


def build_transforms(mode: str, window_size: int):
    targets = {f"image{i}": "image" for i in range(1, window_size)}
    if mode == "vptnet":
        return A.Compose(
            [
                A.Affine(translate_px={"x": (-5, 5), "y": (-20, 10)}),
                A.ColorJitter(brightness=(0.5, 1.5)),
                A.GaussNoise(std_range=(0.05, 0.1)),
                A.Sharpen(p=0.2),
                A.Rotate(5),
            ],
            additional_targets=targets,
        )
    if mode == "sts":
        return A.Compose(
            [
                A.RandomCrop(height=145, width=800),
                A.ColorJitter(brightness=(0.8, 1.2), contrast=(1.0, 1.0), saturation=(1.0, 1.0), hue=(0.0, 0.0), p=0.4),
                A.GaussNoise(std_range=(0.05, 0.1), mean_range=(-0.01, 0.01), p=0.4),
            ],
            additional_targets=targets,
        )
    if mode == "transformer":
        return A.Compose(
            [A.Affine(translate_px={"x": (0, 0), "y": (-20, 5)}), A.ColorJitter()],
            additional_targets=targets,
        )
    return None


def apply_transforms(frames: list[np.ndarray], transforms):
    if transforms is None:
        return frames
    inputs = {"image" if i == 0 else f"image{i}": frame for i, frame in enumerate(frames)}
    out = transforms(**inputs)
    return [out["image" if i == 0 else f"image{i}"] for i in range(len(frames))]


def format_frames(frames: list[np.ndarray], mode: str) -> torch.Tensor:
    x = np.stack(frames).astype(np.float32) / 255.0
    if mode == "transformer":
        x = x[:, ::-1, :]
        split = np.zeros((x.shape[0], x.shape[1] * 2, x.shape[2] // 2), dtype=np.float32)
        split[:, :x.shape[1], :] = x[:, :, :split.shape[2]]
        split[:, x.shape[1]:, :] = x[:, :, x.shape[2] - split.shape[2]:]
        resized = np.stack([cv2.resize(frame, (224, 224)) for frame in split])
        return torch.from_numpy(resized).unsqueeze(1).expand(-1, 3, -1, -1)
    return torch.from_numpy(x)


def subsample_silent_windows(samples: list[tuple[int, int]], notes: list[np.ndarray], keep_fraction: float) -> list[tuple[int, int]]:
    active = []
    silent = []
    for sample in samples:
        video_idx, frame = sample
        (active if notes[video_idx][frame].sum() > 0 else silent).append(sample)
    if not silent:
        return samples
    keep = silent[int((1.0 - keep_fraction) * len(silent)):]
    return sorted(active + keep)


def pianoyt_specs(root: Path, split: str, target_fps: float | None, midi_offset_frames: int, skip_first: int = 0, skip_last: int = 0) -> list[VideoSpec]:
    rows = read_pianoyt_csv(root / "pianoyt.csv")
    specs = []
    for row in rows:
        if row["split"] != split:
            continue
        video_id = row["id"]
        specs.append(
            VideoSpec(
                video_path=root / "videos" / f"{video_id}.mp4",
                midi_path=root / "pianoyt_MIDI" / f"audio_{video_id}.0.midi",
                crop=row["crop"],
                target_fps=target_fps,
                midi_offset_frames=midi_offset_frames,
                skip_first=skip_first,
                skip_last=skip_last,
            )
        )
    return specs


def pianoval_specs(root: Path, target_fps: float | None) -> list[VideoSpec]:
    x1, y1, x2, y2 = PIANOVAL_CROP_XYXY
    crop = (y1 / 480, y2 / 480, x1 / 640, x2 / 640)
    return [
        VideoSpec(
            video_path=root / f"video{i}.mp4",
            midi_path=root / f"video{i}.mid",
            crop=crop,
            target_fps=target_fps,
            midi_offset_frames=0,
        )
        for i in range(1, 11)
    ]


def build_dataset(name: str, dataset: str, root: Path, cache_root: Path, train: bool, midi_offset_frames: int = -2):
    configs = {
        "vptnet": {"window": 15, "size": (120, 640), "fps": 30, "silent": 0.05, "dilate": 1},
        "sts": {"window": 5, "size": (145, 800), "fps": None, "silent": None, "dilate": 0},
        "audeo": {"window": 5, "size": (100, 900), "fps": 25, "silent": None, "dilate": 1},
        "transformer": {"window": 16, "size": (224, 224), "fps": 30, "silent": 0.05, "dilate": 1},
    }
    cfg = configs[name]
    if dataset == "pianoval":
        specs = pianoval_specs(root, cfg["fps"])
    else:
        split = "1" if dataset == "pianoyt-train" else "3"
        specs = pianoyt_specs(root, split, cfg["fps"], midi_offset_frames)
    return WindowedPianoDataset(
        specs=specs,
        cache_root=cache_root,
        window_size=cfg["window"],
        image_size=cfg["size"],
        mode=name,
        train=train,
        keep_silent_fraction=cfg["silent"] if train else None,
        dilate_notes=cfg["dilate"] if train else 0,
    )
