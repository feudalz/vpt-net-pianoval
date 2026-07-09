from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
from mido import MidiFile, MidiTrack, merge_tracks, second2tick, tick2second


FRAME_H5 = "r3s_processed.hdf5"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, default=Path("data/ppan_pianoyt_processed_full"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/ppan_pianoyt_processed_shift_minus2"))
    parser.add_argument("--midi-offset-frames", type=int, default=-2)
    parser.add_argument("--target-fps", type=float, default=30.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def shift_frames(arr: np.ndarray, shift: int) -> np.ndarray:
    shifted = np.zeros_like(arr)
    if shift < 0:
        shifted[:shift] = arr[-shift:]
    elif shift > 0:
        shifted[shift:] = arr[:-shift]
    else:
        shifted[:] = arr
    return shifted


def shift_midi(src_path: Path, dst_path: Path, fps: float, offset_frames: int) -> None:
    if offset_frames == 0:
        shutil.copyfile(src_path, dst_path)
        return
    offset_seconds = offset_frames / fps
    src = MidiFile(src_path, clip=True)
    tempo = 500000
    absolute = 0.0
    events = []
    for order, msg in enumerate(merge_tracks(src.tracks)):
        absolute += tick2second(msg.time, src.ticks_per_beat, tempo)
        events.append((max(0.0, absolute + offset_seconds), order, msg.copy(time=0)))
        if msg.type == "set_tempo":
            tempo = msg.tempo
    out = MidiFile(type=0, ticks_per_beat=src.ticks_per_beat)
    track = MidiTrack()
    out.tracks.append(track)
    tempo = 500000
    previous = 0.0
    for seconds, _, msg in sorted(events, key=lambda item: (item[0], item[1])):
        ticks = int(round(second2tick(max(0.0, seconds - previous), src.ticks_per_beat, tempo)))
        track.append(msg.copy(time=ticks))
        previous = seconds
        if msg.type == "set_tempo":
            tempo = msg.tempo
    out.save(dst_path)


def copy_split(source_dir: Path, output_dir: Path, split: str, offset_frames: int, fps: float):
    src_split = source_dir / split
    dst_split = output_dir / split
    dst_split.mkdir(parents=True, exist_ok=True)
    src_h5 = (src_split / FRAME_H5).resolve()
    dst_h5 = dst_split / FRAME_H5
    with h5py.File(src_h5, "r") as src, h5py.File(dst_h5, "w") as dst:
        for group_name in sorted(src.keys(), key=lambda x: int(x) if x.isdigit() else x):
            src_group = src[group_name]
            dst_group = dst.create_group(group_name)
            for key, value in src_group.attrs.items():
                dst_group.attrs[key] = value
            dst_group.attrs["midi_offset_frames"] = offset_frames
            dst_group["frames"] = h5py.ExternalLink(str(src_h5), f"/{group_name}/frames")
            dst_group.create_dataset("onsets", data=shift_frames(src_group["onsets"][:].astype(np.uint8), offset_frames), compression="gzip")
            dst_group.create_dataset("active_frames", data=shift_frames(src_group["active_frames"][:].astype(np.uint8), offset_frames), compression="gzip")
    for midi_path in src_split.glob("*.midi"):
        shift_midi(midi_path, dst_split / midi_path.name, fps, offset_frames)
    for details_path in src_split.glob("*_video_details.txt"):
        shutil.copyfile(details_path, dst_split / details_path.name)


def main():
    args = parse_args()
    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(args.output_dir)
        shutil.rmtree(args.output_dir)
    manifest = json.loads((args.source_dir / "manifest.json").read_text(encoding="utf-8"))
    fps = float(manifest.get("target_fps", args.target_fps))
    copy_split(args.source_dir, args.output_dir, "train", args.midi_offset_frames, fps)
    copy_split(args.source_dir, args.output_dir, "test", args.midi_offset_frames, fps)
    manifest.update({"midi_offset_frames": args.midi_offset_frames, "hdf5_frames_external_links": True})
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {args.output_dir}")


if __name__ == "__main__":
    main()
