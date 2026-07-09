from __future__ import annotations

import numpy as np
import mir_eval
from scipy.ndimage import gaussian_filter1d


def find_runs(x):
    x = np.asanyarray(x)
    if x.ndim != 1:
        raise ValueError("only 1D arrays are supported")
    if x.shape[0] == 0:
        return np.array([]), np.array([]), np.array([])
    loc_run_start = np.empty(x.shape[0], dtype=bool)
    loc_run_start[0] = True
    np.not_equal(x[:-1], x[1:], out=loc_run_start[1:])
    run_starts = np.nonzero(loc_run_start)[0]
    run_values = x[loc_run_start]
    run_lengths = np.diff(np.append(run_starts, x.shape[0]))
    return run_values, run_starts, run_lengths


def postprocess_preds(preds, threshold=0.8, gaussian_radius=None, gaussian_sigma=None, trunc_runs=True):
    preds = preds.copy()
    if gaussian_radius is not None or gaussian_sigma is not None:
        sigma = 1 if gaussian_sigma is None else gaussian_sigma
        for key in range(preds.shape[1]):
            preds[:, key] = gaussian_filter1d(preds[:, key], sigma=sigma, radius=gaussian_radius)
    preds[preds < threshold] = 0
    preds[preds >= threshold] = 1
    if trunc_runs:
        for key in range(preds.shape[1]):
            run_values, run_starts, run_lengths = find_runs(preds[:, key])
            for value, start, length in zip(run_values, run_starts, run_lengths):
                if value == 0:
                    continue
                preds[start:start + length, key] = 0
                preds[start + length // 2, key] = 1
    return preds


def piano_key_frequency(note_idx):
    return 440 / 16 * 2 ** (note_idx / 12)


def roll_to_intervals_and_pitches(roll, fps=30):
    intervals = []
    pitches = []
    for frame, key in np.argwhere(roll > 0):
        onset = frame / fps
        intervals.append([onset, onset + 1 / fps])
        pitches.append(piano_key_frequency(key))
    if not intervals:
        return np.zeros((0, 2)), np.zeros((0,))
    return np.asarray(intervals), np.asarray(pitches)


def evaluate_onset_f1(gt_roll, pred_roll, fps=30, tolerance=0.1):
    ref_intervals, ref_pitches = roll_to_intervals_and_pitches(gt_roll, fps=fps)
    est_intervals, est_pitches = roll_to_intervals_and_pitches(pred_roll, fps=fps)
    precision, recall, f1, overlap = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals,
        ref_pitches,
        est_intervals,
        est_pitches,
        onset_tolerance=tolerance,
        offset_ratio=None,
    )
    return {"precision": precision, "recall": recall, "f1": f1, "overlap": overlap}
