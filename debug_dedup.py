import argparse
import os
import random
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist

def flatten_detector(times_by_channel, scores_by_channel, detector_raw_ids=None):
    """Return parallel arrays: sample time, raw channel ID, peak score."""
    n = len(times_by_channel)
    raw_ids = np.arange(n) if detector_raw_ids is None else np.asarray(
        detector_raw_ids, dtype=np.int64
    ).reshape(-1)
    if len(scores_by_channel) != n or len(raw_ids) != n:
        raise ValueError("Supply one score array and one raw channel ID per detector channel.")
    if len(np.unique(raw_ids)) != n:
        raise ValueError("Detector raw channel IDs must be unique.")

    times, chans, scores = [], [], []
    for raw_id, t, s in zip(raw_ids, times_by_channel, scores_by_channel):
        t = np.asarray(t).reshape(-1)
        s = np.asarray(s, dtype=float).reshape(-1)
        if len(t) != len(s):
            raise ValueError(f"Time/score length mismatch on channel {raw_id}.")
        if t.size and not np.issubdtype(t.dtype, np.integer):
            raise ValueError("Detector timestamps must be integer sample indices.")
        if not np.all(np.isfinite(s)):
            raise ValueError(f"Non-finite peak score on channel {raw_id}.")
        if t.size:
            times.append(t.astype(np.int64))
            chans.append(np.full(t.size, raw_id, dtype=np.int64))
            scores.append(s)

    if not times:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0)
    return np.concatenate(times), np.concatenate(chans), np.concatenate(scores)

def deduplicate(times, raw_chans, scores, channel_map, channel_pos,
                fs=30_000, max_dt_ms=0.5, max_dist_um=50.0):
    """Greedy NMS; return retained times, raw channels, positions, and scores."""
    channel_map = np.asarray(channel_map).reshape(-1)
    channel_pos = np.asarray(channel_pos)
    if channel_pos.shape != (len(channel_map), 2):
        raise ValueError("channel_pos must have one [x, y] row per channel_map entry.")

    raw_to_row = {int(ch): i for i, ch in enumerate(channel_map)}
    rows = np.array([raw_to_row.get(int(ch), -1) for ch in raw_chans], dtype=np.int64)
    # Restrict the comparison to the channels Kilosort had access to.
    # order = np.flatnonzero(rows >= 0)
    # order = order[np.argsort(times[order], kind="stable")]
    order = np.argsort(times, kind="stable")
    t, ch, row, score = times[order], raw_chans[order], rows[order], scores[order]

    n = len(t)

    dt = int(fs * max_dt_ms / 1000)
    
    lo = np.searchsorted(t, t - dt, side="left")
    hi = np.searchsorted(t, t + dt, side="right")

    distances = cdist(channel_pos, channel_pos, metric='euclidean')
    nearby = distances <= max_dist_um # remove spatial constraint

    suppressed = np.zeros(n, dtype=bool)
    keep = np.zeros(n, dtype=bool)

    # Index of the retained event responsible for suppression.
    suppressed_by = np.full(n, -1, dtype=np.int64)
    # Highest density first.
    # Tie-breaker: earlier time, then lower channel ID.
    priority = np.lexsort((ch, t, -score))

    for i in priority:

        if suppressed[i]:
            continue

        # Retain the highest-density available event.
        keep[i] = True

        # Find temporally neighboring events.
        candidates = np.arange(lo[i], hi[i])

        # Apply physical spatial constraint.
        candidates = candidates[
            nearby[row[i], row[candidates]]
        ]

        # Exclude the retained event itself and any
        # previously processed events.
        candidates = candidates[
            (~keep[candidates]) &
            (~suppressed[candidates])
        ]

        # Suppress duplicates only.
        suppressed[candidates] = True

        # Record which event suppressed each duplicate.
        suppressed_by[candidates] = i

    # --------------------------------------------------
    # 7. Validate the result.
    # --------------------------------------------------

    assert not np.any(keep & suppressed), (
        "An event is both retained and suppressed."
    )

    assert np.all(keep | suppressed), (
        "Some events were neither retained nor suppressed."
    )

    assert n == 0 or np.any(keep), (
        "All events were removed unexpectedly."
    )

    # --------------------------------------------------
    # 8. Return retained events.
    # --------------------------------------------------

    result = (
        t[keep],
        ch[keep],
        channel_pos[row[keep]],
        score[keep]
    )
    return result

def match_events(ks_times, det_times, fs=30_000, max_dt_ms=0.5,
                 ks_xy=None, det_xy=None, max_dist_um=50.0):
    """Maximize match count; return metrics and pairs of original array indices."""
    kt = np.asarray(ks_times, dtype=np.int64).reshape(-1)
    dtimes = np.asarray(det_times, dtype=np.int64).reshape(-1)
    if (ks_xy is None) != (det_xy is None):
        raise ValueError("Provide both position arrays or neither.")
    use_space = ks_xy is not None
    if use_space:
        ks_xy, det_xy = np.asarray(ks_xy), np.asarray(det_xy)
        if ks_xy.shape != (kt.size, 2) or det_xy.shape != (dtimes.size, 2):
            raise ValueError("Position arrays must have one [x, y] row per event.")

    dt = int(fs * max_dt_ms / 1000)
    order = np.argsort(dtimes, kind="stable")
    sorted_det = dtimes[order]
    lo = np.searchsorted(sorted_det, kt - dt, side="left")
    hi = np.searchsorted(sorted_det, kt + dt, side="right")
    # lo = np.searchsorted(sorted_det, kt, side="left")
    # hi = np.searchsorted(sorted_det, kt + 2*dt, side="right")

    # Sparse graph: Kilosort events are rows, detector events are columns.
    indptr = [0]
    indices = []
    for i, (a, b) in enumerate(zip(lo, hi)):
        cand = order[a:b]
        if use_space and cand.size:
            delta = det_xy[cand] - ks_xy[i]
            cand = cand[np.sum(delta**2, axis=1) <= max_dist_um**2]
        indices.extend(cand.tolist())
        indptr.append(len(indices))

    if indices:
        graph = csr_matrix(
            (np.ones(len(indices), dtype=np.int8),
             np.asarray(indices, dtype=np.int64),
             np.asarray(indptr, dtype=np.int64)),
            shape=(kt.size, dtimes.size),
        )
        det_for_ks = maximum_bipartite_matching(graph, perm_type="column")
        matched_ks = np.flatnonzero(det_for_ks >= 0)
        pairs = np.column_stack((matched_ks, det_for_ks[matched_ks]))
    else:
        pairs = np.empty((0, 2), dtype=np.int64)

    tp = len(pairs)
    fp, fn = dtimes.size - tp, kt.size - tp
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Accuracy": tp / (tp + fp + fn) if tp + fp + fn else np.nan,
        "precision": tp / dtimes.size if dtimes.size else np.nan,
        "recall": tp / kt.size if kt.size else np.nan,
        "f1": 2 * tp / (kt.size + dtimes.size) if kt.size + dtimes.size else np.nan,
    }, pairs

def suppress_duplicate_spikes(
    spike_indices,
    waveforms,
    channel_positions,
    *, # eveything after this must be passed as a keyword argument
    max_time_samples,
    max_distance,
    min_cosine_similarity=0.90,
):
    """
    Suppress duplicate spike detections across nearby channels.

    Inputs
    ------
    spike_indices[ch]: 1D integer array of detection sample indices.
    waveforms[ch][i]: 1D waveform for spike_indices[ch][i].
        All snippets must have the same length and alignment convention.
    channel_positions[ch]: physical coordinates for channel ch.
    max_time_samples: inclusive time window, in samples.
    max_distance: inclusive Euclidean distance, in coordinate units.
    min_cosine_similarity: inclusive threshold for signed cosine similarity.

    Returns
    -------
    filtered_indices, filtered_waveforms, keep_masks, suppressed_by

    Outputs preserve the original order within each channel.
    suppressed_by[(channel, original_row)] = (keeper_channel, keeper_row).
    """
    n_channels = len(spike_indices)
    if len(waveforms) != n_channels:
        raise ValueError("spike_indices and waveforms must have the same length.")

    positions = np.asarray(channel_positions, dtype=float)
    if (
        positions.ndim != 2
        or positions.shape[0] != n_channels
        or positions.shape[1] == 0
        or not np.all(np.isfinite(positions))
    ):
        raise ValueError("Provide one finite coordinate row per channel.")

    if not isinstance(max_time_samples, (int, np.integer)) or max_time_samples < 0:
        raise ValueError("max_time_samples must be a nonnegative integer.")
    if not np.isfinite(max_distance) or max_distance < 0:
        raise ValueError("max_distance must be finite and nonnegative.")
    if not -1 <= min_cosine_similarity <= 1:
        raise ValueError("min_cosine_similarity must be between -1 and 1.")

    indices = []
    snippets = []
    keep_masks = []
    detections = []
    snippet_length = None

    for ch in range(n_channels):
        times = np.asarray(spike_indices[ch])
        # Also accept bare empty arrays, which NumPy defaults to float.
        if times.ndim != 1 or (
            times.size > 0 and not np.issubdtype(times.dtype, np.integer)
        ):
            raise ValueError(f"Channel {ch}: expected 1D integer sample indices.")

        original = np.asarray(waveforms[ch])
        if times.size == 0 and original.shape == (0,):
            original = original.reshape(0, 0)
        if original.ndim != 2 or original.shape[0] != times.size:
            raise ValueError(
                f"Channel {ch}: expected one waveform row per detection."
            )

        indices.append(times)
        snippets.append(original)
        keep_masks.append(np.ones(times.size, dtype=bool))

        if times.size == 0:
            continue

        if original.shape[1] == 0:
            raise ValueError(f"Channel {ch}: waveform snippets cannot be empty.")
        if snippet_length is None:
            snippet_length = original.shape[1]
        elif original.shape[1] != snippet_length:
            raise ValueError("All waveform snippets must have the same length.")

        signals = original.astype(float)
        if not np.all(np.isfinite(signals)):
            raise ValueError(f"Channel {ch}: waveforms must contain finite values.")

        for row, (time, signal) in enumerate(zip(times, signals)):
            centered = signal - signal.mean()
            norm = np.linalg.norm(centered)
            unit = centered / norm if norm > 0 else None
            strength = float(np.ptp(signal))
            detections.append((strength, ch, row, int(time), unit))

    # Strongest peak-to-peak amplitude first. Break ties deterministically.
    detections.sort(key=lambda d: (-d[0], d[3], d[1], d[2]))

    suppressed_by = {}
    for i, (_, keeper_ch, keeper_row, keeper_time, keeper_unit) in enumerate(
        detections
    ):
        if not keep_masks[keeper_ch][keeper_row] or keeper_unit is None:
            continue

        for j in range(i + 1, len(detections)):
            _, ch, row, time, unit = detections[j]
            if ch == keeper_ch or not keep_masks[ch][row] or unit is None:
                continue
            if abs(time - keeper_time) > max_time_samples:
                continue
            if np.linalg.norm(positions[ch] - positions[keeper_ch]) > max_distance:
                continue

            similarity = float(np.clip(np.dot(keeper_unit, unit), -1.0, 1.0))
            if similarity >= min_cosine_similarity:
                keep_masks[ch][row] = False
                suppressed_by[(ch, row)] = (keeper_ch, keeper_row)

    filtered_indices = [times[mask] for times, mask in zip(indices, keep_masks)]
    filtered_waveforms = [rows[mask] for rows, mask in zip(snippets, keep_masks)]
    return filtered_indices, filtered_waveforms, keep_masks, suppressed_by

def compare_to_kilosort(indices_by_channel, kilosort_spike_times, *, tolerance_samples):
    """Match detections to Kilosort times one-to-one within an inclusive tolerance."""
    if not isinstance(tolerance_samples, (int, np.integer)) or tolerance_samples < 0:
        raise ValueError("tolerance_samples must be a nonnegative integer.")

    def validate_times(values, name):
        times = np.asarray(values)
        if times.ndim != 1 or (
            times.size and not np.issubdtype(times.dtype, np.integer)
        ):
            raise ValueError(f"{name} must be a 1D array of integer sample indices.")
        return times

    # Keep channel and row for inspection. Do not deduplicate equal times.
    detections = []
    for ch, values in enumerate(indices_by_channel):
        times = validate_times(values, f"Channel {ch}")
        for row, time in enumerate(times):
            detections.append((int(time), ch, row))
    detections.sort()

    ks_times = validate_times(kilosort_spike_times, "Kilosort spike times")
    reference = sorted((int(time), row) for row, time in enumerate(ks_times))

    matches = []
    i = j = 0
    while i < len(detections) and j < len(reference):
        det_time, ch, det_row = detections[i]
        ks_time, ks_row = reference[j]

        if det_time < ks_time - tolerance_samples:
            i += 1  # This detection is too early for any remaining reference.
        elif ks_time < det_time - tolerance_samples:
            j += 1  # This reference is too early for any remaining detection.
        else:
            matches.append({
                "channel": ch,
                "detection_row": det_row,
                "detection_sample": det_time,
                "kilosort_row": ks_row,
                "kilosort_sample": ks_time,
                "offset_samples": det_time - ks_time,
            })
            i += 1
            j += 1

    tp = len(matches)
    fp = len(detections) - tp
    fn = len(reference) - tp
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
        "matches": matches,
    }

if __name__ == "__main__":
    PREDEDUDPLICATION_FOLDER = "./Before_Deduplication/"
    POSTDEDUPLICATION_FOLDER = "./After_Deduplication/"
    
    # filename = "AL036_2020-03-11_stripe240_NatIm_g0_t0.imec0.ap.bin"
    # filepath = "./Neuropixel/AL036_2020-03-11/AL036_2020-03-11/"
    # ks_filepath = "./Neuropixel/AL036_2020-03-11/AL036_2020-03-11/ks"
    filename = "AL031_2020-01-16_bank1_NatIm_g0_t0.imec0.ap.bin"
    filepath = "./Neuropixel/AL031_2020-01-16/"
    ks_filepath = "./Neuropixel/AL031_2020-01-16/ks4"
    complete_filename = filepath + filename
    
    sampling_rate = 30000
    sampling_interval = 1 / sampling_rate
    num_rows = 385
    num_channels = 384
    window_size = 200
    max_dt_ms = 0.5
    max_dist_um = 75.0
    neo_multiplier = 80
    abs_multiplier = 4.2
    algo_used = "kilosort" # "NEO" or "ABS" or "kilosort"
    
    total_samples = int(window_size * sampling_rate)
    spike_times = np.load(f"{ks_filepath}/spike_times.npy")
    spike_times = spike_times[spike_times < total_samples]
    channel_map = np.load(f"{ks_filepath}/channel_map.npy")
    channel_pos = np.load(f"{ks_filepath}/channel_positions.npy") # shape (384, 2)
    
    pre_detected_time = []
    pre_event_density = []
    for i in range(num_channels):
        detected_time = np.load(f"{PREDEDUDPLICATION_FOLDER}spike_time_channel_{i}.npy")
        pre_detected_time.append(detected_time)
        event_density = np.load(f"{PREDEDUDPLICATION_FOLDER}spike_event_density_channel_{i}.npy")
        pre_event_density.append(event_density)

    post_detected_time = np.load(f"{POSTDEDUPLICATION_FOLDER}dv_detected_spike_times.npy")
    post_detected_channels = np.load(f"{POSTDEDUPLICATION_FOLDER}dv_detected_channels.npy")

    # t_dv, raw_ch_dv, score_dv = flatten_detector(pre_detected_time, pre_event_density, detector_raw_ids=channel_map)
    # detection_idx_dv, detection_ch_dv, det_xy_dv, det_score_dv = deduplicate(
    #     t_dv, raw_ch_dv, score_dv, channel_map, channel_pos, max_dt_ms=max_dt_ms, max_dist_um=max_dist_um
    # )
    # metrics, pairs = match_events(spike_times, detection_idx_dv, max_dt_ms=max_dt_ms, max_dist_um=max_dist_um, ks_xy=None, det_xy=None)

    """
        Test for new deduplicate method & metric
    """
    