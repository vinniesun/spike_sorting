import os
import numpy as np
from tqdm import tqdm
from datetime import datetime

from scipy.signal import find_peaks
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist

def neo_labeling(raw_signal, neo_multiplier=80, gt_window=3, num_channels=384):
    neo = np.power(raw_signal, 2) - \
          np.multiply(
              np.hstack((np.zeros((1)), raw_signal))[:-1],
              np.hstack((raw_signal, np.zeros((1))))[:-1]
          )
    neo = np.power(neo, 2) - \
          np.multiply(
              np.hstack((np.zeros((1)), neo))[:-1],
              np.hstack((neo, np.zeros((1))))[:-1]
          )
    thd = np.mean(neo) * neo_multiplier # shape: (384, 1)
    # print(f"Neo Thresholding Value: {thd}")

    # Original
    label = np.where(neo > thd)[0] # (300000)

    # divide into contiguous blocks for each threshold crossing
    split_at = np.flatnonzero(np.diff(label) != 1) + 1
    blocks = np.split(label, split_at) if label.size else [] # return a list
    
    # find the peak voltage at each block
    peak_indices = [block[np.argmax(np.abs(raw_signal[block]))] for block in blocks if block.size > 0]
    peak_voltage = raw_signal[peak_indices]
    label = np.array([block[0] for block in blocks if block.size > 0]) # take the first index of each block
    
    # # remove instances within 15 index of each other
    # kept = []
    # for value in label:
    #     if not kept or value - kept[-1] > 15:
    #         kept.append(value)
    
    # label = np.array(kept)
    
    # New
    # spd_label = np.zeros_like(raw_signal)
    # for i in range(num_channels):
    #     spk_idx = np.where(neo[i, :] > thd[i, :])[0]
    #     spk_idx += 24
    #     spk_idx = spk_idx.astype(int)
    #     for idx in spk_idx:
    #         spd_label[i, idx-gt_window:idx+gt_window+1] = 1

    return label, peak_voltage

def abs_labeling(raw_signal, abs_threshold_multiplier=1.0, min_peak_distance=150):
    abs_threshold = 4 * np.median(np.abs(raw_signal) / 0.6745) * abs_threshold_multiplier
    # print(f"Absolute Thresholding Value: {abs_threshold}")

    # Original Approach
    # label = np.where(raw_signal > abs_threshold)[0]
    
    # # divide into contiguous blocks for each threshold crossing
    # split_at = np.flatnonzero(np.diff(label) != 1) + 1
    # blocks = np.split(label, split_at) if label.size else [] # return a list

    # # find the peak voltage at each block
    # peak_indices = [block[np.argmax(np.abs(raw_signal[block]))] for block in blocks if block.size > 0]
    # peak_voltage = raw_signal[peak_indices]
    # label = np.array([block[0] for block in blocks if block.size > 0]) # take the first index of each block

    # # # remove instances within 15 index of each other
    # # kept = []
    # # for value in label:
    # #     if not kept or value - kept[-1] > 15:
    # #         kept.append(value)

    # # label = np.array(kept)

    # New Approach
    label, _ = find_peaks(
        np.abs(raw_signal), height=abs_threshold, distance=min_peak_distance
    )
    peak_voltage = np.abs(raw_signal[label])

    return label, peak_voltage

def evaluate_timestamps(a, b, tolerance=15):
    i, j, tp, fp, fn = 0, 0, 0, 0, 0

    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= tolerance:
            tp += 1
            i += 1
            j += 1
        elif b[j] < a[i]:
            fp += 1
            j += 1
        else:
            fn += 1
            i += 1

    # remaining predictions are FP
    while j < len(b):
        fp += 1
        j += 1

    # remaining ground truth are FN
    while i < len(a):
        fn += 1
        i += 1

    return tp, fp, fn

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
                fs=30_000, max_dt_ms=0.4, max_dist_um=50.0):
    """Greedy NMS; return retained times, raw channels, positions, and scores."""
    channel_map = np.asarray(channel_map).reshape(-1)
    channel_pos = np.asarray(channel_pos)
    if channel_pos.shape != (len(channel_map), 2):
        raise ValueError("channel_pos must have one [x, y] row per channel_map entry.")

    raw_to_row = {int(ch): i for i, ch in enumerate(channel_map)}
    rows = np.array([raw_to_row.get(int(ch), -1) for ch in raw_chans], dtype=np.int64)
    # Restrict the comparison to the channels Kilosort had access to.
    order = np.flatnonzero(rows >= 0)
    order = order[np.argsort(times[order], kind="stable")]
    t, ch, row, score = times[order], raw_chans[order], rows[order], scores[order]

    dt = int(fs * max_dt_ms / 1000)
    nearby = cdist(channel_pos, channel_pos) <= max_dist_um # remove spatial constraint
    lo = np.searchsorted(t, t - dt, side="left")
    hi = np.searchsorted(t, t + dt, side="right")

    suppressed = np.zeros(t.size, dtype=bool)
    keep = np.zeros(t.size, dtype=bool)
    # Highest score first; ties go to earlier time, then lower raw channel ID.
    for i in np.lexsort((ch, t, -score)):
        if suppressed[i]:
            continue
        keep[i] = True
        # spatial constraint: only suppress events on nearby channels
        sl = slice(lo[i], hi[i])
        suppressed[sl] |= nearby[row[i], row[sl]]
        # # time constraint only
        # suppressed[lo[i]:hi[i]] = True

    return t[keep], ch[keep], channel_pos[row[keep]], score[keep]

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
        "accuracy": tp / (tp + fp + fn) if tp + fp + fn else np.nan,
        "precision": tp / dtimes.size if dtimes.size else np.nan,
        "recall": tp / kt.size if kt.size else np.nan,
        "f1": 2 * tp / (kt.size + dtimes.size) if kt.size + dtimes.size else np.nan,
    }, pairs

if __name__ == "__main__":
    TRAINING_LOG_PATH = "./spike_detection_training_log"
    if not os.path.exists(TRAINING_LOG_PATH):
        os.makedirs(TRAINING_LOG_PATH)
    TRAINING_LOG_NAME = f"{TRAINING_LOG_PATH}/training_log_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.txt"
    DETECTION_IDX = f"Neuropixel_Spike_Detection_IDX.txt"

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
    max_dist_um = 100.0
    neo_multiplier = 80
    abs_multiplier = 1.0
    algo_used = "ABS" # "NEO" or "ABS"
    print(f"Using {algo_used} for Comparison with Kilosort4")
    
    total_samples = int(window_size * sampling_rate)

    raw_datas = []
    for i in tqdm(range(num_channels), desc="Loading Raw Data"):
        raw_data = np.array(np.load(f"{filepath}raw_data_filtered_channel_{i}.npy"))
        raw_datas.append(raw_data)
    # raw_datas = np.array(raw_datas) # Takes way too long and too much memory!
    channel_map = np.load(f"{ks_filepath}/channel_map.npy")
    channel_pos = np.load(f"{ks_filepath}/channel_positions.npy") # shape (384, 2)
    spike_times = np.load(f"{ks_filepath}/spike_times.npy")
    spike_times = spike_times[spike_times < total_samples]

    # print(f"Sanity Check. spike_times shape: {spike_times.shape}, channel_map shape: {channel_map.shape}")
    # print(f"Channel positions shape: {channel_pos.shape}")

    complete_timestamps, complete_peak_voltages = [], []
    for i in tqdm(range(num_channels), desc="Processing Channels for Spike Detection"):
        if algo_used == "NEO":
            algo_timestamps, peak_voltage = neo_labeling(raw_datas[i], neo_multiplier=neo_multiplier)
        elif algo_used == "ABS":
            algo_timestamps, peak_voltage = abs_labeling(raw_datas[i], abs_threshold_multiplier=abs_multiplier)
        else:
            raise ValueError("Invalid algo_used. Choose either 'NEO' or 'ABS'.")

        complete_timestamps.append(algo_timestamps)
        complete_peak_voltages.append(peak_voltage)

    t, raw_ch, score = flatten_detector(complete_timestamps, complete_peak_voltages, detector_raw_ids=channel_map)
    print(f"Pre deduplication, we have {t.shape} detected spikes")
    detection_idx, detection_ch, det_xy, det_score = deduplicate(
        t, raw_ch, score, channel_map, channel_pos, max_dt_ms=max_dt_ms, max_dist_um=max_dist_um
    )
    print(f"Post dedepulication, we have {detection_idx.shape} detected spikes. GT has {spike_times.shape} spikes")
    metrics, pairs = match_events(spike_times, detection_idx, max_dt_ms=max_dt_ms, max_dist_um=max_dist_um, ks_xy=None, det_xy=None)

    print(*(f"{k}: {v}" for k, v in metrics.items()), sep="\n")

    # for i in range(num_channels):
    #     tp, fp, fn = evaluate_timestamps(gt_spike_times[i], algo_timestamps)
