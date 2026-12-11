import os
import numpy as np
from tqdm import tqdm
from datetime import datetime

from scipy.signal import find_peaks
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from typing import Iterator, List, Tuple, Optional, Dict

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

def abs_labeling(raw_signal, abs_threshold_multiplier=4.0, min_peak_distance=150):
    abs_threshold = abs_threshold_multiplier * np.median(np.abs(raw_signal) / 0.6745)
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

def flatten_spike_lists(
    spike_times: List[np.ndarray],
    spike_amplitudes: List[np.ndarray],
    use_abs_amplitude: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Flatten per-channel spike lists into globally time-sorted 1D arrays.

    Parameters
    ----------
    spike_times : list of 1D np.ndarray
        Length N_channels (e.g., 384). Each array holds ascending timestamps.
    spike_amplitudes : list of 1D np.ndarray
        Length N_channels. Peak amplitudes corresponding to `spike_times`.
    use_abs_amplitude : bool
        If True, compare |amplitude| (recommended for negative extracellular spikes).

    Returns
    -------
    times, amplitudes, channels : 1D np.ndarray
        Globally sorted by `times`.
    """
    n_channels = len(spike_times)
    if len(spike_amplitudes) != n_channels:
        raise ValueError("spike_times and spike_amplitudes must have the same length.")

    lengths = np.array([len(t) for t in spike_times], dtype=np.int64)
    if lengths.sum() == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int32),
        )

    times = np.concatenate(spike_times)
    amplitudes = np.concatenate(spike_amplitudes)
    if use_abs_amplitude:
        amplitudes = np.abs(amplitudes)

    channels = np.repeat(np.arange(n_channels, dtype=np.int32), lengths)

    # Sort globally by timestamp for O(N log N) sliding-window queries
    order = np.argsort(times, kind="mergesort")
    return times[order], amplitudes[order], channels[order]

def build_spatial_adjacency(
    channel_positions: np.ndarray,
    radius_um: float = 50.0,
    include_same_channel: bool = True,
) -> np.ndarray:
    """
    Precompute a (N_channels, N_channels) boolean matrix of channels within `radius_um`.
    """
    n_channels = len(channel_positions)
    tree = cKDTree(channel_positions)
    pairs = tree.query_pairs(r=radius_um, output_type="ndarray")

    adj = np.zeros((n_channels, n_channels), dtype=bool)
    if len(pairs) > 0:
        adj[pairs[:, 0], pairs[:, 1]] = True
        adj[pairs[:, 1], pairs[:, 0]] = True

    if include_same_channel:
        np.fill_diagonal(adj, True)

    return adj

def iter_spatiotemporal_edges(
    times: np.ndarray,
    channels: np.ndarray,
    spatial_adj: np.ndarray,
    time_window: int, # in sample index
    chunk_size: int = 100_000,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """
    Yield vectorized chunks of (u, v) spike index pairs (with u < v) that satisfy:
        |times[v] - times[u]| <= time_window  AND  spatial_adj[ch[u], ch[v]] == True.
    """
    n_spikes = len(times)
    if n_spikes < 2:
        return

    # For each spike i, find the exclusive upper bound index within `time_window`
    right = np.searchsorted(times, times + time_window, side="right")
    counts = right - np.arange(n_spikes) - 1

    for start in range(0, n_spikes, chunk_size):
        end = min(start + chunk_size, n_spikes)
        c = counts[start:end]
        total_pairs = int(c.sum())
        if total_pairs == 0:
            continue

        idx = np.arange(start, end, dtype=np.int64)
        src = np.repeat(idx, c)

        # Vectorized segmented offsets: 1..c[k] for each active spike k
        c_act = c[c > 0]
        seg_starts = np.cumsum(c_act) - c_act
        offsets = np.arange(total_pairs, dtype=np.int64) - np.repeat(seg_starts, c_act) + 1
        dst = src + offsets

        # Keep only pairs whose channels are within the spatial radius
        mask = spatial_adj[channels[src], channels[dst]]
        if np.any(mask):
            yield src[mask], dst[mask]

def deduplicate_local_maxima(
    spike_times: List[np.ndarray],
    spike_amplitudes: List[np.ndarray],
    channel_positions: np.ndarray,
    time_window: int = 15,  # in sample index
    radius_um: float = 50.0,
    use_abs_amplitude: bool = True,
    chunk_size: int = 100_000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Non-greedy Method 1: Strict Spatio-Temporal Local Maxima.
    Keeps a spike iff no spatio-temporal neighbor has a strictly larger amplitude
    (ties are broken deterministically in favor of the earlier index).
    """
    times, amps, chs = flatten_spike_lists(
        spike_times, spike_amplitudes, use_abs_amplitude=use_abs_amplitude
    )
    n_spikes = len(times)
    if n_spikes == 0:
        return times, amps, chs

    spatial_adj = build_spatial_adjacency(channel_positions, radius_um=radius_um)
    is_local_max = np.ones(n_spikes, dtype=bool)

    for u, v in iter_spatiotemporal_edges(times, chs, spatial_adj, time_window, chunk_size):
        # If amp[u] < amp[v], u loses; otherwise (amp[u] >= amp[v]), v loses
        u_loses = amps[u] < amps[v]
        is_local_max[u[u_loses]] = False
        is_local_max[v[~u_loses]] = False

    return times[is_local_max], amps[is_local_max], chs[is_local_max]

def deduplicate_connected_components(
    spike_times: List[np.ndarray],
    spike_amplitudes: List[np.ndarray],
    channel_positions: np.ndarray,
    time_window: int = 15,
    radius_um: float = 50.0,
    use_abs_amplitude: bool = True,
    chunk_size: int = 100_000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Non-greedy Method 2: Graph Connected Components.
    Groups spatio-temporally linked spikes into connected components and keeps
    the single largest-amplitude spike in each component.
    """
    times, amps, chs = flatten_spike_lists(
        spike_times, spike_amplitudes, use_abs_amplitude=use_abs_amplitude
    )
    n_spikes = len(times)
    if n_spikes == 0:
        return times, amps, chs

    spatial_adj = build_spatial_adjacency(channel_positions, radius_um=radius_um)

    u_chunks, v_chunks = [], []
    for u, v in iter_spatiotemporal_edges(times, chs, spatial_adj, time_window, chunk_size):
        u_chunks.append(u)
        v_chunks.append(v)

    if not u_chunks:
        return times, amps, chs

    all_u = np.concatenate(u_chunks)
    all_v = np.concatenate(v_chunks)

    # Build sparse graph and find connected components
    data = np.ones(len(all_u), dtype=np.int8)
    graph = csr_matrix((data, (all_u, all_v)), shape=(n_spikes, n_spikes))
    _, labels = connected_components(graph, directed=False, return_labels=True)

    # Vectorized argmax per component: sort by (component_label ASC, amplitude DESC)
    order = np.lexsort((-amps, labels))
    sorted_labels = labels[order]

    first_in_comp = np.empty(n_spikes, dtype=bool)
    first_in_comp[0] = True
    first_in_comp[1:] = sorted_labels[1:] != sorted_labels[:-1]

    keep_idx = np.sort(order[first_in_comp])  # Restore ascending time order
    return times[keep_idx], amps[keep_idx], chs[keep_idx]

def unflatten_to_channel_lists(
    times: np.ndarray,
    amplitudes: np.ndarray,
    channels: np.ndarray,
    n_channels: int = 384,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Optional helper to convert deduplicated flat arrays back into a 384-element
    list of ascending per-channel arrays.
    """
    order = np.argsort(channels, kind="mergesort")  # Stable sort preserves time order
    ch_sorted = channels[order]
    t_sorted = times[order]
    a_sorted = amplitudes[order]

    counts = np.bincount(ch_sorted, minlength=n_channels)
    split_pts = np.cumsum(counts)[:-1]

    return np.split(t_sorted, split_pts), np.split(a_sorted, split_pts)

def match_spike_trains_1to1(
    pred_times: np.ndarray,
    gt_times: np.ndarray,
    tolerance: int = 15, # in sample index
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Find the maximum-cardinality 1-to-1 matching between two sorted 1D
    timestamp arrays where a pair (i, j) matches iff |pred[i] - gt[j]| <= tolerance.

    Returns
    -------
    matched_pred_idx, matched_gt_idx : 1D np.ndarray (int64)
        Indices of matched spikes in `pred_times` and `gt_times`.
    """
    n_pred = len(pred_times)
    n_gt = len(gt_times)
    if n_pred == 0 or n_gt == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    # Convert to Python lists for faster scalar iteration inside the while loop
    p_list = pred_times.tolist()
    g_list = gt_times.tolist()

    matched_p = []
    matched_g = []

    i = 0
    j = 0
    while i < n_pred and j < n_gt:
        diff = p_list[i] - g_list[j]
        if abs(diff) <= tolerance:
            matched_p.append(i)
            matched_g.append(j)
            i += 1
            j += 1
        elif diff < -tolerance:
            # pred[i] is too early to match gt[j] or any later gt spike (FP)
            i += 1
        else:
            # gt[j] is too early to match pred[i] or any later pred spike (FN)
            j += 1

    return np.asarray(matched_p, dtype=np.int64), np.asarray(matched_g, dtype=np.int64)


def evaluate_spike_detection(
    pred_times: np.ndarray,
    ks_spike_times: np.ndarray,
    tolerance: int = 15, # in sample index
    ks_sampling_rate: Optional[float] = None,
) -> Dict[str, float]:
    """
    Calculate Precision, Recall, and F1 of deduplicated spike times against Kilosort4.

    Parameters
    ----------
    pred_times : 1D np.ndarray
        Flattened deduplicated spike timestamps (e.g., from `deduplicate_local_maxima`).
    ks_spike_times : 1D np.ndarray
        Kilosort4 `spike_times.npy` (either already in the same units as `pred_times`,
        or in sample indices if `ks_sampling_rate` is provided).
    tolerance : int
        Half-window for a True Positive match (default: 0.0005 s = +/- 0.5 ms i.e. 15 samples ).
        Must be in the same units as `pred_times`.
    ks_sampling_rate : float, optional
        If `pred_times` is in seconds and `ks_spike_times` is in raw sample indices,
        pass the probe sampling rate (e.g., 30000.0) to convert `ks_spike_times` to seconds.

    Returns
    -------
    metrics : dict
        Dictionary containing TP, FP, FN, precision, recall, f1, and mean absolute jitter.
    """
    pred = np.asarray(pred_times, dtype=np.float64).ravel()
    gt = np.asarray(ks_spike_times, dtype=np.float64).ravel()

    # if ks_sampling_rate is not None:
    #     gt = gt / float(ks_sampling_rate)

    # Ensure both arrays are sorted in ascending order
    if pred.size > 1 and np.any(pred[1:] < pred[:-1]):
        pred = np.sort(pred)
    if gt.size > 1 and np.any(gt[1:] < gt[:-1]):
        gt = np.sort(gt)

    matched_p, matched_g = match_spike_trains_1to1(pred, gt, tolerance=tolerance)

    tp = int(len(matched_p))
    fp = int(len(pred) - tp)
    fn = int(len(gt) - tp)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Useful diagnostic: how closely aligned are your peak times to KS4's template times?
    mean_abs_jitter = (
        float(np.mean(np.abs(pred[matched_p] - gt[matched_g]))) if tp > 0 else np.nan
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "acc": tp / (tp + fp + fn) if tp + fp + fn else np.nan,
        "n_pred": int(len(pred)),
        "n_ks": int(len(gt)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_abs_jitter": mean_abs_jitter,
    }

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
    dedup_time_window = 15
    max_dist_um = 50.0
    neo_multiplier = 80
    abs_multiplier = 4.5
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

    # Method 1: Strict Spatio-Temporal Local Maxima (recommended)
    dedup_times, dedup_amps, dedup_chs = deduplicate_local_maxima(
        spike_times=complete_timestamps,          # list of 384 arrays (in seconds)
        spike_amplitudes=complete_peak_voltages, # list of 384 arrays
        channel_positions=channel_pos,
        time_window=dedup_time_window,                      # 15 sample indices
        radius_um=max_dist_um,                      # 50 um
        use_abs_amplitude=True,
    )
    # Method 2: Connected Components (if you want strict 1-per-cluster deduplication)
    # cc_times, cc_amps, cc_chs = deduplicate_connected_components(
    #     spike_times=complete_timestamps,
    #     spike_amplitudes=complete_peak_voltages,
    #     channel_positions=channel_pos,
    #     time_window=dedup_time_window,
    #     radius_um=max_dist_um,
    #     use_abs_amplitude=True,
    # )
    # 3. Evaluate against Kilosort4 (+/- 0.5 ms)
    metrics = evaluate_spike_detection(
        pred_times=dedup_times,
        ks_spike_times=spike_times,
        tolerance=dedup_time_window,         # +/- 0.5 ms
        ks_sampling_rate=None, # converts KS4 samples -> seconds; omit if already in seconds
    )

    print(*(f"{k}: {v}" for k, v in metrics.items()), sep="\n")

    # for i in range(num_channels):
    #     tp, fp, fn = evaluate_timestamps(gt_spike_times[i], algo_timestamps)
