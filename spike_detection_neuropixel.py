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

from utils import (
    dv_to_lif_spike_gen,
)

def plot_example_dv_trains(raw_data, dv_all_channels, gt_spike_times, spike_clusters, pc_features_ind):
    # plot some dv_spike_train to verify
    for i in tqdm(range(10), desc="Plotting DV spike trains"):
        spike_time = gt_spike_times[i]
        cluster_id = spike_clusters[i]
        affected_channels = pc_features_ind[cluster_id]
    
        for ac in affected_channels:
            fig, ax = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    
            signal = raw_data[ac, spike_time-50:spike_time+50]
            curr_spk_train = dv_all_channels[ac, spike_time-50:spike_time+50]
            time = np.arange(signal.shape[0])
    
            ax[0].plot(signal)
            ax[0].axvline(x=50, color='r', linestyle='--')
    
            pos_idx = np.where(curr_spk_train > 0)[0]
            neg_idx = np.where(curr_spk_train < 0)[0]
            ax[1].eventplot(pos_idx, lineoffsets=1, colors='r', linelengths=0.5, label="On Events")
            ax[1].eventplot(neg_idx, lineoffsets=0, colors='b', linelengths=0.5, label="Off Events")
    
            ax[1].legend(loc="best")
    
            ax[0].set_xlim(time[0], time[-1])
            ax[1].set_xlim(time[0], time[-1])
    
            plt.tight_layout()
            plt.savefig(f"Neuropixel_example_dv_train/channel_{ac}_cluster_{cluster_id}.png")
            plt.close()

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

def abs_labeling(raw_signal, abs_threshold_multiplier=4.0):
    abs_threshold = abs_threshold_multiplier * np.median(np.abs(raw_signal) / 0.6745)
    # print(f"Absolute Thresholding Value: {abs_threshold}")

    label = np.where(raw_signal > abs_threshold)[0]
    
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

    return label, peak_voltage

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
        "Accuracy": tp / (tp + fp + fn) if tp + fp + fn else np.nan,
        "precision": tp / dtimes.size if dtimes.size else np.nan,
        "recall": tp / kt.size if kt.size else np.nan,
        "f1": 2 * tp / (kt.size + dtimes.size) if kt.size + dtimes.size else np.nan,
    }, pairs

if __name__ == "__main__":
    """
        Dataset downloaded from: https://figshare.le.ac.uk/articles/dataset/Simulated_dataset/11897595?file=21819066
    """

    parser = argparse.ArgumentParser(description="Spike Detection on Neuropixel")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed") # 1337, 5673, 1234
    parser.add_argument("--sampling_rate", type=int, default=30000, help="Sampling rate for Neuropixel Dataset")
    parser.add_argument("--window_size", type=int, default=200, help="Window size for Neuropixel Dataset in seconds")
    parser.add_argument("--label_window_size", type=int, default=4, help="Window size for labeling spikes")
    parser.add_argument("--skip_forward_window_size", type=int, default=15, help="Window size for skipping forward in spike detection")
    parser.add_argument("--reset_mechanism", type=str, default="subtract", choices=["none", "subtract", "zero"], help="Reset mechanism for LIF neuron")
    
    args = parser.parse_args()

    TRAINING_LOG_PATH = "./spike_detection_training_log"
    if not os.path.exists(TRAINING_LOG_PATH):
        os.makedirs(TRAINING_LOG_PATH)
    TRAINING_LOG_NAME = f"{TRAINING_LOG_PATH}/training_log_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.txt"
    DETECTION_IDX = f"Neuropixel_Spike_Detection_IDX.txt"
    CHANNEL_SNR_FILE = "Neuropixel_SNRs.txt"

    PREDEDUDPLICATION_FOLDER = "./Before_Deduplication/"
    POSTDEDUPLICATION_FOLDER = "./After_Deduplication/"

    if not os.path.exists(PREDEDUDPLICATION_FOLDER):
        os.makedirs(PREDEDUDPLICATION_FOLDER)
    if not os.path.exists(POSTDEDUPLICATION_FOLDER):
        os.makedirs(POSTDEDUPLICATION_FOLDER)

    SEED = args.seed # 1337, 5673, 1234
    random.seed(SEED)
    np.random.seed(SEED)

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
    max_dist_um = 50.0
    neo_multiplier = 80
    abs_multiplier = 4.2
    algo_used = "kilosort" # "NEO" or "ABS" or "kilosort"
    print(f"Using {algo_used} for Comparison with dv-based Spike Detection")

    lif_threshold_multiplier = 5
    lif_tau_multiplier = 1
    examine_window_size = 10 # 0.33ms
    spike_detection_threshold = 2
    R = 5
    
    total_samples = int(window_size * sampling_rate)

    reset_mechanism = args.reset_mechanism # "none", "subtract", "zero"
    label_window_size = args.label_window_size
    skip_forward_window_size = args.skip_forward_window_size # 0.5ms

    spike_amplitudes = []
    with open("Neuropixel_Spike_Amplitudes.txt", "r") as f:
        lines = f.readlines()
    for line in lines:
        _, amp = line.split(" = ")
        spike_amplitudes.append(float(amp))
    spike_amplitudes = np.array(spike_amplitudes)
    # spike_amplitude = spike_amplitudes[args.chosen_channel] / 1e3 # shift from mV to V

    channel_snrs = []
    with open(CHANNEL_SNR_FILE, "r") as f:
        lines = f.readlines()
    for line in lines:
        _, snr = line.split(":")
        channel_snrs.append(float(snr))
    channel_snrs = np.array(channel_snrs)

    raw_datas = []
    for i in tqdm(range(num_channels), desc="Loading Raw Data"):
        raw_data = np.array(np.load(f"{filepath}raw_data_filtered_channel_{i}.npy"))
        raw_datas.append(raw_data)
    # raw_datas = np.array(raw_datas) # Takes way too long and too much memory!
    channel_map = np.load(f"{ks_filepath}/channel_map.npy")
    channel_pos = np.load(f"{ks_filepath}/channel_positions.npy") # shape (384, 2)
    spike_times = np.load(f"{ks_filepath}/spike_times.npy")
    spike_times = spike_times[spike_times < total_samples]

    label_timestamps, label_peak_voltages = [], []
    dv_detected_spike_times, dv_detected_event_density = [], []
    dm_spike_train = [] # add dm spike train
    for i in tqdm(range(num_channels), desc="Processing Channels for Spike Detection"):
        if algo_used == "NEO":
            algo_timestamps, peak_voltage = neo_labeling(raw_datas[i], neo_multiplier=neo_multiplier)
        elif algo_used == "ABS":
            algo_timestamps, peak_voltage = abs_labeling(raw_datas[i], abs_threshold_multiplier=abs_multiplier)
        elif algo_used == "kilosort":
            pass
        else:
            raise ValueError("Invalid algo_used. Choose either 'NEO' or 'ABS'.")
    
        if algo_used == "NEO" or algo_used == "ABS":
            label_timestamps.append(algo_timestamps)
            label_peak_voltages.append(peak_voltage)
    
        lif_tau = lif_tau_multiplier * (1 / sampling_rate)
        # current_snr = channel_snrs[i]
        # if current_snr <= 16:
        #     lif_threshold_multiplier = 4
        #     spike_detection_threshold = 3
        # elif current_snr > 16 and current_snr <= 20:
        #     lif_threshold_multiplier = 5
        #     spike_detection_threshold = 3
        # elif current_snr > 20:
        #     lif_threshold_multiplier = 6
        #     spike_detection_threshold = 4
        lif_threshold = spike_amplitudes[i] * lif_threshold_multiplier

        dv_u_hist, spike_train, dv_time_lif = dv_to_lif_spike_gen(
            signal=raw_datas[i],
            lif_threshold=lif_threshold,
            sampling_interval=sampling_interval,
            lif_tau=lif_tau,
            R=R,
            reset_mechanism=reset_mechanism
        )

        kernel = np.ones(examine_window_size, dtype=int)
        counts = np.convolve((spike_train != 0).astype(int), kernel, mode='full')[:len(spike_train)]
        initial_detected_time = np.where(counts > spike_detection_threshold)[0]

        starts = initial_detected_time[np.r_[0, np.flatnonzero(np.diff(initial_detected_time) != 1) + 1]] if initial_detected_time.size else initial_detected_time
        kept = []
        for x in starts:
            if x < 30:
                continue
            if not kept or x - kept[-1] > skip_forward_window_size:
                kept.append(x)
        detected_time = np.array(kept, dtype=int)
        event_density = counts[detected_time]

        dv_detected_spike_times.append(detected_time)
        dv_detected_event_density.append(event_density)

        np.save(f"{PREDEDUDPLICATION_FOLDER}spike_time_channel_{i}.npy", detected_time)
        np.save(f"{PREDEDUDPLICATION_FOLDER}spike_event_density_channel_{i}.npy", event_density)

    if algo_used == "ABS" or algo_used == "NEO":
        t_label, raw_ch_label, score_label = flatten_detector(label_timestamps, label_peak_voltages, detector_raw_ids=channel_map)
        t_dv, raw_ch_dv, score_dv = flatten_detector(dv_detected_spike_times, dv_detected_event_density, detector_raw_ids=channel_map)

        print(f"Pre deduplication, we have {t_label.shape} detected spikes in the label data")
        print(f"Pre deduplication, we have {t_dv.shape} detected spikes by DV")
        detection_idx_label, detection_ch_label, det_xy_label, det_score_label = deduplicate(
            t_label, raw_ch_label, score_label, channel_map, channel_pos, max_dt_ms=max_dt_ms, max_dist_um=max_dist_um
        )
        detection_idx_dv, detection_ch_dv, det_xy_dv, det_score_dv = deduplicate(
            t_dv, raw_ch_dv, score_dv, channel_map, channel_pos, max_dt_ms=max_dt_ms, max_dist_um=max_dist_um
        )
        print(f"Post deduplication, we have {detection_idx_label.shape} detected spikes in the label data")
        print(f"Post deduplication, we have {detection_idx_dv.shape} detected spikes by DV")
        metrics, pairs = match_events(detection_idx_label, detection_idx_dv, max_dt_ms=max_dt_ms, max_dist_um=max_dist_um, ks_xy=None, det_xy=None)
    elif algo_used == "kilosort":
        t_dv, raw_ch_dv, score_dv = flatten_detector(dv_detected_spike_times, dv_detected_event_density, detector_raw_ids=channel_map)
        detection_idx_dv, detection_ch_dv, det_xy_dv, det_score_dv = deduplicate(
            t_dv, raw_ch_dv, score_dv, channel_map, channel_pos, max_dt_ms=max_dt_ms, max_dist_um=max_dist_um
        )
        np.save(f"{POSTDEDUPLICATION_FOLDER}dv_detected_spike_times.npy", detection_idx_dv)
        np.save(f"{POSTDEDUPLICATION_FOLDER}dv_detected_channels.npy", detection_ch_dv)
        metrics, pairs = match_events(spike_times, detection_idx_dv, max_dt_ms=max_dt_ms, max_dist_um=max_dist_um, ks_xy=None, det_xy=None)

    print(*(f"{k}: {v}" for k, v in metrics.items()), sep="\n")
