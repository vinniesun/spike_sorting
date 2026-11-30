import os
import numpy as np
from tqdm import tqdm
from datetime import datetime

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
    
    # Original
    label = np.where(neo > thd)[0] # (300000)

    kept = []
    for value in label:
        if not kept or value - kept[-1] > 15:
            kept.append(value)
    
    label = np.array(kept)
    
    # New
    # spd_label = np.zeros_like(raw_signal)
    # for i in range(num_channels):
    #     spk_idx = np.where(neo[i, :] > thd[i, :])[0]
    #     spk_idx += 24
    #     spk_idx = spk_idx.astype(int)
    #     for idx in spk_idx:
    #         spd_label[i, idx-gt_window:idx+gt_window+1] = 1

    return label

def abs_labeling(raw_signal, abs_threshold_multiplier=1.0):
    abs_threshold = 4 * np.median(np.abs(raw_signal) / 0.6745) * abs_threshold_multiplier

    label = np.where(raw_signal > abs_threshold)[0]
    # remove instances within 15 index of each other

    kept = []
    for value in label:
        if not kept or value - kept[-1] > 15:
            kept.append(value)

    label = np.array(kept)

    return label

def evaluate_timestamps(a, b, tolerance=15):
    i, j, tp, fp, fn = 0, 0, 0, 0, 0

    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= tolerance:
            tp += 1
            i += 1
            j += 1
        elif b[i] < a[j]:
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

if __name__ == "__main__":
    TRAINING_LOG_PATH = "./spike_detection_training_log"
    if not os.path.exists(TRAINING_LOG_PATH):
        os.makedirs(TRAINING_LOG_PATH)
    TRAINING_LOG_NAME = f"{TRAINING_LOG_PATH}/training_log_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.txt"
    DETECTION_IDX = f"Neuropixel_Spike_Detection_IDX.txt"

    filename = "AL036_2020-03-11_stripe240_NatIm_g0_t0.imec0.ap.bin"
    filepath = "./Neuropixel/AL036_2020-03-11/AL036_2020-03-11/"
    complete_filename = filepath + filename
    ks_filepath = "./Neuropixel/AL036_2020-03-11/AL036_2020-03-11/ks"
    
    sampling_rate = 30000
    sampling_interval = 1 / sampling_rate
    num_rows = 385
    num_channels = 384
    window_size = 200
    algo_used = "NEO" # "NEO" or "ABS"
    
    total_samples = int(window_size * sampling_rate)

    raw_datas = []
    gt_spike_times = []
    for i in range(num_channels):
        raw_data = np.array(np.load(f"{filepath}raw_data_filtered_channel_{i}.npy"))
        raw_datas.append(raw_data)
        spike_time = np.load(f"{filepath}/spike_times_channel_{i}.npy")
        gt_spike_times.append(spike_time)
        print(f"Channel {i} spike times shape: {spike_time.shape}")
    raw_datas = np.array(raw_datas)

    for i in range(num_channels):
        if algo_used == "NEO":
            algo_timestamps = neo_labeling(raw_datas[i], neo_multiplier=80)
        elif algo_used == "ABS":
            algo_timestamps = abs_labeling(raw_datas[i], abs_threshold_multiplier=1.0)
        else:
            raise ValueError("Invalid algo_used. Choose either 'NEO' or 'ABS'.")

        print(algo_timestamps.shape)

    # for i in range(num_channels):
    #     tp, fp, fn = evaluate_timestamps(gt_spike_times[i], algo_timestamps)
