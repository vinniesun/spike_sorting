import os
from datetime import datetime

import matplotlib
import numpy as np

matplotlib.use("Agg")  # Important for multiprocessing / saving without GUI
from multiprocessing import Pool, cpu_count

import matplotlib.pyplot as plt
from tqdm import tqdm

from utils import (
    dv_to_lif_spike_gen,
)


def make_plot(args):
    (
        filtered_signal_aligned,
        spk_train_dv_aligned,
        output_path,
    ) = args

    fig, ax = plt.subplots(2, 1, figsize=(10, 9))
    
    ax[0].plot(filtered_signal_aligned, color='b', label="V(t)")
    
    ax[1].stem(spk_train_dv_aligned, linefmt='b-', markerfmt='go', basefmt='r-', label=r"$S_{dm}(t)$")
    
    ax[0].legend(loc="upper right")
    ax[1].legend(loc="upper right")
    
    # ax[0].set_ylim([-2.0, 2.0])
    ax[0].set_xlim([0, filtered_signal_aligned.shape[0] - 1])
    ax[1].set_xlim([0, filtered_signal_aligned.shape[0] - 1])
    
    ax[0].minorticks_on()
    ax[0].grid(which="both", linestyle="--", linewidth=0.5, alpha=0.5, color="gray")
    ax[1].minorticks_on()
    ax[1].grid(which="both", linestyle="--", linewidth=0.5, alpha=0.5, color="gray")
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    """
        Dataset downloaded from: https://figshare.le.ac.uk/articles/dataset/Simulated_dataset/11897595?file=21819066
    """

    TRAINING_LOG_PATH = "./spike_detection_training_log"
    if not os.path.exists(TRAINING_LOG_PATH):
        os.makedirs(TRAINING_LOG_PATH)
    TRAINING_LOG_NAME = f"{TRAINING_LOG_PATH}/training_log_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.txt"
    DETECTION_IDX = "Neuropixel_Spike_Detection_IDX.txt"

    NEUROPIXEL_DV_PATH = "./Neuropixel_DV"
    if not os.path.exists(NEUROPIXEL_DV_PATH):
        os.makedirs(NEUROPIXEL_DV_PATH)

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

    total_samples = int(window_size * sampling_rate)

    selected_channel = 0
    lif_threshold_multiplier = 2
    lif_tau_multiplier = 1
    examine_window_size = 10 # 0.33ms
    spike_detection_threshold = 4
    R = 5
    skip_forward_window_size = 15

    reset_mechanism = "subtract"

    spike_amplitudes = []
    with open("Neuropixel_Spike_Amplitudes.txt", "r") as f:
        lines = f.readlines()
    for line in lines:
        _, amp = line.split(" = ")
        spike_amplitudes.append(float(amp))
    spike_amplitudes = np.array(spike_amplitudes)

    raw_data = np.array(np.load(f"{filepath}raw_data_filtered_channel_{selected_channel}.npy"))

    lif_tau = lif_tau_multiplier * (1 / sampling_rate)
    lif_threshold = spike_amplitudes[selected_channel] * lif_threshold_multiplier

    dv_u_hist, spike_train, dv_time_lif = dv_to_lif_spike_gen(
        signal=raw_data,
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
        if not kept or x - kept[-1] > skip_forward_window_size:
            kept.append(x)
    detected_time = np.array(kept, dtype=int)
    event_density = counts[detected_time]
    print(f"Channel {selected_channel}: Detected {detected_time.shape} spikes by DV-based spike detection")

    plot_tasks = []
    for i in range(len(detected_time)):
        output_path = f"Neuropixel_example_dv_train/detected_spike_{detected_time[i]}.jpg"
        raw_signal = raw_data[detected_time[i]-36:detected_time[i]+36]
        dv_signal = spike_train[detected_time[i]-36:detected_time[i]+36]
        plot_tasks.append((raw_signal, dv_signal, output_path))

    with Pool(processes=cpu_count() // 2) as pool:
        list(
            tqdm(pool.imap_unordered(make_plot, plot_tasks), total=len(plot_tasks), desc=f"Saving {filename} spikes", leave=False, dynamic_ncols=True)
        )

    # with open(TRAINING_LOG_NAME, "a") as f:
    #     f.write(f"Channel: {selected_channel}, Lif Threshold Multiplier: {lif_threshold_multiplier}, Lif Tau Multiplier: {lif_tau_multiplier}, Examine Window Size: {examine_window_size}, Spike Detection Threshold: {spike_detection_threshold}, R: {R}\n")
    #     f.write(f"Spike Train Shape: {spike_train_spk_time.shape}\n")
    #     f.write("\n")

    np.save(f"{NEUROPIXEL_DV_PATH}/dv_u_hist_channel_{selected_channel}_{lif_threshold_multiplier}_{lif_tau_multiplier}_{examine_window_size}_{spike_detection_threshold}_{R}.npy", detected_time)
