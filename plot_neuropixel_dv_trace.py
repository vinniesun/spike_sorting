import os
import numpy as np
import matplotlib.pyplot as plt

from tqdm import tqdm

from utils import dv_to_lif_spike_gen

if __name__ == "__main__":
    """
        Dataset downloaded from: https://figshare.le.ac.uk/articles/dataset/Simulated_dataset/11897595?file=21819066
    """
    CHANNEL_SNR_FILE = "Neuropixel_SNRs.txt"
    PREDEDUDPLICATION_FOLDER = "./Before_Deduplication/"
    POSTDEDUPLICATION_FOLDER = "./After_Deduplication/"
    DV_TRACE_FOLDER = "./Neuropixel_DV_Trace/"
    if not os.path.exists(DV_TRACE_FOLDER):
        os.makedirs(DV_TRACE_FOLDER)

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

    lif_threshold_multiplier = 5
    lif_tau_multiplier = 1
    examine_window_size = 10 # 0.33ms
    spike_detection_threshold = 2
    R = 5

    reset_mechanism = "subtract" # "none", "subtract", "zero"
    skip_forward_window_size = 15 # 0.5ms

    spike_amplitudes = []
    with open("Neuropixel_Spike_Amplitudes.txt", "r") as f:
        lines = f.readlines()
    for line in lines:
        _, amp = line.split(" = ")
        spike_amplitudes.append(float(amp))
    spike_amplitudes = np.array(spike_amplitudes)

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

    for i in tqdm(range(num_channels), desc="Processing Channels for Spike Detection"):
        lif_tau = lif_tau_multiplier * (1 / sampling_rate)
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
            if not kept or x - kept[-1] > skip_forward_window_size:
                kept.append(x)
        detected_time = np.array(kept, dtype=int)

        fig, ax = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
        ax[0].plot(raw_datas[i][:100])
        ax[1].plot(dv_u_hist[:100])
        ax[1].axhline(y=lif_threshold, color='r', linestyle='--', label='LIF Threshold')
        ax[2].stem(spike_train[:100], linefmt='r-', markerfmt='ro', basefmt='k-')
        idx = np.where(detected_time < 100)[0]
        if idx.size:
            ax[3].scatter(detected_time[idx], [1]*len(detected_time[idx]), c='blue', s=5, marker="*")
            ax[3].set_xlim(0, 100)
        ax[0].set_xlim(0, 100)
        ax[1].set_xlim(0, 100)
        ax[2].set_xlim(0, 100)
        plt.tight_layout()
        plt.savefig(f"{DV_TRACE_FOLDER}channel_{i}_dv_trace.jpg", dpi=600)
        plt.close()