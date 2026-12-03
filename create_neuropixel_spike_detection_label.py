"""
    When a neuron fires a spike, the waveform can be picked up by multiple channels.
    The goal for this script is to create a spike time label, which can determine which
    channels should pick up on the spike waveform.
    This way, we have a controlled ground truth for spike detection.
"""
import matplotlib
matplotlib.use("Agg")  # Important for multiprocessing / saving without GUI
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count

import numpy as np
from tqdm import tqdm


def plot_waveforms(args):
    tasks = args
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    for task in tasks:
        channel_id, waveform, spike_time = task
        ax.plot(waveform, label=f"Channel {channel_id}")
    ax.legend(loc="best")
    plt.savefig(f"neuropixel_spike_time_verification/spike_time_{spike_time}_waveform.png")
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

if __name__ == "__main__":
    ############ 
    # Dataset Downloaded from: https://rdr.ucl.ac.uk/articles/dataset/Chronic_recordings_from_Neuropixels_2_0_probes_in_mice/24411841
    #
    # To use the dataset, we need to install the following package through pip:
    # pip install mtscomp
    #
    # The decompress with the following command:
    # mtsdecomp Neuropixel_Dataset/AL036_2020-03-11/AL036_2020-03-11_stripe240_NatIm_g0_t0.imec0.ap.cbin \
    # -o Neuropixel_Dataset/AL036_2020-03-11/AL036_2020-03-11_stripe240_NatIm_g0_t0.imec0.ap.bin
    #
    # phy documentation: https://phy.readthedocs.io/en/latest/sorting_user_guide/
    #
    # Then we can run this code
    ############
    # filename = "AL036_2020-03-11_stripe240_NatIm_g0_t0.imec0.ap.bin"
    # filepath = "./Neuropixel/AL036_2020-03-11/AL036_2020-03-11/ks"
    # raw_filepath = "./Neuropixel/AL036_2020-03-11/AL036_2020-03-11/"
    filename = "AL031_2020-01-16_bank1_NatIm_g0_t0.imec0.ap.bin"
    filepath = "./Neuropixel/AL031_2020-01-16/ks4"
    raw_filepath = "./Neuropixel/AL031_2020-01-16/"

    spike_times = np.load(f"{filepath}/spike_times.npy")        # shape (3092428)
    channel_map = np.load(f"{filepath}/channel_map.npy")        # shape (384)
    channel_positions = np.load(f"{filepath}/channel_positions.npy") # shape (384, 2)
    spike_templates = np.load(f"{filepath}/spike_templates.npy")# original assignment before manual curation. shape (3092428)
    templates = np.load(f"{filepath}/templates.npy") # shape (384, 386)
    whiten_inv = np.load(f"{filepath}/whitening_mat_inv.npy") # shape (384, 384)

    print(f"Number of Spikes: {spike_times.shape}")
    print(f"Number of Channels: {channel_map.shape}")
    print(f"Channel Positions: {channel_positions.shape}")
    print(f"Number of Templates: {templates.shape}")

    # raw_data = []
    # for i in range(384):
    #     raw_data_channel = np.load(f"{raw_filepath}raw_data_filtered_channel_{i}.npy")
    #     raw_data.append(raw_data_channel)
    # raw_data = np.array(raw_data)

    total_samples = 200 * 30000
    spike_times = spike_times[spike_times < total_samples]

    top_k = 4
    templates_unwhitened = templates @ whiten_inv
    ptp = np.ptp(templates_unwhitened, axis=1)
    top_cols = np.argsort(ptp, axis=1)[:, -top_k:][:, ::-1]

    spike_time_by_channels = {}
    tasks = []
    for i in range(channel_map.shape[0]):
        spike_time_by_channels[i] = []
    for i, spike_time in tqdm(enumerate(spike_times)):
        template_id = spike_templates[i]
        
        raw_channel_idx = channel_map[top_cols[template_id]]

        for idx in raw_channel_idx:
            spike_time_by_channels[idx].append(spike_time)

            #     task = []
            #     for idx in raw_channel_idx:
            #         task.append((idx, raw_data[idx, spike_time-30:spike_time+30], spike_time))
            #     tasks.append(task)
            # with Pool(processes=cpu_count() // 2) as pool:
            #     list(
            #         tqdm(pool.imap_unordered(plot_waveforms, tasks), total=len(tasks), desc="Plotting Waveforms", leave=False, dynamic_ncols=True)
            #     )

    counts = np.array([len(spike_time_by_channels[i]) for i in range(channel_map.shape[0])])
    x = channel_positions[:, 0]
    y = channel_positions[:, 1]

    zero_mask = counts == 0
    
    fig, ax = plt.subplots(1, 2, figsize=(20, 12), sharey=True)

    ax[0].scatter(counts[~zero_mask], y[~zero_mask], s=15, alpha=0.7, label="active channels")
    ax[0].scatter(counts[zero_mask], y[zero_mask], s=25, color='red', marker="x", label="inactive channels")
    ax[0].set_xlabel("Num of Spikes")
    ax[0].set_ylabel("y-coord/depth (um)")
    ax[0].legend(loc="best")
    ax[0].grid(True, alpha=0.3)

    sc = ax[1].scatter(x[~zero_mask], y[~zero_mask], c=counts[~zero_mask], cmap='viridis', s=25)
    ax[1].scatter(x[zero_mask], y[zero_mask], color='red', marker='x', s=25, label='no spikes')
    ax[1].set_xlabel("x-coord (um)")
    ax[1].legend(loc="best")
    plt.colorbar(sc, ax=ax[1], label="Num of Spikes")

    plt.tight_layout()
    plt.savefig("neuropixel_verification.jpg", dpi=600, bbox_inches='tight')

    # save the spike time
    for i in tqdm(range(channel_map.shape[0])):
        to_save = np.array(spike_time_by_channels[i])
        if i == 0:
            print(f"spike_time_by_channels[{i}] has shape: {to_save.shape}")
        np.save(f"{raw_filepath}spike_times_channel_{i}.npy", to_save)