import numpy as np
import matplotlib.pyplot as plt
# First we'll check the timestamp before deduplication across all 384 channels
# Then we'll check the timestamp after deduplication across all 384 channels
# plotted via pyplot, where y channel is the channel number and x is the timestamp of the detected spike
if __name__ == "__main__":
    """
        Dataset downloaded from: https://figshare.le.ac.uk/articles/dataset/Simulated_dataset/11897595?file=21819066
    """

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
    max_dist_um = 50.0
    neo_multiplier = 80
    abs_multiplier = 4.2
    algo_used = "kilosort" # "NEO" or "ABS" or "kilosort"

    total_samples = int(window_size * sampling_rate)
    spike_times = np.load(f"{ks_filepath}/spike_times.npy")
    spike_times = spike_times[spike_times < total_samples]

    pre_detected_time = []
    for i in range(num_channels):
        detected_time = np.load(f"{PREDEDUDPLICATION_FOLDER}spike_time_channel_{i}.npy")
        pre_detected_time.append(detected_time)

    post_detected_time = np.load(f"{POSTDEDUPLICATION_FOLDER}dv_detected_spike_times.npy")
    post_detected_channels = np.load(f"{POSTDEDUPLICATION_FOLDER}dv_detected_channels.npy")
    print(f"Post deduplication detected spike times shape: {post_detected_channels.shape}")
    for i in range(num_channels):
        chosen_channel = np.where(post_detected_channels == i)[0]
        print(i, chosen_channel.shape)

    # Plot the pre-deduplication spike times across all channels
    # fig, ax = plt.subplots(1, 1, figsize=(10, 12))
    # for i in range(num_channels):
    #     chosen_idx = np.where(pre_detected_time[i] < 300)[0]
    #     ax.scatter(pre_detected_time[i][chosen_idx], [i] * len(chosen_idx), c='blue', s=1, marker="*")
    # ax.set_xlabel("Index")
    # ax.set_ylabel("Channel ID")
    # plt.tight_layout()
    # plt.savefig("pre_deduplication_spike_times.jpg", dpi=600)
    # plt.close()

    # # plot the post-deduplication spike times across all channels
    # fig, ax = plt.subplots(1, 1, figsize=(10, 12))
    # for i in range(num_channels):
    #     chosen_channel = np.where(post_detected_channels == i)[0]
    #     chosen_idx = np.where(post_detected_time[chosen_channel] < 300)[0]
    #     ax.scatter(post_detected_time[chosen_idx], [i] * len(chosen_idx), c='red', s=1, marker="*")
    # ax.set_xlabel("Index")
    # ax.set_ylabel("Channel ID")
    # plt.tight_layout()
    # plt.savefig("post_deduplication_spike_times.jpg", dpi=600)
    # plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(20, 15), sharey=True)
    for i in range(num_channels):
        # chosen_idx = np.where((1000 < pre_detected_time[i]) & (pre_detected_time[i] < 2000))[0]
        chosen_idx = np.where(pre_detected_time[i] < 300)[0]
        ax[0].scatter(pre_detected_time[i][chosen_idx], [i] * len(chosen_idx), c='blue', s=1, marker="*")
    ax[0].set_xlabel("Index")
    ax[0].set_ylabel("Channel ID")

    for i in range(num_channels):
        chosen_channel = np.where(post_detected_channels == i)[0]
        # chosen_idx = np.where((1000 < post_detected_time[chosen_channel]) & (post_detected_time[chosen_channel] < 2000))[0]
        chosen_idx = chosen_channel[post_detected_time[chosen_channel] < 300]
        ax[1].scatter(post_detected_time[chosen_idx], [i] * len(chosen_idx), c='red', s=1, marker="*")
    ax[1].set_xlabel("Index")

    ax[0].set_xlim(0, 300)
    ax[1].set_xlim(0, 300)

    plt.tight_layout()
    plt.savefig("pre_post_deduplication_spike_times.jpg", dpi=600)
    plt.close()