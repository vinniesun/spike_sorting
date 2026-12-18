import numpy as np
import matplotlib.pyplot as plt

import torch

from sklearn.decomposition import PCA
from torch.utils.data import DataLoader

from model import Conv1DLSTMAE
from utils import (
    IntracorticalDataset,
    load_dataset_intracortical,
    train_test_split_spike_detection,
    create_training_dataset_spike_detection,
    dv_to_lif_spike_gen,
    generate_event_stream_dm
)

def fig2d(spike_templates, spike_templates_spike_train, spike_templates_dv, filename):
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))

    ax[0].plot(spike_templates[0], color="blue", linewidth=2)
    ax[0].plot(spike_templates[1] + 3, color="red", linewidth=2)
    ax[0].plot(spike_templates[2] + 6, color="green", linewidth=2)

    ax[1].stem(spike_templates_spike_train[0], linefmt='b-', markerfmt=' ', basefmt=" ")
    ax[1].stem(spike_templates_dv[0] + 6, linefmt='b-', markerfmt=' ', bottom=6, basefmt=" ")
    ax[1].stem(spike_templates_spike_train[1] + 10, linefmt='r-', markerfmt=' ', bottom=10, basefmt=" ")
    ax[1].stem(spike_templates_dv[1] + 16, linefmt='r-', markerfmt=' ', bottom=16, basefmt=" ")
    ax[1].stem(spike_templates_spike_train[2] + 20, linefmt='g-', markerfmt=' ', bottom=20, basefmt=" ")
    ax[1].stem(spike_templates_dv[2] + 26, linefmt='g-', markerfmt=' ', bottom=26, basefmt=" ")

    # ax[2].stem(spike_templates_dv[0], linefmt='b-', markerfmt=' ', basefmt=" ")
    # ax[2].stem(spike_templates_dv[1] + 3, linefmt='r-', markerfmt=' ', bottom=3, basefmt=" ")
    # ax[2].stem(spike_templates_dv[2] + 6, linefmt='g-', markerfmt=' ', bottom=6, basefmt=" ")

    ax[0].set_xticks([])
    ax[0].set_yticks([])
    ax[1].set_xticks([])
    ax[1].set_yticks([])
    # ax[2].set_xticks([])
    # ax[2].set_yticks([])

    # Hide all spines
    ax[0].spines[:].set_visible(False)
    ax[1].spines[:].set_visible(False)
    # ax[2].spines[:].set_visible(False)

    plt.tight_layout()
    plt.savefig("final_figures/fig2d_" + filename + ".jpg", dpi=600)
    plt.savefig("final_figures/fig2d_" + filename + ".eps", format="eps")
    plt.close()

if __name__ == "__main__":
    filepath = "./intracortical_dataset/"

    colours = ["black", "blue", "green"]

    """
    Plot for Figure 1b ~ 1e
    """
    spike_alignment_signals, spike_alignment_labels = [], []
    for difficulty in ["Easy1"]:
        for i, noise_level in enumerate(["005"]):
            filename = f"C_{difficulty}_noise{noise_level}.mat"

            signal, spike_class_label, spike_times, sampling_interval, \
            sampling_rate, spike_pulse_1ms_idx_length, spike_classes, \
            filtered_signal = load_dataset_intracortical(filepath, filename)

            on_threshold = 0.2
            off_threshold = -0.2
            event_stream = generate_event_stream_dm(
                filtered_signal, on_threshold, off_threshold
            )
            spike_train = np.zeros_like(signal)
            spike_train[event_stream[:, 0].astype(int)] = (
                event_stream[:, 1] - event_stream[:, 2]
            )

            lif_threshold = 0.4
            lif_tau = 1 * (1/24000)
            dv_u_hist, dv_spike_train, dv_time_lif = dv_to_lif_spike_gen(
                signal=filtered_signal,
                lif_threshold=lif_threshold,
                sampling_interval=sampling_interval,
                lif_tau=lif_tau,
                R=5,
                reset_mechanism="subtract"
            )

            spike_templates, spike_template_spike_train = [], []
            spike_template_dv = []
            for j in range(20, 31):
                spike_time = spike_times[j]
                spike_templates.append(filtered_signal[spike_time - 32:spike_time + 50])
                spike_template_spike_train.append(spike_train[spike_time - 32:spike_time + 50])
                spike_template_dv.append(dv_spike_train[spike_time - 32:spike_time + 50])

            fig2d(spike_templates, spike_template_spike_train, spike_template_dv, filename[:-4])
            