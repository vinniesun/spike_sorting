import numpy as np
import matplotlib.pyplot as plt

import torch

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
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

def fig1b(signal, filename, colour):
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))

    ax.plot(signal, color=colour, linewidth=2)

    plt.tight_layout()
    plt.savefig("final_figures/fig1b_" + filename + ".jpg", dpi=600)
    plt.savefig("final_figures/fig1b_" + filename + ".eps", format="eps")
    plt.close()

def fig1c(signal, filename, colour):
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    
    ax.plot(signal, color=colour, linewidth=2)
    
    plt.tight_layout()
    plt.savefig("final_figures/fig1c_" + filename + ".jpg", dpi=600)
    plt.savefig("final_figures/fig1c_" + filename + ".eps", format="eps")
    plt.close()

def fig1d(signal, spike_templates, spike_template_idx, filename, colour):
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))

    ax.plot(signal, color=colour, linewidth=2)

    for i, (spike_template, (start, end)) in enumerate(zip(spike_templates, spike_template_idx)):
        ax.plot(np.arange(start, end), spike_template, color="red", linewidth=2)

    plt.tight_layout()
    plt.savefig("final_figures/fig1d_" + filename + ".jpg", dpi=600)
    plt.savefig("final_figures/fig1d_" + filename + ".eps", format="eps")
    plt.close()

def fig1e(spike_alignment_signals, spike_alignment_labels):
    fig, ax = plt.subplots(3, 1, figsize=(8, 6))

    for (signal, label) in zip(spike_alignment_signals, spike_alignment_labels):
        if label == 1:
            ax[0].plot(signal, color="blue", linewidth=2)
        elif label == 2:
            ax[1].plot(signal, color="green", linewidth=2)
        elif label == 3:
            ax[2].plot(signal, color="red", linewidth=2)

    plt.tight_layout()
    plt.savefig("final_figures/fig1e_aligned_spikes.jpg", dpi=600)
    plt.savefig("final_figures/fig1e_aligned_spikes.eps", format="eps")
    plt.close()

def fig1f(pca_result, labels_for_pca):
    fig, ax = plt.subplots(figsize=(8, 6))
    for i in range(len(spike_classes)):
        mask = labels_for_pca == i
        ax.scatter(pca_result[mask, 0], pca_result[mask, 1], color="black", marker="o")
    
    ax.set_xlabel("Feature 1", fontsize=axis_font_size)
    ax.set_ylabel("Feature 2", fontsize=axis_font_size)

    ax.set_xticks([])
    ax.set_yticks([])

    # Hide all spines
    ax.spines[:].set_visible(False)
    
    # Get current axis limits
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    
    # Arrow styling
    arrowprops = dict(
        arrowstyle='-|>',
        color='black',
        lw=1.5,
        mutation_scale=15,
        shrinkA=0,
        shrinkB=0
    )
    
    # X-axis arrow
    ax.annotate('', xy=(xmax, ymin), xytext=(xmin, ymin),
                arrowprops=arrowprops)
    
    # Y-axis arrow
    ax.annotate('', xy=(xmin, ymax), xytext=(xmin, ymin),
                arrowprops=arrowprops)
    
    plt.tight_layout()
    plt.savefig("final_figures/fig1f_pca.jpg", dpi=600)
    plt.savefig("final_figures/fig1f_pca.eps", format="eps")
    plt.close()

def fig1g(pca_result, labels_for_pca):
    colours = ['blue', 'green', 'red']
    
    fig, ax = plt.subplots(figsize=(8, 6))
    for i in range(len(spike_classes)):
        mask = labels_for_pca == i
        ax.scatter(pca_result[mask, 0], pca_result[mask, 1], color=colours[i])
    
    ax.set_xlabel("Feature 1", fontsize=axis_font_size)
    ax.set_ylabel("Feature 2", fontsize=axis_font_size)

    ax.set_xticks([])
    ax.set_yticks([])

    # Hide all spines
    ax.spines[:].set_visible(False)

    # Get current axis limits
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    # Arrow styling
    arrowprops = dict(
        arrowstyle='-|>',
        color='black',
        lw=1.5,
        mutation_scale=15,
        shrinkA=0,
        shrinkB=0
    )

    # X-axis arrow
    ax.annotate('', xy=(xmax, ymin), xytext=(xmin, ymin),
                arrowprops=arrowprops)

    # Y-axis arrow
    ax.annotate('', xy=(xmin, ymax), xytext=(xmin, ymin),
                arrowprops=arrowprops)
    
    plt.tight_layout()
    plt.savefig("final_figures/fig1g_pca.jpg", dpi=600)
    plt.savefig("final_figures/fig1g_pca.eps", format="eps")
    plt.close()

def fig8(kmeans, pca_result, labels_for_pca):
    colours = ['blue', 'green', 'red']
    
    fig, ax = plt.subplots(figsize=(8, 6))

    for i in range(len(spike_classes)):
        mask = labels_for_pca == i
        ax.scatter(pca_result[mask, 0], pca_result[mask, 1], color=colours[i])

    centroids = kmeans.cluster_centers_
    ax.scatter(centroids[:, 0], centroids[:, 1], color='black', marker='*', s=100, label='Centroids')

    ax.legend(loc='upper right', fontsize=14)
    ax.set_xlabel("Feature 1", fontsize=axis_font_size)
    ax.set_ylabel("Feature 2", fontsize=axis_font_size)
    
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Hide all spines
    ax.spines[:].set_visible(False)
    
    # Get current axis limits
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    
    # Arrow styling
    arrowprops = dict(
        arrowstyle='-|>',
        color='black',
        lw=1.5,
        mutation_scale=15,
        shrinkA=0,
        shrinkB=0
    )
    
    # X-axis arrow
    ax.annotate('', xy=(xmax, ymin), xytext=(xmin, ymin),
                arrowprops=arrowprops)
    
    # Y-axis arrow
    ax.annotate('', xy=(xmin, ymax), xytext=(xmin, ymin),
                arrowprops=arrowprops)
    
    plt.tight_layout()
    plt.savefig("final_figures/fig8.jpg", dpi=600)
    plt.savefig("final_figures/fig8.eps", format="eps")
    plt.close()

if __name__ == "__main__":
    filepath = "./intracortical_dataset/"

    colours = ["black", "blue", "green"]
    plt.rcParams["font.sans-serif"] = "Arial"
    axis_font_size = 18

    """
    Plot for Figure 1b ~ 1e
    """
    spike_alignment_signals, spike_alignment_labels = [], []
    for difficulty in ["Easy1"]:
        for i, noise_level in enumerate(["005", "01", "015"]):
            filename = f"C_{difficulty}_noise{noise_level}.mat"

            signal, spike_class_label, spike_times, sampling_interval, \
            sampling_rate, spike_pulse_1ms_idx_length, spike_classes, \
            filtered_signal = load_dataset_intracortical(filepath, filename)

            start_time, end_time = spike_times[20] - 24, spike_times[30] + 24
            signal_segment = signal[start_time:end_time]
            filtered_signal_segment = filtered_signal[start_time:end_time]

            spike_templates, spike_template_idx = [], []
            for j in range(20, 31):
                spike_time = spike_times[j]
                spike_templates.append(filtered_signal[spike_time - 24:spike_time + 24])
                spike_template_idx.append((spike_time - 24 - (spike_times[20] - 24) , spike_time + 24 - (spike_times[20] - 24)))
                spike_alignment_signals.append(filtered_signal[spike_time - 24:spike_time + 24])
                spike_alignment_labels.append(spike_class_label[j])

            fig1b(signal_segment, filename[:-4], colours[i])
            fig1c(filtered_signal_segment, filename[:-4], colours[i])
            fig1d(filtered_signal_segment, spike_templates, spike_template_idx, filename[:-4], colours[i])

    fig1e(spike_alignment_signals, spike_alignment_labels)

    """
    Plot for Figure 1f & 1g
    """
    DETECTION_IDX = "Intracortical_Spike_Detection_IDX.txt"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    detection_window_size = 8  # original 8 and 12 
    sorting_window_size = 48    # original 32. Try 47
    alignment_window_half_dim = 12 # 0.5ms seems too large. Try 0.33ms/8 idx. seems too small. trying 10
    
    detection_idx_results_when_detected = {}
    detection_idx_results_label_spike_time = {}
    with open(DETECTION_IDX, "r") as f:
        detection_idx_lines = f.readlines()
    
    line_no = 0
    while line_no < len(detection_idx_lines):
        line = detection_idx_lines[line_no]
        if "Filename: " in line:
            filename = line.split("Filename: ")[1][:-1]
            detection_idx_results_when_detected[filename] = []
            detection_idx_results_label_spike_time[filename] = []
        else:
            temp = line.split(",")
            detected_idx = int(temp[0].split("Detection idx: ")[1])
            spike_time_idx = int(temp[1].split(" Spike time idx: ")[1])
            detection_idx_results_when_detected[filename].append(detected_idx)
            detection_idx_results_label_spike_time[filename].append(spike_time_idx)
    
        line_no += 1

    for difficulty in ["Easy1"]:
        MODEL_FILENAME_LOSS = f"./intracortical_weights/spike_sorting_ae_{difficulty}_best_model_loss.pth"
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
            spike_train_dm = spike_train.copy()

            detected_spikes = np.array(detection_idx_results_label_spike_time[filename])
            detected_spike_times = np.array(
                detection_idx_results_when_detected[filename]
            )
            all_spike_labels = []
            all_spk_trains = []
            for i in range(len(spike_times)):
                if i in detected_spikes:
                    idx = np.where(detected_spikes == i)[0][0]
            
                    all_spike_labels.append(spike_class_label[i])
                    all_spk_trains.append(
                        spike_train[
                            detected_spike_times[idx]
                            - detection_window_size : detected_spike_times[idx]
                            + sorting_window_size
                            - detection_window_size
                        ]
                    )

            all_spike_labels = torch.tensor(
                np.array(all_spike_labels), dtype=torch.long
            ) - 1
            all_spk_trains = torch.tensor(
                np.array(all_spk_trains), dtype=torch.float32
            )

            ae = Conv1DLSTMAE(
                seq_len=all_spk_trains.shape[1],
                input_dim=1,
                out_channels=32,
                hidden_dim=32,
                latent_dim=8,
                kernel_size=4,
                kernel_stride=2,
                padding=1,
            )
            ae.to(DEVICE)
            ae.load_state_dict(torch.load(MODEL_FILENAME_LOSS, map_location=DEVICE, weights_only=True))
            ae.eval()

            dataset = IntracorticalDataset(all_spk_trains, all_spike_labels)
            train_loader = DataLoader(
                dataset, batch_size=512, shuffle=True
            )

            inputs_for_pca = []
            labels_for_pca = []
            with torch.no_grad():
                for data, label in train_loader:
                    data = data.to(DEVICE)
                    label = label.to(DEVICE)
            
                    latent_representation, reconstructed, _ = ae(data)
            
                    inputs_for_pca.append(latent_representation.cpu().numpy())
                    labels_for_pca.append(label.cpu().numpy())

            inputs_for_pca = np.concatenate(inputs_for_pca, axis=0)
            labels_for_pca = np.concatenate(labels_for_pca, axis=0)

            pca = PCA(n_components=2)
            pca_result = pca.fit_transform(inputs_for_pca)

            fig1f(pca_result, labels_for_pca)
            fig1g(pca_result, labels_for_pca)

            kmeans = KMeans(n_clusters=len(spike_classes), random_state=0)
            kmeans.fit(pca_result)

            fig8(kmeans, pca_result, labels_for_pca)