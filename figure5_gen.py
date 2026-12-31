import numpy as np
import matplotlib.pyplot as plt
import snntorch as snn
import torch

from utils import (
    load_dataset_intracortical,
    generate_event_stream_dm,
    dv_to_lif_spike_gen,
)

if __name__ == "__main__":
    plt.rcParams["font.sans-serif"] = "Arial"
    axis_font_size = 18
    
    DETECTION_IDX = "Intracortical_Spike_Detection_IDX.txt"
    
    # parse the detection_idx file to get the detection idx and spike time idx for each file
    # The reason for this is that other papers only do spike sorting on the detected spikes,
    # not the entire signal.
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

    filepath = "./intracortical_dataset/"
    for difficulty in ["Difficult1"]:
        for i, noise_level in enumerate(["01"]):
            filename = f"C_{difficulty}_noise{noise_level}.mat"
    
            signal, spike_class_label, spike_times, sampling_interval, \
            sampling_rate, spike_pulse_1ms_idx_length, spike_classes, \
            filtered_signal = load_dataset_intracortical(filepath, filename)
    
            fig, ax = plt.subplots(1, 1, figsize=(10, 7), sharex=True)
            """
                Plot for traditional peak alignment
            """

            for spike_idx in range(20, 121):
                spike_time = spike_times[spike_idx]
                spike_window = filtered_signal[spike_time - 36: spike_time + 36]
                peak_idx = np.argmax(spike_window)
                aligned_spike = spike_window[peak_idx - 24: peak_idx + 24]

                ax.plot(aligned_spike, color='red', linewidth=2)

            ax.spines.top.set_linewidth(1.5)
            ax.spines.bottom.set_linewidth(1.5)
            ax.spines.left.set_linewidth(1.5)
            ax.spines.right.set_linewidth(1.5)

            ax.set_ylabel("V(t)", fontsize=axis_font_size)
            ax.set_xlabel("Timestep", fontsize=axis_font_size)

            xmin, xmax = ax.get_xlim()
            ax.set_xlim(0, 47)

            ax.tick_params(labelsize=axis_font_size)

            plt.tight_layout()
            plt.savefig("final_figures/fig5a.jpg", dpi=600)
            plt.savefig("final_figures/fig5a.eps", format="eps")
            plt.close()

            """
                Plot for dv alignment
            """
            detected_spike_times = np.array(
                detection_idx_results_when_detected[filename]
            )

            lif_threshold = 0.4
            lif_tau = 1 * (1/24000)
            dv_u_hist, spike_train_dv, dv_time_lif = dv_to_lif_spike_gen(
                signal=filtered_signal,
                lif_threshold=lif_threshold,
                sampling_interval=sampling_interval,
                lif_tau=lif_tau,
                R=5,
                reset_mechanism="subtract"
            )

            on_threshold = 0.2
            off_threshold = -0.2
            event_stream = generate_event_stream_dm(
                filtered_signal, on_threshold, off_threshold
            )
            spike_train_dm = np.zeros_like(signal)
            spike_train_dm[event_stream[:, 0].astype(int)] = (
                event_stream[:, 1] - event_stream[:, 2]
            )

            for j, spike_idx in enumerate([28, 21, 30]):
                fig, ax = plt.subplots(2, 1, figsize=(12, 12), sharex=True)

                spike_time = detected_spike_times[spike_idx]
                ax[0].plot(filtered_signal[spike_time-8:spike_time+40], color='black', linewidth=2, alpha=0.7)
                ax[0].axvline(x=8, color='red', linestyle='--', linewidth=2, alpha=0.7)
                ax[1].stem(spike_train_dv[spike_time-8:spike_time+40] + 3, linefmt='g-', markerfmt=' ', basefmt=" ", bottom=3, label=r'$\Delta$LIF')
                ax[1].stem(spike_train_dm[spike_time-8:spike_time+40] - 3, linefmt='b-', markerfmt=' ', basefmt=" ", bottom=-3, label="PCM")
                ax[1].axvline(x=8, color='red', linestyle='--', linewidth=2, alpha=0.7)

                ax[0].spines.top.set_linewidth(1.5)
                ax[0].spines.bottom.set_linewidth(1.5)
                ax[0].spines.left.set_linewidth(1.5)
                ax[0].spines.right.set_linewidth(1.5)
                ax[1].spines.top.set_linewidth(1.5)
                ax[1].spines.bottom.set_linewidth(1.5)
                ax[1].spines.left.set_linewidth(1.5)
                ax[1].spines.right.set_linewidth(1.5)

                ax[0].set_yticks([])
                ax[1].set_yticks([])

                ax[0].set_xlim(0, 47)
                ax[1].set_xlim(0, 47)

                ax[0].tick_params(labelsize=axis_font_size)
                ax[1].tick_params(labelsize=axis_font_size)

                ax[1].legend(loc='upper right', fontsize=14)

                plt.tight_layout()
                plt.savefig(f"final_figures/fig5b_{j}.jpg", dpi=600)
                plt.savefig(f"final_figures/fig5b_{j}.eps", format="eps")
                plt.close()