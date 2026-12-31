import numpy as np
import matplotlib.pyplot as plt
import snntorch as snn
import torch

from utils import (
    load_dataset_intracortical,
    generate_event_stream_dm,
    dv_to_lif_spike_gen,
    generate_event_stream_lif,
)

if __name__ == "__main__":
    plt.rcParams["font.sans-serif"] = "Arial"
    axis_font_size = 18

    filepath = "./intracortical_dataset/"
    for difficulty in ["Difficult1"]:
        for i, noise_level in enumerate(["02"]):
            filename = f"C_{difficulty}_noise{noise_level}.mat"

            signal, spike_class_label, spike_times, sampling_interval, \
            sampling_rate, spike_pulse_1ms_idx_length, spike_classes, \
            filtered_signal = load_dataset_intracortical(filepath, filename)

            start_time, end_time = spike_times[26] - 24, spike_times[27] + 24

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

            spike_train_lif = generate_event_stream_lif(filtered_signal, sampling_interval, uth=1.0, lif_tau=sampling_interval, R=5, if_reconstruct=False)
            
            """
                Plot for DV vs PCM
            """
            fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

            ax[0].plot(filtered_signal[start_time:end_time], color='black', label='V(t)')

            # time = np.arange(0, end_time - start_time)
            # dm_idx_on = np.where(spike_train_dm[start_time:end_time] > 0)[0]
            # dm_idx_off = np.where(spike_train_dm[start_time:end_time] < 0)[0]
            # dv_idx_on = np.where(spike_train_dv[start_time:end_time] > 0)[0]
            # dv_idx_off = np.where(spike_train_dv[start_time:end_time] < 0)[0]
            # ax[1].eventplot(time[dm_idx_on], lineoffsets=-1.5, linelengths=0.8, colors='blue', label='PCM')
            # ax[1].eventplot(time[dm_idx_off], lineoffsets=-2.5, linelengths=0.8, colors='blue')
            # ax[1].eventplot(time[dv_idx_on], lineoffsets=2.5, linelengths=0.8, colors='red', label=r'$\Delta$LIF')
            # ax[1].eventplot(time[dv_idx_off], lineoffsets=1.5, linelengths=0.8, colors='red')
            ax[1].stem(spike_train_dm[start_time:end_time]-3, linefmt='b-', markerfmt=' ', bottom=-3, basefmt=" ", label='PCM')
            ax[1].stem(spike_train_dv[start_time:end_time]+3, linefmt='r-', markerfmt=' ', bottom=3, basefmt=" ", label=r'$\Delta$LIF')

            ax[0].spines.top.set_linewidth(1.5)
            ax[0].spines.bottom.set_linewidth(1.5)
            ax[0].spines.left.set_linewidth(1.5)
            ax[0].spines.right.set_linewidth(1.5)
            ax[1].spines.top.set_linewidth(1.5)
            ax[1].spines.bottom.set_linewidth(1.5)
            ax[1].spines.left.set_linewidth(1.5)
            ax[1].spines.right.set_linewidth(1.5)

            ax[0].set_ylabel("V(t)", fontsize=axis_font_size)
            ax[1].set_ylabel("S(t)", fontsize=axis_font_size)

            ax[1].set_xlabel("Timestep", fontsize=axis_font_size)

            ax[1].set_yticks([])

            ax[0].legend(loc='upper right', fontsize=14)
            ax[1].legend(loc='upper right', fontsize=14)

            ax[0].tick_params(labelsize=axis_font_size)
            ax[1].tick_params(labelsize=axis_font_size)

            plt.tight_layout()
            plt.savefig("final_figures/fig4a.jpg", dpi=600)
            plt.savefig("final_figures/fig4a.eps", format="eps")
            plt.close()

            """
                Plot for DV vs LIF
            """
            fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

            ax[0].plot(filtered_signal[start_time:end_time], color='black', label='V(t)')

            time = np.arange(0, end_time - start_time)
            lif_idx_on = np.where(spike_train_lif[start_time:end_time] > 0)[0]
            lif_idx_off = np.where(spike_train_lif[start_time:end_time] < 0)[0]
            dv_idx_on = np.where(spike_train_dv[start_time:end_time] > 0)[0]
            dv_idx_off = np.where(spike_train_dv[start_time:end_time] < 0)[0]
            ax[1].eventplot(time[lif_idx_on], lineoffsets=-1.5, linelengths=0.8, colors='blue', label='LIF')
            ax[1].eventplot(time[lif_idx_off], lineoffsets=-2.5, linelengths=0.8, colors='blue')
            ax[1].eventplot(time[dv_idx_on], lineoffsets=2.5, linelengths=0.8, colors='red', label=r'$\Delta$LIF')
            ax[1].eventplot(time[dv_idx_off], lineoffsets=1.5, linelengths=0.8, colors='red')
            
            ax[0].spines.top.set_linewidth(1.5)
            ax[0].spines.bottom.set_linewidth(1.5)
            ax[0].spines.left.set_linewidth(1.5)
            ax[0].spines.right.set_linewidth(1.5)
            ax[1].spines.top.set_linewidth(1.5)
            ax[1].spines.bottom.set_linewidth(1.5)
            ax[1].spines.left.set_linewidth(1.5)
            ax[1].spines.right.set_linewidth(1.5)
            
            ax[0].set_ylabel("V(t)", fontsize=axis_font_size)
            ax[1].set_ylabel("S(t)", fontsize=axis_font_size)
            
            ax[1].set_xlabel("Timestep", fontsize=axis_font_size)
            
            ax[1].set_yticks([])
            
            ax[0].legend(loc='upper right', fontsize=14)
            ax[1].legend(loc='upper right', fontsize=14)
            
            ax[0].tick_params(labelsize=axis_font_size)
            ax[1].tick_params(labelsize=axis_font_size)

            plt.tight_layout()
            plt.savefig("final_figures/fig4b.jpg", dpi=600)
            plt.savefig("final_figures/fig4b.eps", format="eps")
            plt.close()