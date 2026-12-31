import numpy as np
import matplotlib.pyplot as plt
import snntorch as snn
import torch

from utils import (
    load_dataset_intracortical,
)

if __name__ == "__main__":
    plt.rcParams["font.sans-serif"] = "Arial"
    axis_font_size = 18

    lif_subtract = snn.Leaky(beta=0.5, threshold=1.0, reset_mechanism="subtract")
    lif_zero = snn.Leaky(beta=0.5, threshold=1.0, reset_mechanism="zero")
    lif_none = snn.Leaky(beta=0.5, threshold=1.0, reset_mechanism="none")

    input_current = torch.zeros(30)
    input_current[10] = 1
    input_current[12] = 1
    input_current[14] = 1

    mem_subtract = lif_subtract.init_leaky()
    mem_zero = lif_zero.init_leaky()
    mem_none = lif_none.init_leaky()

    mem_subtract_hist, spikes_subtract_hist = [], []
    mem_zero_hist, spikes_zero_hist = [], []
    mem_none_hist, spikes_none_hist = [], []

    for i in range(input_current.shape[0]):
        spikes_subtract, mem_subtract = lif_subtract(input_current[i], mem_subtract)
        spikes_zero, mem_zero = lif_zero(input_current[i], mem_zero)
        spikes_none, mem_none = lif_none(input_current[i], mem_none)

        mem_subtract_hist.append(mem_subtract)
        spikes_subtract_hist.append(spikes_subtract)

        mem_zero_hist.append(mem_zero)
        spikes_zero_hist.append(spikes_zero)

        mem_none_hist.append(mem_none)
        spikes_none_hist.append(spikes_none)

    spikes_subtract_hist = torch.tensor(spikes_subtract_hist)
    spikes_zero_hist = torch.tensor(spikes_zero_hist)
    spikes_none_hist = torch.tensor(spikes_none_hist)

    fig, ax = plt.subplots(2, 2, figsize=(12, 8), sharex=True)

    ax[0, 0].stem(input_current.numpy(), linefmt='k-', markerfmt=' ', label=r"$I(t)$")

    ax[0, 1].plot(mem_subtract_hist, 'b-', label='U(t)')
    ax1 = ax[0, 1].twinx()
    ax1.stem(spikes_subtract_hist+2, linefmt='r-', markerfmt=' ', label=r"$S_{out}$", basefmt=" ", bottom=2)

    ax[1, 0].plot(mem_zero_hist, 'b-', label='U(t)')
    ax2 = ax[1, 0].twinx()
    ax2.stem(spikes_zero_hist+2, linefmt='r-', markerfmt=' ', label=r"$S_{out}$", basefmt=" ", bottom=2)

    ax[1, 1].plot(mem_none_hist, 'b-', label='U(t)')
    ax3 = ax[1, 1].twinx()
    ax3.stem(spikes_none_hist+2, linefmt='r-', markerfmt=' ', label=r"$S_{out}$", basefmt=" ", bottom=2)

    ax[0, 0].spines.top.set_linewidth(1.5)
    ax[0, 0].spines.bottom.set_linewidth(1.5)
    ax[0, 0].spines.left.set_linewidth(1.5)
    ax[0, 0].spines.right.set_linewidth(1.5)
    # ax[0].grid(visible=True, which="major", axis="both", alpha=0.5, color="gray")

    ax[0, 1].spines.top.set_linewidth(1.5)
    ax[0, 1].spines.bottom.set_linewidth(1.5)
    ax[0, 1].spines.left.set_linewidth(1.5)
    ax[0, 1].spines.right.set_linewidth(1.5)
    # ax[1].grid(visible=True, which="major", axis="both", alpha=0.5, color="gray")

    ax[1, 0].spines.top.set_linewidth(1.5)
    ax[1, 0].spines.bottom.set_linewidth(1.5)
    ax[1, 0].spines.left.set_linewidth(1.5)
    ax[1, 0].spines.right.set_linewidth(1.5)
    # ax[2].grid(visible=True, which="major", axis="both", alpha=0.5, color="gray")

    ax[1, 1].spines.top.set_linewidth(1.5)
    ax[1, 1].spines.bottom.set_linewidth(1.5)
    ax[1, 1].spines.left.set_linewidth(1.5)
    ax[1, 1].spines.right.set_linewidth(1.5)
    # ax[3].grid(visible=True, which="major", axis="both", alpha=0.5, color="gray")

    ax[0, 0].set_ylabel("I(t)", fontsize=axis_font_size)
    ax[0, 1].set_ylabel("U(t)", fontsize=axis_font_size)
    ax[1, 0].set_ylabel("U(t)", fontsize=axis_font_size)
    ax[1, 1].set_ylabel("U(t)", fontsize=axis_font_size)

    # ax[0].set_xlabel("Timestep", fontsize=axis_font_size)
    # ax[1].set_xlabel("Timestep", fontsize=axis_font_size)
    # ax[2].set_xlabel("Timestep", fontsize=axis_font_size)
    ax[1, 0].set_xlabel("Timestep", fontsize=axis_font_size)
    ax[1, 1].set_xlabel("Timestep", fontsize=axis_font_size)

    ax[0, 0].set_ylim(-0.5, 3)
    ax[0, 1].set_ylim(-0.5, 3)
    ax1.set_ylim(-3.5, 4.5)
    ax1.set_yticks([])
    ax[1, 0].set_ylim(-0.5, 3)
    ax2.set_ylim(-3.5, 4.5)
    ax2.set_yticks([])
    ax[1, 1].set_ylim(-0.5, 3)
    ax3.set_ylim(-3.5, 4.5)
    ax3.set_yticks([])

    ax[0, 0].set_xlim(0, 30)
    ax[0, 1].set_xlim(0, 30)
    ax[1, 0].set_xlim(0, 30)
    ax[1, 1].set_xlim(0, 30)

    ax[0, 0].legend(loc='upper right', fontsize=14)
    handles1, labels1 = ax[0, 1].get_legend_handles_labels()
    handles2, labels2 = ax1.get_legend_handles_labels()
    ax[0, 1].legend(handles1 + handles2, labels1 + labels2, loc='upper right', fontsize=14)
    # ax[1].legend(loc='upper right', fontsize=14)
    handles3, labels3 = ax[1, 0].get_legend_handles_labels()
    handles4, labels4 = ax2.get_legend_handles_labels()
    ax[1, 0].legend(handles3 + handles4, labels3 + labels4, loc='upper right', fontsize=14)
    # ax[2].legend(loc='upper right', fontsize=14)
    handles5, labels5 = ax[1, 1].get_legend_handles_labels()
    handles6, labels6 = ax3.get_legend_handles_labels()
    ax[1, 1].legend(handles5 + handles6, labels5 + labels6, loc='upper right', fontsize=14)
    # ax[3].legend(loc='upper right', fontsize=14)

    ax[0, 0].tick_params(labelsize=axis_font_size)
    ax[0, 1].tick_params(labelsize=axis_font_size)
    ax[1, 0].tick_params(labelsize=axis_font_size)
    ax[1, 1].tick_params(labelsize=axis_font_size)

    plt.tight_layout()
    plt.savefig("final_figures/fig3a.jpg", dpi=600)
    plt.savefig("final_figures/fig3a.eps", format="eps")
    plt.close()

    filepath = "./intracortical_dataset/"
    for difficulty in ["Easy1"]:
        for i, noise_level in enumerate(["02"]):
            filename = f"C_{difficulty}_noise{noise_level}.mat"
            
            signal, spike_class_label, spike_times, sampling_interval, \
            sampling_rate, spike_pulse_1ms_idx_length, spike_classes, \
            filtered_signal = load_dataset_intracortical(filepath, filename)
            
            start_time, end_time = spike_times[20] - 24, spike_times[23] + 24

            lif_subtract = snn.Leaky(beta=0.9, threshold=0.7, reset_mechanism="subtract")
            lif_zero = snn.Leaky(beta=0.9, threshold=0.7, reset_mechanism="zero")
            lif_none = snn.Leaky(beta=0.9, threshold=0.7, reset_mechanism="none")

            mem_subtract = lif_subtract.init_leaky()
            mem_zero = lif_zero.init_leaky()
            mem_none = lif_none.init_leaky()
            
            mem_subtract_hist, spikes_subtract_hist = [], []
            mem_zero_hist, spikes_zero_hist = [], []
            mem_none_hist, spikes_none_hist = [], []

            signal_segment = torch.from_numpy(signal[start_time:end_time]).float()

            for j in range(signal_segment.shape[0]):
                spikes_subtract, mem_subtract = lif_subtract(signal_segment[j], mem_subtract)
                spikes_zero, mem_zero = lif_zero(signal_segment[j], mem_zero)
                spikes_none, mem_none = lif_none(signal_segment[j], mem_none)

                mem_subtract_hist.append(mem_subtract)
                spikes_subtract_hist.append(spikes_subtract)

                mem_zero_hist.append(mem_zero)
                spikes_zero_hist.append(spikes_zero)

                mem_none_hist.append(mem_none)
                spikes_none_hist.append(spikes_none)

            spikes_subtract_hist = torch.tensor(spikes_subtract_hist)
            spikes_zero_hist = torch.tensor(spikes_zero_hist)
            spikes_none_hist = torch.tensor(spikes_none_hist)

            fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

            ax[0].plot(signal_segment, label=r"$V(t)$")
            
            ax[1].plot(mem_subtract_hist, 'b-', label='U(t)')
            ax1 = ax[1].twinx()
            ax1.stem(spikes_subtract_hist+3.5, linefmt='r-', markerfmt=' ', label=r"$S_{out}$", bottom=3.5, basefmt=" ")
            
            # ax[2].plot(mem_zero_hist, 'b-', label='U(t)')
            # ax[2].stem(spikes_zero_hist+2.5, linefmt='r-', markerfmt=' ', label=r"$S_{out}$", bottom=2.5)
            
            # ax[3].plot(mem_none_hist, 'b-', label='U(t)')
            # ax[3].stem(spikes_none_hist+2.5, linefmt='r-', markerfmt=' ', label=r"$S_{out}$", bottom=2.5)

            ax[0].spines.top.set_linewidth(1.5)
            ax[0].spines.bottom.set_linewidth(1.5)
            ax[0].spines.left.set_linewidth(1.5)
            ax[0].spines.right.set_linewidth(1.5)
            # ax[0].grid(visible=True, which="major", axis="both", alpha=0.5, color="gray")
            
            ax[1].spines.top.set_linewidth(1.5)
            ax[1].spines.bottom.set_linewidth(1.5)
            ax[1].spines.left.set_linewidth(1.5)
            ax[1].spines.right.set_linewidth(1.5)
            # ax[1].grid(visible=True, which="major", axis="both", alpha=0.5, color="gray")
            
            # ax[2].spines.top.set_linewidth(1.5)
            # ax[2].spines.bottom.set_linewidth(1.5)
            # ax[2].spines.left.set_linewidth(1.5)
            # ax[2].spines.right.set_linewidth(1.5)
            # # ax[2].grid(visible=True, which="major", axis="both", alpha=0.5, color="gray")
            
            # ax[3].spines.top.set_linewidth(1.5)
            # ax[3].spines.bottom.set_linewidth(1.5)
            # ax[3].spines.left.set_linewidth(1.5)
            # ax[3].spines.right.set_linewidth(1.5)
            # # ax[3].grid(visible=True, which="major", axis="both", alpha=0.5, color="gray")
            
            ax[0].set_ylabel("V(t)", fontsize=axis_font_size)
            ax[1].set_ylabel("U(t)", fontsize=axis_font_size)
            # ax[2].set_ylabel("U(t)", fontsize=axis_font_size)
            # ax[3].set_ylabel("U(t)", fontsize=axis_font_size)
            
            # ax[0].set_xlabel("Timestep", fontsize=axis_font_size)
            ax[1].set_xlabel("Timestep", fontsize=axis_font_size)
            # ax[2].set_xlabel("Timestep", fontsize=axis_font_size)
            # ax[3].set_xlabel("Timestep", fontsize=axis_font_size)
            
            # ax[0].set_ylim(-0.5, 1.5)
            ax[1].set_ylim(-8.5, 4)
            ax1.set_ylim(-8.5, 5)
            ax1.set_yticks([])
            # ax[2].set_ylim(-0.5, 1.5)
            # ax[3].set_ylim(-0.5, 1.5)
            
            # ax[0].set_xlim(0, 30)
            # ax[1].set_xlim(0, 30)
            # ax[2].set_xlim(0, 30)
            # ax[3].set_xlim(0, 30)
            
            ax[0].legend(loc='lower left', fontsize=14)
            handles1, labels1 = ax[1].get_legend_handles_labels()
            handles2, labels2 = ax1.get_legend_handles_labels()
            ax[1].legend(handles1 + handles2, labels1 + labels2, loc='lower left', fontsize=14)
            # ax[1].legend(loc='lower left', fontsize=14)
            # ax[2].legend(loc='best', fontsize=14)
            # ax[3].legend(loc='best', fontsize=14)
            
            ax[0].tick_params(labelsize=axis_font_size)
            ax[1].tick_params(labelsize=axis_font_size)
            # ax1.tick_params(labelsize=axis_font_size)
            # ax[2].tick_params(labelsize=axis_font_size)
            # ax[3].tick_params(labelsize=axis_font_size)
            
            plt.tight_layout()
            plt.savefig("final_figures/fig3b.jpg", dpi=600)
            plt.savefig("final_figures/fig3b.eps", format="eps")
            plt.close()