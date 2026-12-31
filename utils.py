import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import loadmat
from scipy.signal import butter, ellip, lfilter
from torch.utils.data import Dataset


class IntracorticalDataset(Dataset):
    def __init__(self, spikes: torch.Tensor, labels: torch.Tensor, transform=None):
        self.spikes = spikes
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return self.spikes.shape[0]

    def __getitem__(self, idx):
        if self.transform:
            return self.transform(self.spikes[idx]), self.labels[idx]
        return self.spikes[idx], self.labels[idx]

class IntracorticalDatasetForDEC(Dataset):
    def __init__(self, spikes: torch.Tensor, labels: torch.Tensor, transform=None):
        self.spikes = spikes
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return self.spikes.shape[0]

    def __getitem__(self, idx):
        if self.transform:
            return self.transform(self.spikes[idx]), self.labels[idx], torch.tensor(idx, dtype=torch.long)
        return self.spikes[idx], self.labels[idx], torch.tensor(idx, dtype=torch.long)

def get_threshold_reset_counts(input_signal, last_reset_voltage, off_threshold, on_threshold, pulse, num_threshold_reset):
    if pulse == 1:
        bound = on_threshold
    else:
        bound = off_threshold
    
    num_threshold_reset += 1
    last_reset_voltage += bound

    if input_signal - last_reset_voltage > on_threshold:
        pulse = 1
        num_threshold_reset, last_reset_voltage = get_threshold_reset_counts(input_signal, last_reset_voltage, off_threshold, on_threshold, pulse, num_threshold_reset)
    elif input_signal - last_reset_voltage < off_threshold:
        pulse = -1
        num_threshold_reset, last_reset_voltage = get_threshold_reset_counts(input_signal, last_reset_voltage, off_threshold, on_threshold, pulse, num_threshold_reset)

    return num_threshold_reset, last_reset_voltage

def generate_event_stream_dm(input_signal, on_threshold, off_threshold, bin_width=1):
    last_reset_voltage = 0
    length_of_signal = input_signal.shape[0]

    event_stream = []
    for i in range(0, length_of_signal-bin_width+1, bin_width):
        event_queue = []
        signal_considered = input_signal[i:i+bin_width]
        num_on_pulses, num_off_pulses = [], []

        for j in range(signal_considered.shape[0]):
            num_threshold_reset = 0
            if signal_considered[j] - last_reset_voltage > on_threshold:
                pulse = 1
                num_threshold_reset, last_reset_voltage = get_threshold_reset_counts(signal_considered[j], last_reset_voltage, off_threshold, on_threshold, pulse, num_threshold_reset)
                num_on_pulses.append(num_threshold_reset)
                num_off_pulses.append(0)
            elif signal_considered[j] - last_reset_voltage < off_threshold:
                pulse = -1
                num_threshold_reset, last_reset_voltage = get_threshold_reset_counts(signal_considered[j], last_reset_voltage, off_threshold, on_threshold, pulse, num_threshold_reset)
                num_on_pulses.append(0)
                num_off_pulses.append(num_threshold_reset)
            else:
                num_on_pulses.append(0)
                num_off_pulses.append(0)
        if sum(num_on_pulses) + sum(num_off_pulses) > 0:
            event_queue.append([i, sum(num_on_pulses), sum(num_off_pulses)])
        if len(event_queue) > 0:
            event_stream.append(event_queue)

    return np.array(event_stream).squeeze(axis=1)

def generate_event_stream_lif(filtered_signal, time_step, uth, lif_tau, R, if_reconstruct=False):
    spike_lif, time_lif, u_lif = lif_neuron(filtered_signal.T, time_step, R, uth, lif_tau)

    on_counts = np.zeros(filtered_signal.T.size)
    off_counts = np.zeros(filtered_signal.T.size)

    on_time = np.where(spike_lif > 0)
    off_time = np.where(spike_lif < 0)

    on_counts[np.array(on_time, dtype=int)] = 1
    off_counts[np.array(off_time, dtype=int)] = 1

    spike_train = on_counts - off_counts

    if if_reconstruct:
        return spike_train.T, spike_lif
    else:
        return spike_train.T

def leaky_integrate_neuron(U, time_step=1e-3, I=0, R=5, Urest=0, tau=5e-3):
    # tau = R*C
    U += (time_step/tau)*(-(U) + I*R) - Urest
    return U

def lif_neuron(filtered_signal, time_step=1e-3, R=5, uth=0.8, lif_tau=5e-3):
    U_trace = []
    spike_rec = []
    u = 0
    urest = 0
    time_lif = np.linspace(0, filtered_signal.shape[0], filtered_signal.shape[0], dtype=float)
    for step in range(filtered_signal.shape[0]):
        U_trace.append(u)
        u = leaky_integrate_neuron(u, time_step=time_step, I=filtered_signal[step], R=R, Urest=urest, tau=lif_tau)  # solve next step of U
        if u >= uth:
            urest = uth
            spike_rec.append(float(1))
        elif u<= -uth:
            urest = -uth
            spike_rec.append(float(-1))
        else:
            urest = 0
            spike_rec.append(float(0))

    return np.array(spike_rec), time_lif, U_trace

def load_dataset_intracortical(filepath: str, filename: str):
    complete_path = filepath + filename

    raw_data = loadmat(complete_path)
    # print(raw_data.keys())
    # print(raw_data["spike_class"].shape, raw_data["spike_class"]) # spike_class[0, 0] gives the spike class, and spike_times[0, 0] give the location for when that spike class occurs
    # print(raw_data["OVERLAP_DATA"].shape)
    # print(raw_data["data"].shape)
    # print(raw_data["startData"].shape)

    signal = raw_data["data"].squeeze() # shape (seq_len)
    spike_class_label = raw_data["spike_class"].squeeze()[0].squeeze()    # shape (num_of_spikes)
    spike_times = np.array(raw_data["spike_times"][0, 0].squeeze()) # shape (num_of_spikes)
    sampling_interval = raw_data["samplingInterval"][0, 0] * 1e-3
    sampling_rate = 1 / (sampling_interval) # 24kHz
    spike_pulse_1ms_idx_length = int(1e-3 / sampling_interval)

    spike_classes = np.unique(spike_class_label) # label is (1, 2, 3)

    spike_times += 24 # shift forward by 1ms

    order = 2
    rp = 0.1
    rs = 40
    wn = [300, 5000]
    normalised_wn = [(2*w) / (sampling_rate) for w in wn]
    b, a = ellip(order, rp, rs, normalised_wn, btype="bandpass")
    filtered_signal = lfilter(b, a, signal)

    return signal, spike_class_label, spike_times, sampling_interval, sampling_rate, spike_pulse_1ms_idx_length, spike_classes, filtered_signal

def reconstruction_lif(lif_data, time_step=1e-3, reconstruct_tau=0.05, alpha=0.4, order=2):
    u_rec = []

    cut_off_freq = 5000 # 5000 for intracortical. Try reducing this to make the reconstructed signal smoother.
    # A 2nd-order Butterworth filter has a relatively gentle roll-off. If high-frequency spike artifacts remain, you can increase the order:
    # to 4 or 6
    b, a = butter(order, 2*cut_off_freq/(1/time_step), btype='low')
    # b, a = ellip(order, rp, rs, 2*cut_off_freq/(1/time_step), btype="low")
    # b, a = bessel(order, 2*cut_off_freq/(1/time_step), btype='low')
    u_rec = lfilter(b, a, lif_data)

    return np.array(u_rec)

def calc_rmse(data, reconstructed_signal, spikeTimeGT):
    data_spk = np.array([])
    reconstructed_spk = np.array([])

    for i in spikeTimeGT[spikeTimeGT < np.size(data)]:
        evaluation_window = [i-12, i+48]
        reconstructed_spk_section = reconstructed_signal[evaluation_window[0]:evaluation_window[1]]

        data_spk_section = data[evaluation_window[0] - 1:evaluation_window[1] - 1]#Since the reconstructed signal is delayed by 1 sample
        # print("123", data_spk.shape, data_spk_section.shape)
        data_spk = np.concatenate((data_spk,data_spk_section))
        reconstructed_spk = np.concatenate((reconstructed_spk,reconstructed_spk_section))
    rmse = np.sqrt(np.mean((data_spk - reconstructed_spk)**2))
    # print(rmse)

    return rmse 

def train_test_split_spike_sorting(spike_classes, all_spk_trains, all_spike_signals, train_test_split_ratio):
    train_spk_train, test_spk_train = [], []
    train_signal, test_signal = [], []
    train_label, test_label = [], []
    for spike_class in spike_classes:
        idx = np.arange(len(all_spk_trains[spike_class]))
        np.random.shuffle(idx)
        train_idx = idx[:int(train_test_split_ratio * len(idx))]
        test_idx = idx[int(train_test_split_ratio * len(idx)):]
        for i in train_idx:
            train_spk_train.append(all_spk_trains[spike_class][i])
            train_signal.append(all_spike_signals[spike_class][i])
            train_label.append(spike_class)
        for i in test_idx:
            test_spk_train.append(all_spk_trains[spike_class][i])
            test_signal.append(all_spike_signals[spike_class][i])
            test_label.append(spike_class)

    return train_spk_train, test_spk_train, train_signal, test_signal, train_label, test_label

def reconstruct_DDM(event_counts, spike_amplitude):
    # print("sdafsdf", event_counts.shape)
    sig_length = np.shape(event_counts)[1]
    reconstructed_signal =  np.zeros(sig_length)
    reconstructed_signal[0] = 0
    for i in range(1,sig_length):
        current_value = reconstructed_signal[i-1]
        current_value = current_value + event_counts[0][i-1] * spike_amplitude
        current_value = current_value - event_counts[1][i-1] * spike_amplitude
        reconstructed_signal[i] = current_value
    return reconstructed_signal

def train_test_split_spike_detection(
    spike_train,
    spike_times,
    split_ratio=0.8,
    label_window=3
):
    # assuming spike times have already been shifted forward
    split_num = int(spike_times.shape[0] * split_ratio)

    train_spike_times = spike_times[:split_num]
    test_spike_times = spike_times[split_num:]

    spike_labels = np.zeros_like(spike_train) # shape (seq_len)

    for spike_time in spike_times:
        spike_labels[spike_time - label_window: spike_time + (3*label_window)] = 1

    train_spike_train = spike_train[:spike_times[split_num] + 24]
    train_spike_labels = spike_labels[:spike_times[split_num] + 24]

    test_spike_train = spike_train[spike_times[split_num] + 24:]
    test_spike_labels = spike_labels[spike_times[split_num] + 24:]
    test_spike_times -= train_spike_train.shape[0] # shift the test spike times to start from 0

    return train_spike_train, train_spike_labels, test_spike_train, test_spike_labels, train_spike_times, test_spike_times

def create_training_dataset_spike_detection(
    spike_train,
    spike_labels,
    spike_times,
    max_length=240,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    spike_samples = []
    spike_samples_labels = []
    for i in range(spike_times.shape[0]):
        spike_samples.append(torch.tensor(spike_train[spike_times[i] + 24 - max_length:spike_times[i] + 24], dtype=torch.float32))
        spike_samples_labels.append(torch.tensor(spike_labels[spike_times[i] + 24 - max_length:spike_times[i] + 24], dtype=torch.long))

    return spike_samples, spike_samples_labels

def reset_mech(reset_mechanism: str, u: float, lif_threshold) -> float:
    if reset_mechanism == "none":
        u_rest = 0
    elif reset_mechanism == "subtract":
        u_rest = lif_threshold
    elif reset_mechanism == "zero":
        u_rest = u
    else:
        raise ValueError(f"Invalid reset_mechanism: {reset_mechanism}. Must be one of 'none', 'subtract', or 'zero'.")

    return u_rest

def dv_to_lif_spike_gen(
    signal,
    lif_threshold,
    sampling_interval=1/24000,
    lif_tau=1/24000,
    R=5,
    reset_mechanism="none"
):
    length_of_signal = signal.shape[0]
    # dm specific variable
    last_reset_voltage = 0

    # lif specific variable
    u = 0
    u_rest = 0
    time_lif = np.linspace(0, length_of_signal, length_of_signal, dtype=np.float32)

    u_hist, spk_hist = [], []
    for i in range(length_of_signal):
        u_hist.append(u)

        dv = signal[i] - last_reset_voltage

        u = leaky_integrate_neuron(u, time_step=sampling_interval, I=dv, R=R, Urest=u_rest, tau=lif_tau)

        if u >= lif_threshold:
            # u_rest = 0 # not resetting seems to work the best
            # u_rest = 0 if reset_mechanism == "none" else (lif_threshold if reset_mechanism == "subtract" else u)
            u_rest = reset_mech(reset_mechanism, u, lif_threshold)
            spk_hist.append(float(1))
        elif u <= -lif_threshold:
            # u_rest = -0 # not resetting seems to work the best
            u_rest = reset_mech(reset_mechanism, -u, -lif_threshold)
            spk_hist.append(float(-1))
        else:
            u_rest = 0
            spk_hist.append(float(0))

        last_reset_voltage = signal[i]

    return np.array(u_hist), np.array(spk_hist), time_lif

def weighted_huber_loss(pred, target, event_weight=10.0, zero_weight=1.0, delta=1.0):
    # target and pred shape: [batch, time]

    weights = torch.where(
        target != 0,
        torch.tensor(event_weight, device=target.device, dtype=target.dtype),
        torch.tensor(zero_weight, device=target.device, dtype=target.dtype)
    )

    error = pred - target
    abs_error = torch.abs(error)

    huber = torch.where(
        abs_error <= delta,
        0.5 * error ** 2,
        delta * (abs_error - 0.5 * delta)
    )

    return (weights * huber).mean()

def exp_filter(spikes: torch.Tensor, tau: float, dt: float = 1.0) -> torch.Tensor:
    """
    Convolve spike trains with a causal exponential kernel.
    spikes: (B, T)  ->  returns (B, T)
    """
    B, T = spikes.shape
    t = torch.arange(T, device=spikes.device, dtype=spikes.dtype) * dt
    kernel = torch.exp(-t / tau).flip(0).view(1, 1, T)        # (1,1,T), causal
    x = spikes.unsqueeze(1)                                     # (B,1,T)
    x = F.pad(x, (T - 1, 0))                                    # left pad -> causal

    return F.conv1d(x, kernel).squeeze(1)                       # (B,T)

def van_rossum_distance(a: torch.Tensor, b: torch.Tensor,
                        tau: float, dt: float = 1.0) -> torch.Tensor:
    """
    Element-wise van Rossum distance between a[i] and b[i].
    a, b: (B, T)  ->  returns (B,)
    """
    fa = exp_filter(a, tau, dt)
    fb = exp_filter(b, tau, dt)
    d2 = ((fa - fb) ** 2).sum(dim=-1) * dt / tau

    return torch.sqrt(d2.clamp_min(0)).mean()

def huber_vr(
    pred: torch.Tensor,
    target: torch.Tensor,
    event_weight: float = 10.0,
    zero_weight: float = 1.0,
    delta: float = 1.0,
    tau: float = 5.0,
    dt: float = 1.0,
    alpha: float = 1.0,
    beta: float = 0.5,
) -> torch.Tensor:
    """
    Combined loss function of weighted Huber loss and van Rossum distance.
    """
    huber_loss = weighted_huber_loss(pred, target, event_weight, zero_weight, delta)
    vr_distance = van_rossum_distance(pred, target, tau, dt)

    return alpha * huber_loss + beta * vr_distance.mean()

def vr_mae_count(
    pred: torch.Tensor,
    target: torch.Tensor,
    tau: float = 5.0,
    dt: float = 1.0,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0
) -> torch.Tensor:
    """
    Combined loss function of MAE loss and van Rossum distance.
    """
    mae_loss = F.l1_loss(pred, target)
    vr_distance = van_rossum_distance(pred, target, tau, dt)

    pred_count = torch.sum(pred != 0, dim=-1, dtype=torch.float32)
    target_count = torch.sum(target != 0, dim=-1, dtype=torch.float32)
    count_loss = F.l1_loss(pred_count, target_count)

    return alpha * vr_distance.mean() + beta * mae_loss + gamma * count_loss

def vr_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    tau: float = 5.0,
    dt: float = 1.0,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0
) -> torch.Tensor:
    """
    Combined loss function of MSE loss and van Rossum distance.
    """
    mse_loss = F.mse_loss(pred, target)
    vr_distance = van_rossum_distance(pred, target, tau, dt)

    return alpha * vr_distance.mean() + beta * mse_loss

def target_distribution(batch: torch.Tensor) -> torch.Tensor:
    """
    Compute the target distribution p_ij, given the batch (q_ij), as in 3.1.3 Equation 3 of
    Xie/Girshick/Farhadi; this is used the KL-divergence loss function.

    :param batch: [batch size, number of clusters] Tensor of dtype float
    :return: [batch size, number of clusters] Tensor of dtype float
    """
    weight = (batch ** 2) / torch.sum(batch, 0)
    return (weight.t() / torch.sum(weight, 1)).t()

def find_alignment_point(a: np.ndarray, version=2) -> int | None:
    if version == 1:
        nz = np.flatnonzero(a)

        if nz.size == 0:
            return None

        # check the gap between indices at the start. if the gap is too big, it's probably noise that need to be ignored.
        truncate = False
        if nz[1] - nz[0] > 4:  # gap threshold, can be adjusted based on the data characteristics
            nz = nz[1:]
            truncate = True

        first_idx = nz[0]
        polarity = np.sign(a[first_idx])
        # Find first occurrence of opposite polarity after first polarity starts
        if truncate:
            test = np.zeros_like(a)
            test[first_idx:] = a[first_idx:]
            opposite = np.flatnonzero(np.sign(test) == -polarity)
        else:
            opposite = np.flatnonzero(np.sign(a) == -polarity)
        
        if opposite.size == 0:
            return first_idx
        else:
            opposite = opposite[0]
        
        if truncate:
            same = np.flatnonzero(np.sign(test[:opposite]) == polarity)[-1]
        else:
            same = np.flatnonzero(np.sign(a[:opposite]) == polarity)[-1]

        return same
    elif version == 2:
        window_size = 5
        a_window = np.lib.stride_tricks.sliding_window_view(a, window_size)
        a_sum = np.sum(a_window, axis=1)
        index_max = np.flatnonzero(np.abs(a_sum) == np.max(np.abs(a_sum)))

        signs = np.sign(a_sum[index_max])

        if len(signs) > 1:
            # check if they're all the same signs
            if np.all(signs == signs[0]):
                chosen_idx = index_max[-1]
            else:
                # find the last index of the first sign
                first_sign = signs[0]
                chosen_idx = index_max[np.where(signs == first_sign)[0][-1]]
        else:
            chosen_idx = index_max[0]

        return chosen_idx + a.shape[0] - a_sum.shape[0]

    elif version == 3:
        # sign of the last element
        last_sign = np.sign(a[-1])

        i = len(a) - 2
        sign_change_idx = None
        zero_counter = 0
        while i >= 0:
            if np.sign(a[i]) != last_sign:
                if last_sign != 0 and np.sign(a[i]) == 0:
                    zero_counter += 1
                    if zero_counter >= 2:
                        break
                    i -= 1
                    continue
                else:
                    sign_change_idx = i
                    break
            i -= 1

        if sign_change_idx is None:
            return 0
        else:
            return len(a) - i - 1
    else:
        raise ValueError(f"Invalid version: {version}. Must be 1 or 2.")