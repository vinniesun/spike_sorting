import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


def process_folder(folder):
    print(f"Processing: {folder}")
    # Add your code here.

def summarize_array(name, array):
    preview = np.array2string(array.ravel()[:8], separator=", ")
    return (
        f"{name}: shape={array.shape}, dtype={array.dtype}, "
        f"first {min(8, array.size)} values={preview}\n"
    )

def on_window_size_changed(value: int):
    if hasattr(window, "loaded_data"):
        window.loaded_data["half_window_size"] = value

    # Replace the first line without rebuilding the array summaries.
    cursor = output_box.textCursor()
    cursor.movePosition(cursor.MoveOperation.Start)
    cursor.movePosition(
        cursor.MoveOperation.EndOfBlock,
        cursor.MoveMode.KeepAnchor,
    )
    cursor.insertText(f"Half window size: {value}")

def on_index_changed(value: int):
    if hasattr(window, "loaded_data"):
        window.loaded_data["index_of_interest"] = value

    # Replace the first line without rebuilding the array summaries.
    cursor = output_box.textCursor()
    cursor.movePosition(cursor.MoveOperation.Start)
    cursor.movePosition(
        cursor.MoveOperation.EndOfBlock,
        cursor.MoveMode.KeepAnchor,
    )
    cursor.insertText(f"Index of interest: {value}")

def on_display_clicked():
    data = window.loaded_data

    pre_dup_times = data["pre_detected_time"]
    post_dup_times = np.asarray(data["post_detected_time"]).ravel()
    post_dup_channels = np.asarray(data["post_detected_channels"]).ravel()
    ks_spike_times = np.asarray(data["spike_times"]).ravel()
    idx_of_int = data["index_of_interest"]
    half_window = data["half_window_size"]

    min_idx, max_idx = idx_of_int - half_window, idx_of_int + half_window

    figure.clear()
    ax1, ax2 = figure.subplots(1, 2, sharey=True)
    for i in range(num_channels):
        chosen_idx_pre = np.where((pre_dup_times[i] >= min_idx) & (pre_dup_times[i] <= max_idx))[0]
        ax1.scatter(pre_dup_times[i][chosen_idx_pre], [i] * len(chosen_idx_pre), c='blue', s=3, marker="*")

        chosen_idx_post = np.where(
            (post_dup_channels == i)
            & (post_dup_times >= min_idx)
            & (post_dup_times <= max_idx)
        )[0]
        ax2.scatter(post_dup_times[chosen_idx_post], [i] * len(chosen_idx_post), c='blue', s=3, marker="*")

    chosen_ks_spk_time = np.where((ks_spike_times >= min_idx) & (ks_spike_times <= max_idx))[0]
    if chosen_ks_spk_time.size:
        for val in chosen_ks_spk_time:
            ax1.axvline(ks_spike_times[val], color="tab:red", linestyle="--", alpha=0.5)
            ax2.axvline(ks_spike_times[val], color="tab:red", linestyle="--", alpha=0.5)

    ax1.set_title("Pre-Deduplication Spike Times")
    ax2.set_title("Post-Deduplication Spike Times")
    ax1.set_ylim(0, num_channels)
    ax2.set_ylim(0, num_channels)
    ax1.set_xlim(min_idx, max_idx)
    ax2.set_xlim(min_idx, max_idx)
    ax1.set_xlabel("Index")
    ax2.set_xlabel("Index")
    ax1.set_ylabel("Channel ID")

    canvas.show()
    canvas.draw_idle()

def on_load_data_clicked():
    """
    Qt doesn't use the return value of a clicked handler. 
    Storing the arrays on window.loaded_data keeps the full data available for later use—for example, 
    window.loaded_data["spike_times"]—while the box shows a scrollable preview.
    Your existing load_data_button.setEnabled(False) still prevents a second click
    """

    load_data_button.setEnabled(False)

    spike_times = np.load(f"{ks_filepath}/spike_times.npy")
    spike_times = spike_times[spike_times < total_samples]

    pre_detected_time = []
    for i in range(num_channels):
        detected_time = np.load(f"{PREDEDUDPLICATION_FOLDER}spike_time_channel_{i}.npy")
        pre_detected_time.append(detected_time)
    
    post_detected_time = np.load(f"{POSTDEDUPLICATION_FOLDER}dv_detected_spike_times.npy")
    post_detected_channels = np.load(f"{POSTDEDUPLICATION_FOLDER}dv_detected_channels.npy")

    window.loaded_data = {
        "spike_times": spike_times,
        "pre_detected_time": pre_detected_time,
        "post_detected_time": post_detected_time,
        "post_detected_channels": post_detected_channels,
        "index_of_interest": index_of_interest.value(),
        "half_window_size": half_window_size.value(),
    }

    lines = [
        f"Index of interest: {index_of_interest.value()}\n",
        f"Half window size: {half_window_size.value()}\n",
        summarize_array("spike_times", spike_times),
        summarize_array("post_detected_time", post_detected_time),
        summarize_array("post_detected_channels", post_detected_channels),
        "",
        f"pre_detected_time ({len(pre_detected_time)} channels):",
    ]

    for channel, times in enumerate(pre_detected_time):
        lines.append(summarize_array(f"  Channel {channel}", times))

    output_box.setPlainText("\n".join(lines))

    display_button.setEnabled(True)

if __name__ == "__main__":
    app = QApplication(sys.argv)

    window = QWidget()
    window.setWindowTitle("Select a folder")
    window.resize(1920, 1080)

    # base_dir = Path.home()  # Or use Path(r"C:\Users\YourName\Documents")
    base_dir = Path("./")

    # folder_dropdown = QComboBox()
    # folder_dropdown.setPlaceholderText("Select a folder")

    load_data_button = QPushButton("Load Data", window)
    load_data_button.setGeometry(10, 10, 300, 40)  # x, y, width, height

    output_box = QPlainTextEdit(window)
    output_box.setGeometry(10, 60, 300, 300)  # x, y, width, height
    output_box.setReadOnly(True)
    output_box.setPlaceholderText("Click Load Data to see the loaded variables.")

    display_button = QPushButton("Display Detection Windows", window)
    display_button.setGeometry(10, 370, 300, 40)  # x, y, width, height
    display_button.setEnabled(False)

    figure = Figure(layout="constrained")
    canvas = FigureCanvasQTAgg(figure)
    canvas.setParent(window)
    canvas.setGeometry(330, 10, 1570, 1000)  # x, y, width, height
    canvas.hide()  # Reveal it on the first click

    index_of_interest_label = QLabel("Index of interest:", window)
    index_of_interest_label.setGeometry(10, 420, 100, 40)
    index_of_interest = QSpinBox(window)
    index_of_interest.setGeometry(110, 420, 200, 40)  # Above the Load Data button
    index_of_interest.setRange(0, 100_000)
    index_of_interest.setValue(200)
    index_of_interest.valueChanged.connect(on_index_changed)
    on_index_changed(index_of_interest.value())  # Show the initial value

    half_window_size_label = QLabel("Half window size (ms):", window)
    half_window_size_label.setGeometry(10, 470, 100, 40)
    half_window_size = QSpinBox(window)
    half_window_size.setGeometry(110, 470, 200, 40)  # Above the Load Data button
    half_window_size.setRange(0, 100_000)
    half_window_size.setValue(100)
    half_window_size.valueChanged.connect(on_window_size_changed)
    on_window_size_changed(half_window_size.value())  # Show the initial value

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

    load_data_button.clicked.connect(on_load_data_clicked)
    display_button.clicked.connect(on_display_clicked)

    window.show()
    sys.exit(app.exec())