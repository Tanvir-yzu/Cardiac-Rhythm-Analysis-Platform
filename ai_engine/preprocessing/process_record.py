
from pathlib import Path

import wfdb
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, find_peaks


# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "mitdb"

RECORD_NAME = "100"

SAMPLING_RATE = 360
CHANNEL_INDEX = 0

LOWCUT = 0.5
HIGHCUT = 40.0

PLOT_DURATION = 10


# ==========================================
# 2. Load ECG signal
# ==========================================

record_path = DATA_DIR / RECORD_NAME

record = wfdb.rdrecord(str(record_path))

sampling_rate = record.fs

raw_signal = record.p_signal[:, CHANNEL_INDEX]

print("Record:", RECORD_NAME)
print("Sampling rate:", sampling_rate)
print("Signal length:", len(raw_signal))
print("Selected channel:", record.sig_name[CHANNEL_INDEX])


# ==========================================
# 3. Bandpass filtering
# ==========================================

def bandpass_filter(signal, fs, lowcut=0.5, highcut=40.0):

    nyquist = fs / 2

    sos = butter(
        4,
        [lowcut / nyquist, highcut / nyquist],
        btype="bandpass",
        output="sos"
    )

    filtered = sosfiltfilt(sos, signal)

    return filtered


filtered_signal = bandpass_filter(
    raw_signal,
    sampling_rate,
    LOWCUT,
    HIGHCUT
)

print("\nFiltering completed.")


# ==========================================
# 4. R-peak detection
# ==========================================

def detect_r_peaks(signal, fs):

    minimum_distance = int(0.25 * fs)

    prominence = max(
        0.15,
        0.5 * np.std(signal)
    )

    peaks, properties = find_peaks(
        signal,
        distance=minimum_distance,
        prominence=prominence
    )

    return peaks


r_peaks = detect_r_peaks(
    filtered_signal,
    sampling_rate
)

print("Detected R-peaks:", len(r_peaks))


# ==========================================
# 5. RR interval calculation
# ==========================================

rr_intervals = np.diff(r_peaks) / sampling_rate

heart_rates = 60 / rr_intervals

if len(rr_intervals) > 0:

    print("\n========== RHYTHM INFORMATION ==========")

    print(
        "Average RR interval:",
        round(float(np.mean(rr_intervals)), 3),
        "seconds"
    )

    print(
        "Average estimated heart rate:",
        round(float(np.mean(heart_rates)), 2),
        "BPM"
    )

    print(
        "Minimum estimated heart rate:",
        round(float(np.min(heart_rates)), 2),
        "BPM"
    )

    print(
        "Maximum estimated heart rate:",
        round(float(np.max(heart_rates)), 2),
        "BPM"
    )


# ==========================================
# 6. Plot first 10 seconds
# ==========================================

number_of_samples = int(PLOT_DURATION * sampling_rate)

time_axis = (
    np.arange(number_of_samples) / sampling_rate
)

raw_segment = raw_signal[:number_of_samples]

filtered_segment = filtered_signal[:number_of_samples]

visible_peaks = r_peaks[
    r_peaks < number_of_samples
]

fig, axes = plt.subplots(
    2,
    1,
    figsize=(16, 9),
    sharex=True
)

# Raw ECG
axes[0].plot(
    time_axis,
    raw_segment,
    linewidth=0.8
)

axes[0].set_title("Raw ECG Signal - Record 100")
axes[0].set_ylabel("Amplitude (mV)")
axes[0].grid(True)

# Filtered ECG and detected peaks
axes[1].plot(
    time_axis,
    filtered_segment,
    linewidth=0.8,
    label="Filtered ECG"
)

axes[1].scatter(
    visible_peaks / sampling_rate,
    filtered_signal[visible_peaks],
    color="red",
    marker="x",
    label="Detected R-peaks"
)

axes[1].set_title("Filtered ECG with Detected R-peaks")
axes[1].set_xlabel("Time (seconds)")
axes[1].set_ylabel("Amplitude (mV)")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

# ==========================================
# 7. Save results
# ==========================================

output_dir = BASE_DIR / "research" / "figures"

output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "ecg_processing_100.png"

plt.savefig(
    output_path,
    dpi=150
)

print("\nGraph saved:", output_path)

plt.show()
