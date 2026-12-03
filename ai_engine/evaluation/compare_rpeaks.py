
from pathlib import Path

import wfdb
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, find_peaks


# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

RECORD_PATH = BASE_DIR / "data" / "raw" / "mitdb" / "100"

FS = 360
CHANNEL_INDEX = 0
TOLERANCE_SECONDS = 0.10

# MIT-BIH beat annotation symbols.
# Rhythm markers such as '+' are excluded.
BEAT_SYMBOLS = {
    "N", "L", "R", "B",
    "A", "a", "J", "S",
    "V", "r", "F", "e",
    "j", "n", "E", "/",
    "f", "Q", "?"
}


# ==========================================
# 2. Load ECG and reference annotations
# ==========================================

record = wfdb.rdrecord(str(RECORD_PATH))

annotation = wfdb.rdann(
    str(RECORD_PATH),
    extension="atr"
)

raw_signal = record.p_signal[:, CHANNEL_INDEX]
fs = record.fs

# Keep only beat annotations
reference_samples = np.array([
    sample
    for sample, symbol in zip(
        annotation.sample,
        annotation.symbol
    )
    if symbol in BEAT_SYMBOLS
])

print("Reference beat annotations:", len(reference_samples))


# ==========================================
# 3. Filter ECG
# ==========================================

def bandpass_filter(signal, fs):

    sos = butter(
        4,
        [0.5, 40.0],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    return sosfiltfilt(sos, signal)


filtered_signal = bandpass_filter(raw_signal, fs)


# ==========================================
# 4. Detect R-peaks
# ==========================================

def detect_r_peaks(signal, fs):

    minimum_distance = int(0.25 * fs)

    prominence = max(
        0.15,
        0.5 * np.std(signal)
    )

    peaks, _ = find_peaks(
        signal,
        distance=minimum_distance,
        prominence=prominence
    )

    return peaks


detected_peaks = detect_r_peaks(filtered_signal, fs)


# ==========================================
# 5. Match reference and detected peaks
# ==========================================

tolerance_samples = int(TOLERANCE_SECONDS * fs)

used_detected = set()
timing_errors = []

true_positive = 0

for reference in reference_samples:

    left = np.searchsorted(
        detected_peaks,
        reference - tolerance_samples,
        side="left"
    )

    right = np.searchsorted(
        detected_peaks,
        reference + tolerance_samples,
        side="right"
    )

    candidates = [
        index
        for index in range(left, right)
        if index not in used_detected
    ]

    if candidates:

        best_index = min(
            candidates,
            key=lambda index: abs(
                int(detected_peaks[index]) - int(reference)
            )
        )

        used_detected.add(best_index)

        true_positive += 1

        timing_errors.append(
            abs(
                int(detected_peaks[best_index]) - int(reference)
            ) / fs
        )


false_positive = len(detected_peaks) - true_positive

false_negative = len(reference_samples) - true_positive


# ==========================================
# 6. Evaluation metrics
# ==========================================

sensitivity = (
    true_positive /
    (true_positive + false_negative)
    if true_positive + false_negative else 0
)

ppv = (
    true_positive /
    (true_positive + false_positive)
    if true_positive + false_positive else 0
)

f1_score = (
    2 * sensitivity * ppv / (sensitivity + ppv)
    if sensitivity + ppv else 0
)

mean_timing_error = (
    np.mean(timing_errors)
    if timing_errors else 0
)


# ==========================================
# 7. Print results
# ==========================================

print("\n========== R-PEAK EVALUATION ==========")

print("Reference peaks:", len(reference_samples))
print("Detected peaks:", len(detected_peaks))

print("\nTrue Positives (TP):", true_positive)
print("False Positives (FP):", false_positive)
print("False Negatives (FN):", false_negative)

print("\nSensitivity:", round(sensitivity * 100, 2), "%")
print("Positive Predictive Value:", round(ppv * 100, 2), "%")
print("F1-score:", round(f1_score * 100, 2), "%")

print(
    "Mean timing error:",
    round(mean_timing_error * 1000, 2),
    "ms"
)


# ==========================================
# 8. Visual comparison: First 10 seconds
# ==========================================

duration = 10

limit = int(duration * fs)

time_axis = np.arange(limit) / fs

reference_visible = reference_samples[
    reference_samples < limit
]

detected_visible = detected_peaks[
    detected_peaks < limit
]

plt.figure(figsize=(16, 6))

plt.plot(
    time_axis,
    filtered_signal[:limit],
    label="Filtered ECG",
    linewidth=0.8
)

plt.scatter(
    reference_visible / fs,
    filtered_signal[reference_visible],
    marker="o",
    facecolors="none",
    edgecolors="green",
    s=90,
    label="Reference annotations"
)

plt.scatter(
    detected_visible / fs,
    filtered_signal[detected_visible],
    marker="x",
    color="red",
    s=35,
    label="Detected R-peaks"
)

plt.title("Reference vs Detected R-peaks - MIT-BIH Record 100")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (mV)")
plt.grid(True)
plt.legend()
plt.tight_layout()

output_dir = BASE_DIR / "research" / "figures"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "rpeak_comparison_100.png"

plt.savefig(output_path, dpi=150)

print("\nComparison graph saved:", output_path)

plt.show()
