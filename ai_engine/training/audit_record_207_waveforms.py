from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wfdb


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "raw" / "mitdb"
OUTPUT_DIR = BASE_DIR / "research" / "figures"

RECORD = "207"
MIN_GAP_SECONDS = 5.0
CONTEXT_SECONDS = 5.0
MAX_FULL_GAP_POINTS = 3000

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

record_path = DATA_DIR / RECORD

record = wfdb.rdrecord(str(record_path))
annotation = wfdb.rdann(str(record_path), "atr")

fs = record.fs
signal = record.p_signal[:, 0]

beat_symbols = {
    "N", "L", "R", "e", "j",
    "A", "a", "J", "S",
    "V", "E", "F", "/", "f", "Q"
}

beats = [
    (int(sample), symbol)
    for sample, symbol in zip(
        annotation.sample,
        annotation.symbol
    )
    if symbol in beat_symbols
]

print(f"Record: {RECORD}")
print(f"Sampling rate: {fs} Hz")
print(f"Signal length: {len(signal)} samples")
print(f"Duration: {len(signal) / fs:.2f} seconds")

long_gaps = []

for (left_sample, left_symbol), (right_sample, right_symbol) in zip(
    beats[:-1], beats[1:]
):
    gap_seconds = (right_sample - left_sample) / fs

    if gap_seconds >= MIN_GAP_SECONDS:
        long_gaps.append({
            "left_sample": left_sample,
            "right_sample": right_sample,
            "left_symbol": left_symbol,
            "right_symbol": right_symbol,
            "gap_seconds": gap_seconds,
        })

print(f"\nLong gaps found: {len(long_gaps)}")

for index, gap in enumerate(long_gaps, start=1):
    left = gap["left_sample"]
    right = gap["right_sample"]
    duration = gap["gap_seconds"]

    print(
        f"\nGap {index}: "
        f"{left} ({gap['left_symbol']}) -> "
        f"{right} ({gap['right_symbol']}) | "
        f"{duration:.3f} sec"
    )

    start = max(0, left - int(CONTEXT_SECONDS * fs))
    end = min(len(signal), right + int(CONTEXT_SECONDS * fs))

    segment = signal[start:end]
    time_axis = np.arange(start, end) / fs

    # Full interval plot: downsample only for visualization.
    gap_signal = signal[left:right]
    step = max(1, len(gap_signal) // MAX_FULL_GAP_POINTS)

    gap_time = np.arange(left, right, step) / fs
    gap_values = gap_signal[::step]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    axes[0].plot(time_axis, segment, linewidth=0.5)
    axes[0].axvline(left / fs, linestyle="--", label="Left annotation")
    axes[0].axvline(right / fs, linestyle="--", label="Right annotation")
    axes[0].set_title(
        f"Record 207 - Gap {index}: {duration:.2f} seconds "
        f"({gap['left_symbol']} to {gap['right_symbol']})"
    )
    axes[0].set_xlabel("Time (seconds)")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(gap_time, gap_values, linewidth=0.5)
    axes[1].set_title("Signal inside the long interval")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(True)

    fig.tight_layout()

    output_path = OUTPUT_DIR / f"record_207_gap_{index}.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"Saved: {output_path}")

print("\nWaveform audit completed.")