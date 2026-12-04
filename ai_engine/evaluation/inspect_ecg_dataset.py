
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = (
    BASE_DIR / "data" / "processed" / "mitbih_beats.npz"
)

OUTPUT_DIR = BASE_DIR / "research" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["N", "S", "V", "F", "Q"]


def main():

    print("Loading ECG dataset...")

    data = np.load(DATA_FILE)

    X = data["X"]
    y = data["y"]
    split = data["split"]

    print("\n========== DATASET INFORMATION ==========")

    print("X shape:", X.shape)
    print("X dtype:", X.dtype)
    print("y shape:", y.shape)
    print("Split shape:", split.shape)

    print("\n========== DATA INTEGRITY ==========")

    print("NaN values:", np.isnan(X).sum())
    print("Infinite values:", np.isinf(X).sum())

    print("Minimum amplitude:", X.min())
    print("Maximum amplitude:", X.max())
    print("Mean amplitude:", X.mean())
    print("Standard deviation:", X.std())

    print("\n========== CLASS DISTRIBUTION ==========")

    for class_name in CLASSES:

        count = np.sum(y == class_name)

        print(f"{class_name}: {count}")

    print("\n========== SPLIT DISTRIBUTION ==========")

    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        print(
            split_name,
            np.sum(split == split_name)
        )

    # ------------------------------------------------
    # Plot sample ECG waveforms
    # ------------------------------------------------

    fig, axes = plt.subplots(
        5,
        1,
        figsize=(12, 14)
    )

    sample_rate = 360

    time_axis = np.arange(X.shape[1]) / sample_rate

    rng = np.random.default_rng(42)

    for index, class_name in enumerate(CLASSES):

        class_indices = np.where(
            y == class_name
        )[0]

        if len(class_indices) == 0:

            axes[index].set_title(
                f"Class {class_name}: No samples"
            )

            continue

        sample_index = rng.choice(
            class_indices
        )

        axes[index].plot(
            time_axis,
            X[sample_index]
        )

        axes[index].set_title(
            f"AAMI Class {class_name}"
        )

        axes[index].set_xlabel(
            "Time (seconds)"
        )

        axes[index].set_ylabel(
            "Amplitude (mV)"
        )

        axes[index].grid(True)

    plt.tight_layout()

    output_file = (
        OUTPUT_DIR / "aami_ecg_waveforms.png"
    )

    plt.savefig(
        output_file,
        dpi=200
    )

    plt.close()

    print("\nWaveform figure saved:")
    print(output_file)

    print("\nDataset inspection completed.")


if __name__ == "__main__":

    main()
