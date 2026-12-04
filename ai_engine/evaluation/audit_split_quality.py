
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "mitbih_beats.npz"
)

METADATA_FILE = (
    BASE_DIR
    / "research"
    / "tables"
    / "mitbih_beat_metadata.csv"
)

CLASSES = ["N", "S", "V", "F", "Q"]

SPLITS = ["train", "validation", "test"]

# Engineering targets, not official AAMI standards.
MINIMUM_TARGETS = {
    "train": {
        "N": 500,
        "S": 100,
        "V": 100,
        "F": 20,
        "Q": 500,
    },
    "validation": {
        "N": 500,
        "S": 100,
        "V": 100,
        "F": 20,
        "Q": 500,
    },
    "test": {
        "N": 500,
        "S": 100,
        "V": 100,
        "F": 20,
        "Q": 500,
    },
}


def main():

    print("Loading dataset...")

    data = np.load(DATA_FILE)

    X = data["X"]
    y = data["y"]
    split = data["split"]

    print("\n========== DATASET ==========")
    print("Total beats:", len(X))
    print("Waveform shape:", X.shape)

    df = pd.DataFrame({
        "class": y.astype(str),
        "split": split.astype(str),
    })

    print("\n========== CLASS DISTRIBUTION ==========")

    distribution = pd.crosstab(
        df["split"],
        df["class"]
    )

    distribution = distribution.reindex(
        index=SPLITS,
        columns=CLASSES,
        fill_value=0
    )

    print(distribution.to_string())

    print("\n========== CLASS PERCENTAGES ==========")

    percentages = distribution.div(
        distribution.sum(axis=1),
        axis=0
    ) * 100

    print(percentages.round(2).to_string())

    print("\n========== MINIMUM SAMPLE AUDIT ==========")

    for split_name in SPLITS:

        print(f"\n[{split_name.upper()}]")

        for class_name in CLASSES:

            actual = int(
                distribution.loc[split_name, class_name]
            )

            required = MINIMUM_TARGETS[
                split_name
            ][class_name]

            status = (
                "PASS"
                if actual >= required
                else "WARNING"
            )

            print(
                f"{class_name}: {actual} / "
                f"{required} -> {status}"
            )

    print("\n========== PATIENT LEAKAGE AUDIT ==========")

    if METADATA_FILE.exists():

        metadata = pd.read_csv(METADATA_FILE)

        print("Metadata columns:")
        print(metadata.columns.tolist())

        patient_column = next(
            (
                col for col in [
                    "patient_group",
                    "patient_id",
                    "patient"
                ]
                if col in metadata.columns
            ),
            None
        )

        if patient_column and "split" in metadata.columns:

            leakage = metadata.groupby(
                patient_column
            )["split"].nunique()

            leaked = leakage[leakage > 1]

            if len(leaked) == 0:
                print("Patient leakage: PASSED")
            else:
                print("Patient leakage: FAILED")
                print(leaked)

        else:
            print(
                "Could not automatically identify "
                "patient and split columns."
            )

    else:
        print("Metadata file not found.")

    print("\nSplit quality audit completed.")


if __name__ == "__main__":
    main()
