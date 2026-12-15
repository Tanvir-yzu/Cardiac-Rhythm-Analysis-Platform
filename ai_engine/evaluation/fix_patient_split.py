
from pathlib import Path
import shutil

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = BASE_DIR / "data/processed/mitbih_beats.npz"
METADATA_FILE = BASE_DIR / "research/tables/mitbih_beat_metadata.csv"

BACKUP_DATA = BASE_DIR / "data/processed/mitbih_beats_before_q_fix.npz"
BACKUP_METADATA = BASE_DIR / "research/tables/mitbih_beat_metadata_before_q_fix.csv"

CLASSES = ["N", "S", "V", "F", "Q"]


def main():

    print("Loading current dataset...")

    data = np.load(DATA_FILE)
    X = data["X"]
    y = data["y"]
    split = data["split"].astype(str).copy()

    metadata = pd.read_csv(METADATA_FILE)

    if len(X) != len(metadata) or len(y) != len(metadata):
        raise ValueError("Dataset and metadata row counts do not match.")

    if not np.array_equal(
        metadata["split"].astype(str).to_numpy(),
        split
    ):
        raise ValueError("NPZ split and metadata split are inconsistent.")

    # Confirm expected original patient assignments.
    patient_102 = metadata["patient_group"] == "patient_102"
    patient_203 = metadata["patient_group"] == "patient_203"

    if not patient_102.any() or not patient_203.any():
        raise ValueError("Required patient groups were not found.")

    if set(split[patient_102]) != {"train"}:
        raise ValueError("patient_102 is not entirely in train.")

    if set(split[patient_203]) != {"validation"}:
        raise ValueError("patient_203 is not entirely in validation.")

    # Create independent backups.
    if BACKUP_DATA.exists() or BACKUP_METADATA.exists():
        raise FileExistsError(
            "Correction backup already exists. Rename it before rerunning."
        )

    shutil.copy2(DATA_FILE, BACKUP_DATA)
    shutil.copy2(METADATA_FILE, BACKUP_METADATA)

    print("Backups created.")

    # Move complete patient groups.
    split[patient_102] = "validation"
    split[patient_203] = "train"

    metadata.loc[patient_102, "split"] = "validation"
    metadata.loc[patient_203, "split"] = "train"

    # Verify patient leakage.
    leakage = metadata.groupby("patient_group")["split"].nunique()

    if (leakage > 1).any():
        raise ValueError("Patient leakage detected!")

    # Verify all class counts.
    result = pd.crosstab(
        split,
        y.astype(str)
    ).reindex(
        index=["train", "validation", "test"],
        columns=CLASSES,
        fill_value=0
    )

    print("\nUpdated class distribution:")
    print(result)

    # Minimum engineering targets.
    targets = {
        "train":      [500, 100, 100, 20, 500],
        "validation": [500, 100, 100, 20, 500],
        "test":       [500, 100, 100, 20, 500],
    }

    for split_name, minimums in targets.items():

        for class_name, minimum in zip(CLASSES, minimums):

            actual = int(result.loc[split_name, class_name])

            if actual < minimum:
                raise ValueError(
                    f"{split_name}/{class_name}: "
                    f"{actual} is below target {minimum}"
                )

    # Save updated dataset and metadata.
    # Preserve every array in the source NPZ (records, patient_groups,
    # sampling_rates, ...); only the split is replaced. The previous version
    # wrote X, y and split only, which silently dropped the metadata arrays.
    arrays = {key: data[key] for key in data.files}
    arrays["split"] = split

    np.savez_compressed(
        DATA_FILE,
        **arrays
    )

    metadata.to_csv(METADATA_FILE, index=False)

    print("\nPatient leakage: PASSED")
    print("Minimum class targets: PASSED")
    print("Updated dataset saved.")
    print("Split correction completed.")


if __name__ == "__main__":
    main()
