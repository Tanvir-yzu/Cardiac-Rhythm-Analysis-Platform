
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

METADATA_FILE = (
    BASE_DIR
    / "research"
    / "tables"
    / "mitbih_beat_metadata.csv"
)

NPZ_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "mitbih_beats.npz"
)

DISTRIBUTION_FILE = (
    BASE_DIR
    / "research"
    / "tables"
    / "mitbih_class_distribution.csv"
)

CLASSES = ["N", "S", "V", "F", "Q"]

TARGET = np.array([0.70, 0.15, 0.15])

SEARCH_ITERATIONS = 100_000

RANDOM_STATE = 42

# 47 patients:
# 33 train, 7 validation, 7 test
N_TEST_GROUPS = 7
N_VALIDATION_GROUPS = 7


# ============================================================
# LOAD EXISTING DATA
# ============================================================

def load_data():

    if not METADATA_FILE.exists():
        raise FileNotFoundError(METADATA_FILE)

    if not NPZ_FILE.exists():
        raise FileNotFoundError(NPZ_FILE)

    metadata = pd.read_csv(METADATA_FILE)

    dataset = np.load(NPZ_FILE)

    if len(metadata) != len(dataset["X"]):
        raise ValueError(
            "Metadata and ECG dataset sizes do not match."
        )

    return metadata, dataset


# ============================================================
# BUILD PATIENT CLASS MATRIX
# ============================================================

def build_patient_matrix(metadata):

    groups = sorted(
        metadata["patient_group"].unique()
    )

    matrix = np.zeros(
        (len(groups), len(CLASSES)),
        dtype=np.int64
    )

    for group_index, group in enumerate(groups):

        patient_data = metadata[
            metadata["patient_group"] == group
        ]

        counts = (
            patient_data["aami_label"]
            .value_counts()
        )

        for class_index, class_name in enumerate(CLASSES):

            matrix[group_index, class_index] = int(
                counts.get(class_name, 0)
            )

    return groups, matrix


# ============================================================
# SPLIT SCORING
# ============================================================

def evaluate_split(
    matrix,
    train_indices,
    validation_indices,
    test_indices
):

    train_counts = matrix[train_indices].sum(axis=0)

    validation_counts = matrix[
        validation_indices
    ].sum(axis=0)

    test_counts = matrix[test_indices].sum(axis=0)

    split_counts = np.vstack([
        train_counts,
        validation_counts,
        test_counts
    ])

    # Every class must exist in every split.
    if np.any(split_counts == 0):
        return None

    total_per_split = split_counts.sum(axis=1)

    total_samples = total_per_split.sum()

    actual_size_ratios = (
        total_per_split / total_samples
    )

    # Each row: class distribution across train/val/test.
    class_ratios = (
        split_counts / split_counts.sum(axis=0)
    ).T

    # Lower score means closer to target proportions.
    size_error = np.mean(
        (actual_size_ratios - TARGET) ** 2
    )

    class_error = np.mean(
        (class_ratios - TARGET) ** 2
    )

    score = (
        2.0 * size_error
        + class_error
    )

    return {
        "score": float(score),
        "split_counts": split_counts,
        "size_ratios": actual_size_ratios,
        "class_ratios": class_ratios,
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "test_indices": test_indices
    }


# ============================================================
# SEARCH FOR A VALID PATIENT-WISE SPLIT
# ============================================================

def find_best_split(groups, matrix):

    rng = np.random.default_rng(RANDOM_STATE)

    n_groups = len(groups)

    if n_groups != 47:
        print(
            f"Warning: expected 47 patient groups, "
            f"found {n_groups}."
        )

    if N_TEST_GROUPS + N_VALIDATION_GROUPS >= n_groups:
        raise ValueError(
            "Invalid patient group allocation."
        )

    best = None

    valid_candidates = 0

    print(
        f"\nSearching {SEARCH_ITERATIONS:,} "
        "patient-wise split candidates..."
    )

    for iteration in range(SEARCH_ITERATIONS):

        permutation = rng.permutation(n_groups)

        test_indices = permutation[
            :N_TEST_GROUPS
        ]

        validation_indices = permutation[
            N_TEST_GROUPS:
            N_TEST_GROUPS + N_VALIDATION_GROUPS
        ]

        train_indices = permutation[
            N_TEST_GROUPS + N_VALIDATION_GROUPS:
        ]

        result = evaluate_split(
            matrix,
            train_indices,
            validation_indices,
            test_indices
        )

        if result is None:
            continue

        valid_candidates += 1

        if best is None or result["score"] < best["score"]:

            best = result

    print(
        "Valid candidates found:",
        valid_candidates
    )

    if best is None:
        raise RuntimeError(
            "No split found containing all five classes "
            "in train, validation and test. "
            "Increase SEARCH_ITERATIONS or review class mapping."
        )

    print(
        "Best split score:",
        best["score"]
    )

    return best


# ============================================================
# ASSIGN SPLIT TO EACH BEAT
# ============================================================

def assign_splits(metadata, groups, result):

    group_to_split = {}

    for index in result["train_indices"]:
        group_to_split[groups[index]] = "train"

    for index in result["validation_indices"]:
        group_to_split[groups[index]] = "validation"

    for index in result["test_indices"]:
        group_to_split[groups[index]] = "test"

    metadata = metadata.copy()

    metadata["split"] = metadata[
        "patient_group"
    ].map(group_to_split)

    if metadata["split"].isna().any():
        raise RuntimeError(
            "Some patient groups were not assigned."
        )

    # Verify no patient leakage.
    patient_sets = {
        split_name: set(
            metadata.loc[
                metadata["split"] == split_name,
                "patient_group"
            ]
        )
        for split_name in [
            "train",
            "validation",
            "test"
        ]
    }

    assert not (
        patient_sets["train"] & patient_sets["validation"]
    )

    assert not (
        patient_sets["train"] & patient_sets["test"]
    )

    assert not (
        patient_sets["validation"] & patient_sets["test"]
    )

    return metadata, group_to_split


# ============================================================
# SAVE UPDATED DATASET
# ============================================================

def save_dataset(metadata, dataset):

    metadata.to_csv(
        METADATA_FILE,
        index=False
    )

    # Preserve all original arrays; update only split.
    arrays = {
        key: dataset[key]
        for key in dataset.files
    }

    arrays["split"] = metadata[
        "split"
    ].to_numpy(dtype="<U10")

    np.savez_compressed(
        NPZ_FILE,
        **arrays
    )

    distribution = (
        metadata
        .groupby(["split", "aami_label"])
        .size()
        .unstack(fill_value=0)
        .reindex(
            index=["train", "validation", "test"],
            columns=CLASSES,
            fill_value=0
        )
    )

    distribution.to_csv(
        DISTRIBUTION_FILE
    )

    return distribution


# ============================================================
# PRINT REPORT
# ============================================================

def print_report(metadata, group_to_split, distribution, result):

    print("\n" + "=" * 65)
    print("OPTIMIZED PATIENT-WISE DATASET SPLIT")
    print("=" * 65)

    print("\nPATIENT GROUPS")

    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        patients = sorted([
            group
            for group, assigned_split in group_to_split.items()
            if assigned_split == split_name
        ])

        print(f"\n{split_name.upper()}: {len(patients)} patients")

        print(", ".join(patients))

    print("\nBEAT COUNTS")

    print(
        metadata["split"]
        .value_counts()
        .reindex(
            ["train", "validation", "test"],
            fill_value=0
        )
        .to_string()
    )

    print("\nCLASS DISTRIBUTION")

    print(distribution.to_string())

    print("\nCLASS PRESENCE CHECK")

    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        counts = distribution.loc[split_name]

        for class_name in CLASSES:

            status = (
                "OK"
                if counts[class_name] > 0
                else "MISSING"
            )

            print(
                f"{split_name:12s} "
                f"{class_name}: "
                f"{counts[class_name]:6d} "
                f"{status}"
            )

    print("\nSPLIT RATIOS")

    for split_name, ratio in zip(
        ["train", "validation", "test"],
        result["size_ratios"]
    ):

        print(
            f"{split_name:12s}: {ratio * 100:.2f}%"
        )

    print("\nPatient leakage: PASSED")

    print("\nUpdated files:")
    print(METADATA_FILE)
    print(NPZ_FILE)
    print(DISTRIBUTION_FILE)


# ============================================================
# MAIN
# ============================================================

def main():

    metadata, dataset = load_data()

    groups, matrix = build_patient_matrix(
        metadata
    )

    print("Total patient groups:", len(groups))

    print("Total ECG beats:", len(metadata))

    print("\nPatient-wise class counts:")
    print(
        pd.DataFrame(
            matrix,
            index=groups,
            columns=CLASSES
        ).to_string()
    )

    result = find_best_split(
        groups,
        matrix
    )

    metadata, group_to_split = assign_splits(
        metadata,
        groups,
        result
    )

    distribution = save_dataset(
        metadata,
        dataset
    )

    print_report(
        metadata,
        group_to_split,
        distribution,
        result
    )

    print("\nPatient-wise split optimization completed.")


if __name__ == "__main__":
    main()
