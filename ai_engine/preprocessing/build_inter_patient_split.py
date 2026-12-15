"""
Build the inter-patient (DS1 / DS2) dataset.

Reads the existing beat dataset made by segment_beats.py:

    data/processed/mitbih_beats.npz
    research/tables/mitbih_beat_metadata.csv

and writes a new dataset with the de Chazal DS1 / DS2 split:

    data/processed/mitbih_beats_ds1_ds2.npz
    research/tables/mitbih_beat_metadata_ds1_ds2.csv
    research/tables/mitbih_class_distribution_ds1_ds2.csv
    research/tables/mitbih_record_split_ds1_ds2.csv

The original files are not changed, so earlier results
(CNN V1 to V4 on the old split) can still be reproduced.

No raw MIT-BIH signals are needed.

Run:
    python ai_engine/preprocessing/build_inter_patient_split.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from ai_engine.preprocessing.splits import (
    AAMI_EVAL_CLASSES,
    EXCLUDE_SHARED_SUBJECT,
    SHARED_SUBJECT_RECORD,
    PACED_RECORDS,
    SPLIT_NAME,
    TEST_RECORDS,
    TRAIN_RECORDS,
    VALIDATION_RECORDS,
    assign_inter_patient_split,
    verify_inter_patient_split,
)

PROCESSED_DIR = BASE_DIR / "data" / "processed"
TABLE_DIR = BASE_DIR / "research" / "tables"

SOURCE_NPZ = PROCESSED_DIR / "mitbih_beats.npz"
SOURCE_METADATA = TABLE_DIR / "mitbih_beat_metadata.csv"

OUTPUT_NPZ = PROCESSED_DIR / f"mitbih_beats_{SPLIT_NAME}.npz"

OUTPUT_METADATA = (
    TABLE_DIR / f"mitbih_beat_metadata_{SPLIT_NAME}.csv"
)

OUTPUT_DISTRIBUTION = (
    TABLE_DIR / f"mitbih_class_distribution_{SPLIT_NAME}.csv"
)

OUTPUT_RECORD_TABLE = (
    TABLE_DIR / f"mitbih_record_split_{SPLIT_NAME}.csv"
)

ALL_CLASSES = ["N", "S", "V", "F", "Q"]

SPLIT_ORDER = ["train", "validation", "test", "excluded"]


# ============================================================
# 2. LOAD AND VERIFY SOURCE DATA
# ============================================================

def load_source_data():

    if not SOURCE_NPZ.exists():
        raise FileNotFoundError(
            f"Dataset not found: {SOURCE_NPZ}\n"
            "Run ai_engine/preprocessing/segment_beats.py first."
        )

    if not SOURCE_METADATA.exists():
        raise FileNotFoundError(
            f"Metadata not found: {SOURCE_METADATA}"
        )

    with np.load(SOURCE_NPZ, allow_pickle=False) as data:

        X = data["X"].astype(np.float32)
        y = data["y"].astype(str)

    metadata = pd.read_csv(
        SOURCE_METADATA,
        dtype={"record": str}
    )

    if len(X) != len(metadata) or len(y) != len(metadata):
        raise ValueError(
            "NPZ and metadata row counts do not match: "
            f"{len(X)} vs {len(metadata)}"
        )

    # Rows must be in the same order in both files.
    if not np.array_equal(
        y,
        metadata["aami_label"].astype(str).to_numpy()
    ):
        raise ValueError(
            "NPZ labels and metadata labels are not in "
            "the same order."
        )

    required_columns = [
        "record",
        "patient_group",
        "r_peak_sample",
        "annotation_symbol",
        "aami_label",
    ]

    missing = [
        column
        for column in required_columns
        if column not in metadata.columns
    ]

    if missing:
        raise ValueError(
            f"Missing metadata columns: {missing}"
        )

    return X, y, metadata


# ============================================================
# 3. BUILD SPLIT TABLES
# ============================================================

def build_split_metadata(metadata):

    """
    Add the DS1 / DS2 split to a copy of the metadata.
    The old split is kept in the "legacy_split" column.
    """

    output = metadata.copy()

    if "split" in output.columns:
        output = output.rename(
            columns={"split": "legacy_split"}
        )

    split, reason = assign_inter_patient_split(
        output["record"].astype(str).to_numpy(),
        output["aami_label"].astype(str).to_numpy()
    )

    output["split"] = split
    output["exclusion_reason"] = reason

    return output


def class_distribution(split_metadata):

    distribution = (
        pd.crosstab(
            split_metadata["split"],
            split_metadata["aami_label"]
        )
        .reindex(
            index=SPLIT_ORDER,
            columns=ALL_CLASSES,
            fill_value=0
        )
    )

    distribution["Total"] = distribution.sum(axis=1)

    distribution.index.name = "split"

    return distribution


def record_table(split_metadata):

    table = (
        pd.crosstab(
            split_metadata["record"].astype(str),
            split_metadata["aami_label"]
        )
        .reindex(columns=ALL_CLASSES, fill_value=0)
    )

    table["Total"] = table.sum(axis=1)

    def record_split(record):

        if record in PACED_RECORDS:
            return "excluded (paced)"

        if (
            EXCLUDE_SHARED_SUBJECT
            and record == SHARED_SUBJECT_RECORD
        ):
            return "excluded (same subject as 202)"

        if record in VALIDATION_RECORDS:
            return "validation"

        if record in TRAIN_RECORDS:
            return "train"

        if record in TEST_RECORDS:
            return "test"

        return "unknown"

    table.insert(
        0,
        "split",
        [record_split(record) for record in table.index]
    )

    table.index.name = "record"

    order = {
        "train": 0,
        "validation": 1,
        "test": 2,
        "excluded (paced)": 3,
        "excluded (same subject as 202)": 4,
        "unknown": 5,
    }

    table = table.sort_values(
        by=["split", "Total"],
        key=lambda column: (
            column.map(order)
            if column.name == "split"
            else -column
        )
    )

    return table


# ============================================================
# 4. MAIN
# ============================================================

def main():

    print("=" * 60)
    print("MIT-BIH INTER-PATIENT SPLIT (DS1 / DS2)")
    print("=" * 60)

    X, y, metadata = load_source_data()

    split_metadata = build_split_metadata(metadata)

    shared = verify_inter_patient_split(
        split_metadata["split"].to_numpy(),
        split_metadata["patient_group"].to_numpy()
    )

    print("\nPatient-wise split verification: PASSED")

    if shared:
        print(
            "Note: records 201 (train) and 202 (test) are "
            "the same subject. This is part of the standard "
            "DS1 / DS2 split. Set EXCLUDE_SHARED_SUBJECT = True "
            "in splits.py for the 'clean' split without 201."
        )
    elif EXCLUDE_SHARED_SUBJECT:
        print("Record 201 excluded (same subject as 202).")

    split = split_metadata["split"].to_numpy(dtype="<U10")

    # ========================================================
    # SAVE NPZ DATASET
    # ========================================================

    np.savez_compressed(

        OUTPUT_NPZ,

        X=X,

        y=y.astype("<U1"),

        split=split,

        records=split_metadata["record"].to_numpy(dtype="<U3"),

        patient_groups=split_metadata[
            "patient_group"
        ].to_numpy(dtype="<U20"),

        r_peak_samples=split_metadata[
            "r_peak_sample"
        ].to_numpy(dtype=np.int64),

        annotation_symbols=split_metadata[
            "annotation_symbol"
        ].to_numpy(dtype="<U2"),

        class_names=np.asarray(
            AAMI_EVAL_CLASSES,
            dtype="<U1"
        ),
    )

    # ========================================================
    # SAVE TABLES
    # ========================================================

    split_metadata.to_csv(OUTPUT_METADATA, index=False)

    distribution = class_distribution(split_metadata)
    distribution.to_csv(OUTPUT_DISTRIBUTION)

    records = record_table(split_metadata)
    records.to_csv(OUTPUT_RECORD_TABLE)

    # ========================================================
    # VERIFY SAVED FILE
    # ========================================================

    with np.load(OUTPUT_NPZ, allow_pickle=False) as saved:

        if len(saved["X"]) != len(X):
            raise RuntimeError("Saved row count mismatch.")

        if not np.array_equal(saved["split"], split):
            raise RuntimeError("Saved split mismatch.")

    # ========================================================
    # REPORT
    # ========================================================

    train_records = [
        record
        for record in TRAIN_RECORDS
        if not (
            EXCLUDE_SHARED_SUBJECT
            and record == SHARED_SUBJECT_RECORD
        )
    ]

    print("\nTrain records:", ", ".join(train_records))
    print("Validation records:", ", ".join(VALIDATION_RECORDS))
    print("Test records:", ", ".join(TEST_RECORDS))
    print("Excluded (paced):", ", ".join(PACED_RECORDS))

    print("\n========== AAMI CLASS DISTRIBUTION ==========")
    print(distribution.to_string())

    print(
        "\nQ beats and paced records are kept in the file "
        "with split = 'excluded'.\n"
        "Training and evaluation use only N, S, V and F."
    )

    print("\n========== OUTPUT FILES ==========")
    print("Dataset:", OUTPUT_NPZ)
    print("Metadata:", OUTPUT_METADATA)
    print("Class distribution:", OUTPUT_DISTRIBUTION)
    print("Records:", OUTPUT_RECORD_TABLE)

    print("\nInter-patient split completed.")


if __name__ == "__main__":
    main()
