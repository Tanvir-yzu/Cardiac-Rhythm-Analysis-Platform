
from pathlib import Path
import traceback

import wfdb
from wfdb import processing

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "mitdb"

PROCESSED_DIR = BASE_DIR / "data" / "processed"

TABLE_DIR = BASE_DIR / "research" / "tables"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CONFIGURATION
# ============================================================

BEFORE_R = 180
AFTER_R = 180

WINDOW_SIZE = BEFORE_R + AFTER_R

MATCH_TOLERANCE_MS = 100

RANDOM_STATE = 42

AAMI_CLASSES = ["N", "S", "V", "F", "Q"]

PREFERRED_LEADS = ["MLII", "II", "ECG"]


# MIT-BIH annotation symbol -> AAMI class

AAMI_MAPPING = {

    # N: Normal and bundle branch beats
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",

    # S: Supraventricular ectopic beats
    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",

    # V: Ventricular ectopic beats
    "V": "V",
    "E": "V",

    # F: Fusion beats
    "F": "F",

    # Q: Paced and unclassifiable beats
    "/": "Q",
    "f": "Q",
    "Q": "Q",
}


# ============================================================
# 3. GET LOCAL RECORD NAMES
# ============================================================

def get_local_record_names():

    print("\nChecking local MIT-BIH dataset...")

    if not DATA_DIR.exists():

        raise FileNotFoundError(
            f"MIT-BIH folder not found: {DATA_DIR}"
        )

    record_names = []

    for header_file in DATA_DIR.glob("*.hea"):

        record_name = header_file.stem

        signal_file = DATA_DIR / f"{record_name}.dat"

        annotation_file = DATA_DIR / f"{record_name}.atr"

        if (
            signal_file.exists()
            and annotation_file.exists()
        ):

            record_names.append(record_name)

    # Numeric sorting
    record_names.sort(
        key=lambda name: int(name)
    )

    if not record_names:

        raise RuntimeError(
            "No complete MIT-BIH records found. "
            "Each record needs .hea, .dat and .atr files."
        )

    print(
        f"Local MIT-BIH records found: {len(record_names)}"
    )

    return record_names


# ============================================================
# 4. PATIENT GROUP
# ============================================================

def get_patient_group(record_name):

    # Records 201 and 202 belong to the same subject.
    if record_name in {"201", "202"}:

        return "patient_201_202"

    return f"patient_{record_name}"


# ============================================================
# 5. LOAD ECG RECORD
# ============================================================

def load_record(record_name):

    record_path = DATA_DIR / record_name

    header_path = record_path.with_suffix(".hea")

    signal_path = record_path.with_suffix(".dat")

    annotation_path = record_path.with_suffix(".atr")

    if not header_path.exists():

        raise FileNotFoundError(
            f"Header missing: {header_path}"
        )

    if not signal_path.exists():

        raise FileNotFoundError(
            f"Signal missing: {signal_path}"
        )

    if not annotation_path.exists():

        raise FileNotFoundError(
            f"Annotation missing: {annotation_path}"
        )

    # Read local files only.
    record = wfdb.rdrecord(str(record_path))

    annotation = wfdb.rdann(
        str(record_path),
        extension="atr"
    )

    if record.p_signal is None:

        raise ValueError(
            "ECG signal is empty."
        )

    ecg_data = record.p_signal

    if not np.isfinite(ecg_data).all():

        raise ValueError(
            "ECG signal contains NaN or infinity."
        )

    fs = float(record.fs)

    # Select ECG lead.
    channel_names = [
        name.upper().strip()
        for name in record.sig_name
    ]

    channel_index = 0

    for lead in PREFERRED_LEADS:

        if lead in channel_names:

            channel_index = channel_names.index(lead)
            break

    ecg = ecg_data[:, channel_index].astype(
        np.float32
    )

    selected_lead = record.sig_name[channel_index]

    return ecg, fs, annotation, selected_lead


# ============================================================
# 6. GET AAMI REFERENCE BEATS
# ============================================================

def get_labeled_reference_beats(annotation):

    positions = []

    symbols = []

    labels = []

    for sample, symbol in zip(
        annotation.sample,
        annotation.symbol
    ):

        if symbol not in AAMI_MAPPING:

            continue

        positions.append(int(sample))

        symbols.append(symbol)

        labels.append(
            AAMI_MAPPING[symbol]
        )

    return (
        np.asarray(positions, dtype=np.int64),
        np.asarray(symbols, dtype="<U2"),
        np.asarray(labels, dtype="<U1")
    )


# ============================================================
# 7. XQRS R-PEAK DETECTION
# ============================================================

def detect_r_peaks(ecg, fs):

    detected = processing.xqrs_detect(
        sig=ecg,
        fs=fs,
        verbose=False
    )

    return np.sort(
        np.asarray(detected, dtype=np.int64)
    )


# ============================================================
# 8. ONE-TO-ONE PEAK MATCHING
# ============================================================

def match_detected_to_reference(
    detected,
    reference,
    tolerance
):

    detected = np.asarray(
        detected,
        dtype=np.int64
    )

    reference = np.asarray(
        reference,
        dtype=np.int64
    )

    pairs = []

    i = 0
    j = 0

    while (
        i < len(detected)
        and j < len(reference)
    ):

        difference = int(
            detected[i] - reference[j]
        )

        if abs(difference) <= tolerance:

            pairs.append((i, j))

            i += 1
            j += 1

        elif difference < -tolerance:

            i += 1

        else:

            j += 1

    return pairs


# ============================================================
# 9. SEGMENT ONE RECORD
# ============================================================

def segment_record(record_name):

    ecg, fs, annotation, selected_lead = load_record(
        record_name
    )

    reference, symbols, labels = (
        get_labeled_reference_beats(annotation)
    )

    detected = detect_r_peaks(
        ecg,
        fs
    )

    tolerance = int(
        MATCH_TOLERANCE_MS * fs / 1000
    )

    matched_pairs = match_detected_to_reference(
        detected,
        reference,
        tolerance
    )

    beats = []

    metadata = []

    patient_group = get_patient_group(
        record_name
    )

    skipped_boundary = 0

    for detected_index, reference_index in matched_pairs:

        r_peak = int(
            detected[detected_index]
        )

        annotation_sample = int(
            reference[reference_index]
        )

        symbol = str(
            symbols[reference_index]
        )

        label = str(
            labels[reference_index]
        )

        start = r_peak - BEFORE_R

        end = r_peak + AFTER_R

        # Exclude incomplete windows.
        if start < 0 or end > len(ecg):

            skipped_boundary += 1
            continue

        beat = ecg[start:end]

        if len(beat) != WINDOW_SIZE:

            continue

        beats.append(beat)

        metadata.append({

            "record": record_name,

            "patient_group": patient_group,

            "sampling_rate": fs,

            "lead": selected_lead,

            "r_peak_sample": r_peak,

            "annotation_sample": annotation_sample,

            "start_sample": start,

            "end_sample": end,

            "annotation_symbol": symbol,

            "aami_label": label,

        })

    if not beats:

        raise ValueError(
            "No valid ECG beat segments generated."
        )

    return (
        np.asarray(beats, dtype=np.float32),
        metadata,
        len(detected),
        len(reference),
        skipped_boundary
    )


# ============================================================
# 10. PATIENT-WISE DATA SPLIT
# ============================================================

def create_patient_wise_split(metadata_df):

    groups = metadata_df[
        "patient_group"
    ].values

    indexes = np.arange(
        len(metadata_df)
    )

    # Reserve 15% of patients for test.
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=RANDOM_STATE
    )

    train_val_idx, test_idx = next(
        first_split.split(
            indexes,
            groups=groups
        )
    )

    # Reserve approximately 15% overall for validation.
    validation_fraction = 0.15 / 0.85

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_fraction,
        random_state=RANDOM_STATE
    )

    train_relative_idx, val_relative_idx = next(
        second_split.split(
            train_val_idx,
            groups=groups[train_val_idx]
        )
    )

    train_idx = train_val_idx[
        train_relative_idx
    ]

    val_idx = train_val_idx[
        val_relative_idx
    ]

    split = np.full(
        len(metadata_df),
        "train",
        dtype="<U10"
    )

    split[val_idx] = "validation"

    split[test_idx] = "test"

    return split


# ============================================================
# 11. CLASS DISTRIBUTION
# ============================================================

def print_class_distribution(metadata_df):

    print(
        "\n========== AAMI CLASS DISTRIBUTION =========="
    )

    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        subset = metadata_df[
            metadata_df["split"] == split_name
        ]

        print(
            f"\n{split_name.upper()}"
        )

        counts = (
            subset["aami_label"]
            .value_counts()
            .reindex(
                AAMI_CLASSES,
                fill_value=0
            )
        )

        for label, count in counts.items():

            print(
                f"Class {label}: {count}"
            )

        print(
            "Total:",
            len(subset)
        )


# ============================================================
# 12. VERIFY PATIENT SPLIT
# ============================================================

def verify_patient_split(metadata_df):

    patient_sets = {}

    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        patient_sets[split_name] = set(
            metadata_df.loc[
                metadata_df["split"] == split_name,
                "patient_group"
            ]
        )

    train_val_overlap = (
        patient_sets["train"]
        & patient_sets["validation"]
    )

    train_test_overlap = (
        patient_sets["train"]
        & patient_sets["test"]
    )

    val_test_overlap = (
        patient_sets["validation"]
        & patient_sets["test"]
    )

    if (
        train_val_overlap
        or train_test_overlap
        or val_test_overlap
    ):

        raise RuntimeError(
            "Patient leakage detected between data splits."
        )

    print(
        "\nPatient-wise split verification: PASSED"
    )


# ============================================================
# 13. MAIN
# ============================================================

def main():

    print("=" * 60)

    print(
        "MIT-BIH ECG BEAT SEGMENTATION"
    )

    print("=" * 60)

    # Offline local record discovery.
    records = get_local_record_names()

    all_beats = []

    all_metadata = []

    failures = []

    total_detected = 0

    total_reference = 0

    total_boundary_skipped = 0

    for index, record_name in enumerate(
        records,
        start=1
    ):

        print(
            f"\n[{index}/{len(records)}] "
            f"Processing record {record_name}..."
        )

        try:

            (
                beats,
                metadata,
                detected_count,
                reference_count,
                skipped
            ) = segment_record(record_name)

            all_beats.append(beats)

            all_metadata.extend(metadata)

            total_detected += detected_count

            total_reference += reference_count

            total_boundary_skipped += skipped

            print(
                "Selected beats:",
                len(beats)
            )

            print(
                "Detected peaks:",
                detected_count
            )

            print(
                "Reference beats:",
                reference_count
            )

            print(
                "Boundary windows skipped:",
                skipped
            )

        except Exception as error:

            print(
                "FAILED:",
                error
            )

            failures.append({

                "record": record_name,

                "error": str(error)

            })

            traceback.print_exc()

    if not all_beats:

        raise RuntimeError(
            "No ECG beats were generated."
        )

    # Combine all beat arrays.
    X = np.concatenate(
        all_beats,
        axis=0
    ).astype(np.float32)

    metadata_df = pd.DataFrame(
        all_metadata
    )

    if len(X) != len(metadata_df):

        raise RuntimeError(
            "Beat array and metadata size mismatch."
        )

    # Patient-wise train / validation / test.
    metadata_df["split"] = (
        create_patient_wise_split(
            metadata_df
        )
    )

    verify_patient_split(
        metadata_df
    )

    y = metadata_df[
        "aami_label"
    ].to_numpy(dtype="<U1")

    split = metadata_df[
        "split"
    ].to_numpy(dtype="<U10")

    # ========================================================
    # SAVE NPZ DATASET
    # ========================================================

    dataset_file = (
        PROCESSED_DIR / "mitbih_beats.npz"
    )

    np.savez_compressed(

        dataset_file,

        X=X,

        y=y,

        split=split,

        records=metadata_df[
            "record"
        ].to_numpy(dtype="<U3"),

        patient_groups=metadata_df[
            "patient_group"
        ].to_numpy(dtype="<U20"),

        sampling_rates=metadata_df[
            "sampling_rate"
        ].to_numpy(dtype=np.float32),

    )

    # ========================================================
    # SAVE METADATA
    # ========================================================

    metadata_file = (
        TABLE_DIR / "mitbih_beat_metadata.csv"
    )

    metadata_df.to_csv(
        metadata_file,
        index=False
    )

    # ========================================================
    # SAVE CLASS DISTRIBUTION
    # ========================================================

    distribution = (

        metadata_df

        .groupby([
            "split",
            "aami_label"
        ])

        .size()

        .unstack(fill_value=0)

        .reindex(
            columns=AAMI_CLASSES,
            fill_value=0
        )
    )

    distribution_file = (
        TABLE_DIR / "mitbih_class_distribution.csv"
    )

    distribution.to_csv(
        distribution_file
    )

    # ========================================================
    # SAVE FAILURES
    # ========================================================

    failures_file = (
        TABLE_DIR / "mitbih_segmentation_failures.csv"
    )

    pd.DataFrame(failures).to_csv(
        failures_file,
        index=False
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "FINAL ECG BEAT SEGMENTATION REPORT"
    )

    print("=" * 60)

    print(
        "Total records:",
        len(records)
    )

    print(
        "Successfully evaluated:",
        len(records) - len(failures)
    )

    print(
        "Failed records:",
        len(failures)
    )

    print(
        "Detected R-peaks:",
        total_detected
    )

    print(
        "Reference beats:",
        total_reference
    )

    print(
        "Valid ECG beats:",
        len(X)
    )

    print(
        "Window size:",
        WINDOW_SIZE
    )

    print(
        "Samples before R-peak:",
        BEFORE_R
    )

    print(
        "Samples after R-peak:",
        AFTER_R
    )

    print(
        "Boundary windows skipped:",
        total_boundary_skipped
    )

    print(
        "Dataset shape:",
        X.shape
    )

    print(
        "\n========== DATA SPLIT =========="
    )

    print(
        metadata_df[
            "split"
        ].value_counts().to_string()
    )

    print_class_distribution(
        metadata_df
    )

    print(
        "\n========== OUTPUT FILES =========="
    )

    print(
        "Dataset:",
        dataset_file
    )

    print(
        "Metadata:",
        metadata_file
    )

    print(
        "Class distribution:",
        distribution_file
    )

    print(
        "Failures:",
        failures_file
    )

    print(
        "\nBeat segmentation completed."
    )


if __name__ == "__main__":

    main()
