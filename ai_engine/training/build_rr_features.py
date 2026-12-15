
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from wfdb import processing


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "mitdb"

PROCESSED_DIR = BASE_DIR / "data" / "processed"

TABLE_DIR = BASE_DIR / "research" / "tables"

# V5a uses the de Chazal DS1 / DS2 inter-patient split.
# Build it first with:
#   python ai_engine/preprocessing/build_inter_patient_split.py
SOURCE_NPZ = PROCESSED_DIR / "mitbih_beats_ds1_ds2.npz"

SOURCE_METADATA = TABLE_DIR / "mitbih_beat_metadata_ds1_ds2.csv"

OUTPUT_NPZ = PROCESSED_DIR / "mitbih_beats_v5a.npz"

OUTPUT_METADATA = TABLE_DIR / "mitbih_rr_features.csv"


# ============================================================
# 2. CONFIGURATION
# ============================================================

MATCH_TOLERANCE_MS = 100

LOCAL_RR_WINDOW = 10

FEATURE_NAMES = [
    "pre_rr",
    "post_rr",
    "local_avg_rr",
    "pre_rr_ratio",
    "post_rr_ratio",
]


# ============================================================
# 3. LOAD ECG RECORD USING ORIGINAL LEAD
# ============================================================

def load_record_with_lead(record_name, expected_lead):

    record_path = DATA_DIR / str(record_name)

    if not record_path.with_suffix(".hea").exists():
        raise FileNotFoundError(
            f"Header not found: {record_path.with_suffix('.hea')}"
        )

    record = wfdb.rdrecord(str(record_path))

    if record.p_signal is None:
        raise ValueError(
            f"ECG signal is empty: record {record_name}"
        )

    if not np.isfinite(record.p_signal).all():
        raise ValueError(
            f"ECG contains NaN or infinity: record {record_name}"
        )

    channel_names = [
        name.upper().strip()
        for name in record.sig_name
    ]

    target_lead = str(expected_lead).upper().strip()

    if target_lead not in channel_names:
        raise ValueError(
            f"Lead mismatch for record {record_name}. "
            f"Expected: {expected_lead}; "
            f"Available: {record.sig_name}"
        )

    channel_index = channel_names.index(target_lead)

    ecg = record.p_signal[:, channel_index].astype(
        np.float32
    )

    selected_lead = record.sig_name[channel_index]

    return ecg, float(record.fs), selected_lead


# ============================================================
# 4. DETECT COMPLETE R-PEAK SEQUENCE
# ============================================================

def detect_r_peaks(ecg, fs):

    detected = processing.xqrs_detect(
        sig=ecg,
        fs=fs,
        verbose=False
    )

    detected = np.asarray(
        detected,
        dtype=np.int64
    )

    detected.sort()

    if len(detected) < 2:
        raise ValueError(
            "Insufficient R-peaks detected."
        )

    if np.any(np.diff(detected) <= 0):
        raise ValueError(
            "Invalid or duplicate R-peak positions detected."
        )

    return detected


# ============================================================
# 5. MATCH STORED R-PEAK WITH DETECTED PEAK
# ============================================================

def find_peak_index(
    detected,
    target_sample,
    tolerance
):

    position = int(
        np.searchsorted(
            detected,
            target_sample
        )
    )

    candidates = []

    if position < len(detected):
        candidates.append(position)

    if position > 0:
        candidates.append(position - 1)

    if not candidates:
        return None

    best_index = min(
        candidates,
        key=lambda index: abs(
            int(detected[index]) - int(target_sample)
        )
    )

    difference = abs(
        int(detected[best_index]) - int(target_sample)
    )

    if difference > tolerance:
        return None

    return best_index


# ============================================================
# 6. EXTRACT FIVE RR FEATURES
# ============================================================

def extract_rr_for_peak(
    detected,
    peak_index,
    fs
):

    result = {
        "pre_rr": np.nan,
        "post_rr": np.nan,
        "local_avg_rr": np.nan,
        "pre_rr_ratio": np.nan,
        "post_rr_ratio": np.nan,
    }

    # --------------------------------------------------------
    # A. PRE-RR
    # --------------------------------------------------------

    if peak_index >= 1:

        pre_samples = (
            detected[peak_index]
            - detected[peak_index - 1]
        )

        result["pre_rr"] = (
            float(pre_samples)
            / fs
            * 1000.0
        )

    # --------------------------------------------------------
    # B. POST-RR
    # --------------------------------------------------------

    if peak_index < len(detected) - 1:

        post_samples = (
            detected[peak_index + 1]
            - detected[peak_index]
        )

        result["post_rr"] = (
            float(post_samples)
            / fs
            * 1000.0
        )

    # --------------------------------------------------------
    # C. LOCAL AVERAGE RR
    #
    # Average up to 10 RR intervals BEFORE the current
    # pre_rr interval.
    #
    # Current pre_rr is excluded from the baseline.
    # --------------------------------------------------------

    start = max(
        0,
        peak_index - LOCAL_RR_WINDOW - 1
    )

    previous_intervals = np.diff(
        detected[start:peak_index]
    )

    if len(previous_intervals) > 0:

        result["local_avg_rr"] = (
            float(np.mean(previous_intervals))
            / fs
            * 1000.0
        )

    # --------------------------------------------------------
    # D. PRE-RR RATIO
    # --------------------------------------------------------

    if (
        np.isfinite(result["pre_rr"])
        and np.isfinite(result["local_avg_rr"])
        and result["local_avg_rr"] > 0
    ):

        result["pre_rr_ratio"] = (
            result["pre_rr"]
            / result["local_avg_rr"]
        )

    # --------------------------------------------------------
    # E. POST-RR RATIO
    # --------------------------------------------------------

    if (
        np.isfinite(result["post_rr"])
        and np.isfinite(result["pre_rr"])
        and result["pre_rr"] > 0
    ):

        result["post_rr_ratio"] = (
            result["post_rr"]
            / result["pre_rr"]
        )

    return result


# ============================================================
# 7. VERIFY ORIGINAL DATASET
# ============================================================

def load_and_verify_dataset():

    if not SOURCE_NPZ.exists():
        raise FileNotFoundError(
            f"Dataset not found: {SOURCE_NPZ}"
        )

    if not SOURCE_METADATA.exists():
        raise FileNotFoundError(
            f"Metadata not found: {SOURCE_METADATA}"
        )

    dataset = np.load(
        SOURCE_NPZ,
        allow_pickle=False
    )

    required_keys = [
        "X",
        "y",
        "split",
    ]

    missing_keys = [
        key
        for key in required_keys
        if key not in dataset.files
    ]

    if missing_keys:
        raise ValueError(
            f"Missing NPZ fields: {missing_keys}"
        )

    X = dataset["X"]
    y = dataset["y"]
    split = dataset["split"]

    metadata = pd.read_csv(
        SOURCE_METADATA
    )

    if len(X) != len(metadata):
        raise ValueError(
            f"X/metadata length mismatch: "
            f"{len(X)} vs {len(metadata)}"
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "ECG dataset contains NaN or infinity."
        )

    if not np.array_equal(
        y,
        metadata["aami_label"].to_numpy(dtype="<U1")
    ):
        raise ValueError(
            "Label order mismatch."
        )

    if not np.array_equal(
        split,
        metadata["split"].to_numpy(dtype="<U10")
    ):
        raise ValueError(
            "Split order mismatch."
        )

    required_columns = [
        "record",
        "lead",
        "sampling_rate",
        "r_peak_sample",
        "aami_label",
        "split",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in metadata.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing metadata columns: {missing_columns}"
        )

    if metadata[required_columns].isnull().any().any():
        raise ValueError(
            "Required metadata contains missing values."
        )

    if metadata["record"].astype(str).nunique() != 48:
        print(
            "WARNING: Expected 48 records, found:",
            metadata["record"].nunique()
        )

    print("\nOriginal dataset verification: PASSED")

    print("Waveforms:", X.shape)

    print("Labels:", y.shape)

    print("Splits:", split.shape)

    print("Metadata:", len(metadata))

    print("Records:", metadata["record"].nunique())

    print(
        "Patient groups:",
        metadata["patient_group"].nunique()
        if "patient_group" in metadata.columns
        else "Not available"
    )

    return X, y, split, metadata


# ============================================================
# 8. BUILD RR FEATURES
# ============================================================

def build_rr_features(metadata):

    rr_features = np.full(
        (len(metadata), len(FEATURE_NAMES)),
        np.nan,
        dtype=np.float32
    )

    matched_count = 0

    unmatched_count = 0

    record_reports = []

    grouped = metadata.groupby(
        "record",
        sort=False
    )

    for record_name, row_indexes in grouped.groups.items():

        row_indexes = np.asarray(
            list(row_indexes),
            dtype=np.int64
        )

        record_rows = metadata.loc[
            row_indexes
        ]

        leads = (
            record_rows["lead"]
            .astype(str)
            .unique()
        )

        sampling_rates = (
            record_rows["sampling_rate"]
            .astype(float)
            .unique()
        )

        if len(leads) != 1:
            raise ValueError(
                f"Multiple leads found in record {record_name}: "
                f"{leads}"
            )

        if len(sampling_rates) != 1:
            raise ValueError(
                f"Multiple sampling rates in record {record_name}"
            )

        expected_lead = leads[0]

        ecg, fs, actual_lead = load_record_with_lead(
            record_name,
            expected_lead
        )

        if not np.isclose(
            fs,
            sampling_rates[0]
        ):
            raise ValueError(
                f"Sampling rate mismatch in record {record_name}"
            )

        detected = detect_r_peaks(
            ecg,
            fs
        )

        tolerance = int(
            MATCH_TOLERANCE_MS * fs / 1000
        )

        record_matched = 0

        record_unmatched = 0

        for row_index in row_indexes:

            target_sample = int(
                metadata.at[
                    row_index,
                    "r_peak_sample"
                ]
            )

            peak_index = find_peak_index(
                detected,
                target_sample,
                tolerance
            )

            if peak_index is None:

                record_unmatched += 1

                continue

            features = extract_rr_for_peak(
                detected,
                peak_index,
                fs
            )

            rr_features[row_index] = np.asarray(
                [
                    features[name]
                    for name in FEATURE_NAMES
                ],
                dtype=np.float32
            )

            record_matched += 1

        matched_count += record_matched

        unmatched_count += record_unmatched

        record_reports.append({
            "record": str(record_name),
            "lead": actual_lead,
            "detected_peaks": len(detected),
            "matched_beats": record_matched,
            "unmatched_beats": record_unmatched,
        })

        print(
            f"Record {record_name}: "
            f"lead={actual_lead}, "
            f"detected={len(detected)}, "
            f"matched={record_matched}, "
            f"unmatched={record_unmatched}"
        )

    return (
        rr_features,
        matched_count,
        unmatched_count,
        pd.DataFrame(record_reports)
    )


# ============================================================
# 9. SAVE V5a DATASET
# ============================================================

def save_v5a_dataset(
    X,
    y,
    split,
    metadata,
    rr_features
):

    output_metadata = metadata.copy()

    for index, feature_name in enumerate(FEATURE_NAMES):

        output_metadata[feature_name] = (
            rr_features[:, index]
        )

    # Save a new NPZ file.
    # The source dataset remains unchanged.

    np.savez_compressed(
        OUTPUT_NPZ,

        X=X,

        y=y,

        split=split,

        rr_features=rr_features,

        rr_feature_names=np.asarray(
            FEATURE_NAMES,
            dtype="<U20"
        ),

        # Record ids and R-peak positions so that
        # predictions can be traced back to the ECG.
        records=metadata["record"].astype(str).to_numpy(
            dtype="<U3"
        ),

        r_peak_samples=metadata["r_peak_sample"].to_numpy(
            dtype=np.int64
        ),
    )

    output_metadata.to_csv(
        OUTPUT_METADATA,
        index=False
    )

    return output_metadata


# ============================================================
# 10. REPORT
# ============================================================

def print_report(
    metadata,
    rr_features,
    matched_count,
    unmatched_count,
    record_reports
):

    print("\n" + "=" * 60)

    print("CNN V5a RR FEATURE EXTRACTION REPORT")

    print("=" * 60)

    print("Total beats:", len(metadata))

    print("Matched beats:", matched_count)

    print("Unmatched beats:", unmatched_count)

    if matched_count + unmatched_count != len(metadata):
        raise RuntimeError(
            "RR alignment count verification failed."
        )

    print("\nLead distribution:")

    print(
        metadata["lead"].value_counts().to_string()
    )

    print("\nRecord-level report:")

    print(
        record_reports.to_string(index=False)
    )

    rr_df = pd.DataFrame(
        rr_features,
        columns=FEATURE_NAMES
    )

    print("\nMissing values per feature:")

    print(
        rr_df.isna().sum().to_string()
    )

    print("\nMissing percentage:")

    print(
        (
            rr_df.isna().mean() * 100
        ).round(4).to_string()
    )

    print("\nFeature summary:")

    print(
        rr_df.describe().round(3).to_string()
    )

    print("\nSplit-wise feature availability:")

    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        mask = (
            metadata["split"].to_numpy()
            == split_name
        )

        subset = rr_df.loc[mask]

        print(f"\n{split_name.upper()}")

        print(
            "Samples:",
            len(subset)
        )

        print(
            "Complete RR feature rows:",
            int(subset.notna().all(axis=1).sum())
        )

    print("\nOutput files:")

    print(OUTPUT_NPZ)

    print(OUTPUT_METADATA)

    print("\nRR extraction completed successfully.")


# ============================================================
# 11. MAIN
# ============================================================

def main():

    print("=" * 60)

    print("CNN V5a - RR FEATURE EXTRACTION")

    print("=" * 60)

    # Step 1: Verify original data.
    X, y, split, metadata = (
        load_and_verify_dataset()
    )

    # Step 2: Build RR features.
    (
        rr_features,
        matched_count,
        unmatched_count,
        record_reports
    ) = build_rr_features(
        metadata
    )

    # Step 3: Verify feature matrix.
    if rr_features.shape != (
        len(X),
        len(FEATURE_NAMES)
    ):
        raise RuntimeError(
            "RR feature matrix shape mismatch."
        )

    # Step 4: Save separate V5a files.
    output_metadata = save_v5a_dataset(
        X,
        y,
        split,
        metadata,
        rr_features
    )

    # Step 5: Verify saved output.
    saved = np.load(
        OUTPUT_NPZ,
        allow_pickle=False
    )

    if not np.array_equal(
        saved["y"],
        y
    ):
        raise RuntimeError(
            "Saved labels do not match original labels."
        )

    if not np.array_equal(
        saved["split"],
        split
    ):
        raise RuntimeError(
            "Saved splits do not match original splits."
        )

    if not np.allclose(
        saved["rr_features"],
        rr_features,
        equal_nan=True
    ):
        raise RuntimeError(
            "Saved RR features do not match generated features."
        )

    if len(output_metadata) != len(X):
        raise RuntimeError(
            "Saved metadata row count mismatch."
        )

    # Step 6: Final report.
    print_report(
        metadata,
        rr_features,
        matched_count,
        unmatched_count,
        record_reports
    )


if __name__ == "__main__":

    main()
