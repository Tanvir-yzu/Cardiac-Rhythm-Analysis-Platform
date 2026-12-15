
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "mitdb"
INPUT_NPZ = BASE_DIR / "data" / "processed" / "mitbih_beats.npz"
METADATA_FILE = BASE_DIR / "research" / "tables" / "mitbih_beat_metadata.csv"

OUTPUT_NPZ = BASE_DIR / "data" / "processed" / "mitbih_beats_v5a_annotation.npz"
OUTPUT_CSV = BASE_DIR / "research" / "tables" / "mitbih_annotation_rr_features.csv"

# MIT-BIH beat annotation symbols.
BEAT_SYMBOLS = {
    "N", "L", "R", "e", "j",
    "A", "a", "J", "S",
    "V", "E", "F", "/", "f", "Q",
}

MIN_RR_SECONDS = 0.2
MAX_RR_SECONDS = 5.0
LOCAL_BEATS = 10

FEATURE_NAMES = [
    "log_pre_rr",
    "log_post_rr",
    "log_local_median_rr",
    "pre_rr_ratio",
    "post_rr_ratio",
    "rr_valid",
]


def load_reference_beats(record_name):
    record_path = DATA_DIR / str(record_name)
    annotation = wfdb.rdann(str(record_path), "atr")

    samples = []
    symbols = []

    for sample, symbol in zip(
        annotation.sample,
        annotation.symbol,
    ):
        if symbol in BEAT_SYMBOLS:
            samples.append(int(sample))
            symbols.append(symbol)

    samples = np.asarray(samples, dtype=np.int64)

    if len(samples) < 3:
        raise ValueError(
            f"Not enough reference beats in record {record_name}"
        )

    return samples, symbols


def safe_log(value):
    clipped = np.clip(
        value,
        MIN_RR_SECONDS,
        MAX_RR_SECONDS,
    )
    return np.log(clipped)


def calculate_record_features(samples, fs):
    """
    Calculate annotation-based RR features.

    For beat i:
      pre_rr  = interval before beat i
      post_rr = interval after beat i
      local   = median of up to 10 previous RR intervals
    """

    rr_seconds = np.diff(samples).astype(np.float64) / fs

    features = np.full(
        (len(samples), len(FEATURE_NAMES)),
        np.nan,
        dtype=np.float32,
    )

    raw_pre = np.full(len(samples), np.nan)
    raw_post = np.full(len(samples), np.nan)
    raw_local = np.full(len(samples), np.nan)

    for i in range(1, len(samples) - 1):
        pre_rr = rr_seconds[i - 1]
        post_rr = rr_seconds[i]

        local_start = max(0, i - LOCAL_BEATS)
        previous_intervals = rr_seconds[local_start:i]

        if len(previous_intervals) == 0:
            continue

        local_median = float(np.median(previous_intervals))

        raw_pre[i] = pre_rr * 1000
        raw_post[i] = post_rr * 1000
        raw_local[i] = local_median * 1000

        valid = (
            MIN_RR_SECONDS <= pre_rr <= MAX_RR_SECONDS
            and MIN_RR_SECONDS <= post_rr <= MAX_RR_SECONDS
            and MIN_RR_SECONDS <= local_median <= MAX_RR_SECONDS
        )

        pre_clipped = np.clip(
            pre_rr,
            MIN_RR_SECONDS,
            MAX_RR_SECONDS,
        )

        post_clipped = np.clip(
            post_rr,
            MIN_RR_SECONDS,
            MAX_RR_SECONDS,
        )

        local_clipped = np.clip(
            local_median,
            MIN_RR_SECONDS,
            MAX_RR_SECONDS,
        )

        pre_ratio = pre_clipped / local_clipped
        post_ratio = post_clipped / pre_clipped

        # Keep ratio values bounded.
        pre_ratio = np.clip(pre_ratio, 0.2, 5.0)
        post_ratio = np.clip(post_ratio, 0.2, 5.0)

        features[i] = [
            safe_log(pre_rr),
            safe_log(post_rr),
            safe_log(local_median),
            pre_ratio,
            post_ratio,
            float(valid),
        ]

    return features, raw_pre, raw_post, raw_local


def main():
    print("Loading original dataset...")

    data = np.load(INPUT_NPZ)

    X = data["X"]
    y = data["y"]
    split = data["split"]

    metadata = pd.read_csv(METADATA_FILE)

    if len(X) != len(metadata):
        raise ValueError("X and metadata lengths do not match.")

    if not np.array_equal(y, metadata["aami_label"].values):
        raise ValueError("Label alignment check failed.")

    if not np.array_equal(split, metadata["split"].values):
        raise ValueError("Split alignment check failed.")

    print(f"Total beats: {len(X):,}")

    all_features = np.full(
        (len(metadata), len(FEATURE_NAMES)),
        np.nan,
        dtype=np.float32,
    )

    raw_pre = np.full(len(metadata), np.nan)
    raw_post = np.full(len(metadata), np.nan)
    raw_local = np.full(len(metadata), np.nan)

    matched_count = 0

    for record_name, group in metadata.groupby(
        "record",
        sort=False,
    ):
        record_name = str(record_name)

        print(f"Processing record {record_name}...")

        reference_samples, reference_symbols = (
            load_reference_beats(record_name)
        )

        record_fs_values = group["sampling_rate"].unique()

        if len(record_fs_values) != 1:
            raise ValueError(
                f"Inconsistent sampling rates: {record_name}"
            )

        fs = float(record_fs_values[0])

        features, pre, post, local = calculate_record_features(
            reference_samples,
            fs,
        )

        sample_to_index = {
            int(sample): i
            for i, sample in enumerate(reference_samples)
        }

        for row_index, row in group.iterrows():
            annotation_sample = int(row["annotation_sample"])

            reference_index = sample_to_index.get(
                annotation_sample
            )

            if reference_index is None:
                raise ValueError(
                    f"Annotation sample not found: "
                    f"record={record_name}, "
                    f"sample={annotation_sample}"
                )

            reference_symbol = reference_symbols[reference_index]

            if reference_symbol != row["annotation_symbol"]:
                raise ValueError(
                    f"Annotation symbol mismatch: "
                    f"record={record_name}, "
                    f"sample={annotation_sample}"
                )

            all_features[row_index] = features[reference_index]

            raw_pre[row_index] = pre[reference_index]
            raw_post[row_index] = post[reference_index]
            raw_local[row_index] = local[reference_index]

            matched_count += 1

    # Add feature information to a separate metadata copy.
    output_metadata = metadata.copy()

    for i, name in enumerate(FEATURE_NAMES):
        output_metadata[name] = all_features[:, i]

    output_metadata["pre_rr_ms"] = raw_pre
    output_metadata["post_rr_ms"] = raw_post
    output_metadata["local_median_rr_ms"] = raw_local

    output_metadata.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    np.savez_compressed(
        OUTPUT_NPZ,
        X=X,
        rr_features=all_features,
        y=y,
        split=split,
        feature_names=np.asarray(FEATURE_NAMES),
    )

    print("\n========== SUMMARY ==========")
    print(f"Total beats: {len(metadata):,}")
    print(f"Matched annotations: {matched_count:,}")

    valid_count = np.sum(
        np.isfinite(all_features[:, 0])
        & (all_features[:, 5] == 1)
    )

    print(f"Valid RR feature rows: {valid_count:,}")

    print("\nRR validity by split:")
    print(
        output_metadata.groupby("split")["rr_valid"]
        .agg(["count", "mean"])
    )

    print("\nSaved:")
    print(OUTPUT_NPZ)
    print(OUTPUT_CSV)


if __name__ == "__main__":
    main()
