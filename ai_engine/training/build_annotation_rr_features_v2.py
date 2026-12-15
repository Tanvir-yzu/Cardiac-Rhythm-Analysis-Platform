
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "mitdb"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
TABLE_DIR = BASE_DIR / "research" / "tables"

INPUT_NPZ = PROCESSED_DIR / "mitbih_beats.npz"
METADATA_CSV = TABLE_DIR / "mitbih_beat_metadata.csv"

OUTPUT_NPZ = (
    PROCESSED_DIR / "mitbih_beats_v5a_annotation_v2.npz"
)

OUTPUT_CSV = (
    TABLE_DIR / "mitbih_annotation_rr_features_v2.csv"
)

FS_DEFAULT = 360

BEFORE_R = 180
AFTER_R = 180

MIN_RR_MS = 200.0
MAX_RR_MS = 6000.0

LOCAL_HISTORY = 10

BEAT_SYMBOLS = {
    "N", "L", "R", "e", "j",
    "A", "a", "J", "S",
    "V", "E", "F", "/", "f", "Q"
}

# Manually reviewed morphology exclusion.
# This does not remove the beat from the dataset.
MANUAL_MORPHOLOGY_EXCLUSIONS = {
    ("207", 101423):
        "Waveform artifact near VFL episode termination"
}


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def normalize_record(value):

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value


def safe_log(value):

    if not np.isfinite(value) or value <= 0:
        return np.nan

    return float(np.log(value))


def interval_overlaps(
    start,
    end,
    episode_start,
    episode_end
):

    return (
        start < episode_end
        and end > episode_start
    )


# ============================================================
# LOAD ANNOTATED EPISODES
# ============================================================

def load_episodes(annotation):

    episodes = []
    rhythm_info = []

    open_start = None

    for sample, symbol, aux in zip(
        annotation.sample,
        annotation.symbol,
        annotation.aux_note
    ):

        sample = int(sample)

        aux = (
            aux or ""
        ).strip("\x00").strip()

        if symbol == "[":

            if open_start is not None:
                print(
                    "WARNING: Nested episode start:",
                    sample
                )

            open_start = sample

        elif symbol == "]":

            if open_start is not None:

                if sample > open_start:

                    episodes.append(
                        (open_start, sample)
                    )

            open_start = None

        elif symbol == "+":

            rhythm_info.append({
                "sample": sample,
                "rhythm": aux
            })

    if open_start is not None:

        print(
            "WARNING: Unclosed episode boundary:",
            open_start
        )

    return episodes, rhythm_info


# ============================================================
# EPISODE MASKING
# ============================================================

def interval_is_in_episode(
    left,
    right,
    episodes
):

    for episode_start, episode_end in episodes:

        if interval_overlaps(
            left,
            right,
            episode_start,
            episode_end
        ):

            return True

    return False


def window_is_contaminated(
    center,
    episodes
):

    window_start = center - BEFORE_R
    window_end = center + AFTER_R

    for episode_start, episode_end in episodes:

        if interval_overlaps(
            window_start,
            window_end,
            episode_start,
            episode_end
        ):

            return True

    return False


# ============================================================
# RR FEATURE EXTRACTION
# ============================================================

def get_rr_features(
    beat_samples,
    episodes,
    fs
):

    beat_samples = np.asarray(
        beat_samples,
        dtype=np.int64
    )

    n = len(beat_samples)

    # --------------------------------------------------------
    # Consecutive RR intervals
    # --------------------------------------------------------

    interval_ms = np.full(
        max(n - 1, 0),
        np.nan,
        dtype=np.float32
    )

    interval_episode_mask = np.zeros(
        max(n - 1, 0),
        dtype=np.uint8
    )

    interval_out_of_range = np.zeros(
        max(n - 1, 0),
        dtype=np.uint8
    )

    for i in range(n - 1):

        left = int(beat_samples[i])
        right = int(beat_samples[i + 1])

        # IMPORTANT:
        # Convert seconds to milliseconds.
        rr_ms = (
            (right - left) / fs
        ) * 1000.0

        interval_ms[i] = rr_ms

        episode_mask = interval_is_in_episode(
            left,
            right,
            episodes
        )

        interval_episode_mask[i] = int(
            episode_mask
        )

        out_of_range = (
            rr_ms < MIN_RR_MS
            or rr_ms > MAX_RR_MS
        )

        interval_out_of_range[i] = int(
            out_of_range
        )

    # --------------------------------------------------------
    # Per-beat pre/post RR
    # --------------------------------------------------------

    pre_rr = np.full(
        n,
        np.nan,
        dtype=np.float32
    )

    post_rr = np.full(
        n,
        np.nan,
        dtype=np.float32
    )

    pre_episode_mask = np.zeros(
        n,
        dtype=np.uint8
    )

    post_episode_mask = np.zeros(
        n,
        dtype=np.uint8
    )

    pre_out_of_range = np.zeros(
        n,
        dtype=np.uint8
    )

    post_out_of_range = np.zeros(
        n,
        dtype=np.uint8
    )

    for i in range(n):

        if i > 0:

            pre_rr[i] = interval_ms[i - 1]

            pre_episode_mask[i] = (
                interval_episode_mask[i - 1]
            )

            pre_out_of_range[i] = (
                interval_out_of_range[i - 1]
            )

        if i < n - 1:

            post_rr[i] = interval_ms[i]

            post_episode_mask[i] = (
                interval_episode_mask[i]
            )

            post_out_of_range[i] = (
                interval_out_of_range[i]
            )

    # --------------------------------------------------------
    # Local median RR
    # --------------------------------------------------------

    local_median = np.full(
        n,
        np.nan,
        dtype=np.float32
    )

    for i in range(n):

        history = []

        start = max(
            0,
            i - LOCAL_HISTORY
        )

        for j in range(start, i):

            if (
                interval_episode_mask[j] == 0
                and interval_out_of_range[j] == 0
                and np.isfinite(interval_ms[j])
            ):

                history.append(
                    float(interval_ms[j])
                )

        if history:

            local_median[i] = float(
                np.median(history)
            )

    # --------------------------------------------------------
    # Ratios
    # --------------------------------------------------------

    pre_ratio = np.full(
        n,
        np.nan,
        dtype=np.float32
    )

    post_ratio = np.full(
        n,
        np.nan,
        dtype=np.float32
    )

    for i in range(n):

        if (
            np.isfinite(pre_rr[i])
            and np.isfinite(local_median[i])
            and pre_episode_mask[i] == 0
            and pre_out_of_range[i] == 0
            and local_median[i] > 0
        ):

            pre_ratio[i] = (
                pre_rr[i] / local_median[i]
            )

        if (
            np.isfinite(post_rr[i])
            and np.isfinite(pre_rr[i])
            and post_episode_mask[i] == 0
            and pre_episode_mask[i] == 0
            and post_out_of_range[i] == 0
            and pre_out_of_range[i] == 0
            and pre_rr[i] > 0
        ):

            post_ratio[i] = (
                post_rr[i] / pre_rr[i]
            )

    return {

        "pre_rr_ms": pre_rr,
        "post_rr_ms": post_rr,

        "local_median_rr_ms": local_median,

        "pre_rr_ratio": pre_ratio,
        "post_rr_ratio": post_ratio,

        "pre_episode_mask": pre_episode_mask,
        "post_episode_mask": post_episode_mask,

        "pre_out_of_range": pre_out_of_range,
        "post_out_of_range": post_out_of_range,

    }


# ============================================================
# PROCESS ONE RECORD
# ============================================================

def process_record(
    record_id,
    record_metadata
):

    print(
        f"\nProcessing record {record_id}..."
    )

    record_path = DATA_DIR / record_id

    annotation = wfdb.rdann(
        str(record_path),
        "atr"
    )

    episodes, rhythm_info = load_episodes(
        annotation
    )

    # --------------------------------------------------------
    # Extract annotated beat samples
    # --------------------------------------------------------

    beat_items = [

        (int(sample), symbol)

        for sample, symbol in zip(
            annotation.sample,
            annotation.symbol
        )

        if symbol in BEAT_SYMBOLS

    ]

    beat_items.sort(
        key=lambda item: item[0]
    )

    beat_samples = np.array(
        [item[0] for item in beat_items],
        dtype=np.int64
    )

    beat_symbols = [
        item[1]
        for item in beat_items
    ]

    if len(beat_samples) == 0:

        raise ValueError(
            f"No annotated beats found: {record_id}"
        )

    # --------------------------------------------------------
    # Extract RR features
    # --------------------------------------------------------

    rr = get_rr_features(
        beat_samples,
        episodes,
        FS_DEFAULT
    )

    sample_to_index = {

        int(sample): i

        for i, sample in enumerate(
            beat_samples
        )

    }

    rows = []

    # --------------------------------------------------------
    # Match dataset metadata
    # --------------------------------------------------------

    for _, meta in record_metadata.iterrows():

        annotation_sample = int(
            meta["annotation_sample"]
        )

        if annotation_sample not in sample_to_index:

            raise ValueError(
                f"Annotation mismatch: "
                f"record={record_id}, "
                f"sample={annotation_sample}"
            )

        beat_index = sample_to_index[
            annotation_sample
        ]

        r_peak_sample = int(
            meta["r_peak_sample"]
        )

        symbol = beat_symbols[
            beat_index
        ]

        # ----------------------------------------------------
        # Morphology contamination
        # ----------------------------------------------------

        morphology_contaminated = (
            window_is_contaminated(
                r_peak_sample,
                episodes
            )
        )

        manual_key = (
            record_id,
            annotation_sample
        )

        manual_exclusion = (
            manual_key
            in MANUAL_MORPHOLOGY_EXCLUSIONS
        )

        # ----------------------------------------------------
        # Raw values
        # ----------------------------------------------------

        pre_value = float(
            rr["pre_rr_ms"][beat_index]
        )

        post_value = float(
            rr["post_rr_ms"][beat_index]
        )

        local_value = float(
            rr["local_median_rr_ms"][beat_index]
        )

        pre_mask = int(
            rr["pre_episode_mask"][beat_index]
        )

        post_mask = int(
            rr["post_episode_mask"][beat_index]
        )

        pre_out = int(
            rr["pre_out_of_range"][beat_index]
        )

        post_out = int(
            rr["post_out_of_range"][beat_index]
        )

        # ----------------------------------------------------
        # Mask invalid RR values
        # ----------------------------------------------------

        if pre_mask or pre_out:

            pre_value = np.nan

        if post_mask or post_out:

            post_value = np.nan

        # ----------------------------------------------------
        # Log features
        # ----------------------------------------------------

        log_pre_rr = safe_log(
            pre_value
        )

        log_post_rr = safe_log(
            post_value
        )

        log_local_median_rr = safe_log(
            local_value
        )

        # ----------------------------------------------------
        # Ratios
        # ----------------------------------------------------

        pre_ratio = float(
            rr["pre_rr_ratio"][beat_index]
        )

        post_ratio = float(
            rr["post_rr_ratio"][beat_index]
        )

        if (
            pre_mask
            or pre_out
            or not np.isfinite(pre_ratio)
        ):

            pre_ratio = np.nan

        if (
            post_mask
            or post_out
            or not np.isfinite(post_ratio)
        ):

            post_ratio = np.nan

        # ----------------------------------------------------
        # Validity flags
        # ----------------------------------------------------

        rr_missing = int(
            not np.isfinite(pre_value)
            or not np.isfinite(post_value)
            or not np.isfinite(local_value)
        )

        rr_episode_mask = int(
            pre_mask or post_mask
        )

        rr_out_of_range = int(
            pre_out or post_out
        )

        rr_valid = int(
            rr_missing == 0
            and rr_episode_mask == 0
            and rr_out_of_range == 0
        )

        morphology_excluded = int(
            morphology_contaminated
            or manual_exclusion
        )

        rows.append({

            "record": record_id,

            "annotation_sample": annotation_sample,

            "r_peak_sample": r_peak_sample,

            "annotation_symbol": symbol,

            "pre_rr_ms": pre_value,

            "post_rr_ms": post_value,

            "local_median_rr_ms": local_value,

            "log_pre_rr": log_pre_rr,

            "log_post_rr": log_post_rr,

            "log_local_median_rr": (
                log_local_median_rr
            ),

            "pre_rr_ratio": pre_ratio,

            "post_rr_ratio": post_ratio,

            "pre_episode_mask": pre_mask,

            "post_episode_mask": post_mask,

            "rr_episode_mask": rr_episode_mask,

            "pre_out_of_range": pre_out,

            "post_out_of_range": post_out,

            "rr_out_of_range": rr_out_of_range,

            "rr_missing": rr_missing,

            "rr_valid": rr_valid,

            "morphology_contaminated": int(
                morphology_contaminated
            ),

            "manual_morphology_exclusion": int(
                manual_exclusion
            ),

            "morphology_excluded": (
                morphology_excluded
            ),

            "split": meta["split"],

            "aami_label": meta["aami_label"],

            "patient_group": meta["patient_group"],

        })

    result = pd.DataFrame(rows)

    print(
        f"  Beats: {len(result):,}"
    )

    print(
        f"  Episodes: {len(episodes)}"
    )

    print(
        "  Episode-masked beats:",
        int(result["rr_episode_mask"].sum())
    )

    print(
        "  Morphology contaminated:",
        int(
            result["morphology_contaminated"].sum()
        )
    )

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "V5a Annotation-Aware RR Feature Builder V2"
    )

    print("=" * 70)

    if not INPUT_NPZ.exists():

        raise FileNotFoundError(
            INPUT_NPZ
        )

    if not METADATA_CSV.exists():

        raise FileNotFoundError(
            METADATA_CSV
        )

    # --------------------------------------------------------
    # Load original dataset
    # --------------------------------------------------------

    original = np.load(
        INPUT_NPZ
    )

    X = original["X"]

    y = original["y"]

    split = original["split"]

    metadata = pd.read_csv(
        METADATA_CSV
    )

    assert (
        len(X)
        == len(y)
        == len(split)
        == len(metadata)
    )

    assert np.array_equal(
        y,
        metadata["aami_label"].to_numpy()
    )

    assert np.array_equal(
        split,
        metadata["split"].to_numpy()
    )

    metadata = metadata.reset_index(
        drop=True
    )

    metadata["record_key"] = (
        metadata["record"].apply(
            normalize_record
        )
    )

    print(
        f"Original beats: {len(X):,}"
    )

    print(
        f"Records: {metadata['record_key'].nunique()}"
    )

    # --------------------------------------------------------
    # Process all records
    # --------------------------------------------------------

    all_features = []

    records = sorted(
        metadata["record_key"].unique(),
        key=lambda value: int(value)
    )

    for record_id in records:

        record_metadata = metadata[
            metadata["record_key"] == record_id
        ]

        record_features = process_record(
            record_id,
            record_metadata
        )

        all_features.append(
            record_features
        )

    features = pd.concat(
        all_features,
        ignore_index=True
    )

    # --------------------------------------------------------
    # Restore original dataset order
    # --------------------------------------------------------

    features["record_key"] = (
        features["record"].apply(
            normalize_record
        )
    )

    features = metadata[
        ["record_key", "annotation_sample"]
    ].merge(

        features,

        on=[
            "record_key",
            "annotation_sample"
        ],

        how="left",

        validate="one_to_one"

    )

    # --------------------------------------------------------
    # Integrity validation
    # --------------------------------------------------------

    assert len(features) == len(X)

    assert features["rr_valid"].notna().all()

    assert np.array_equal(
        features["aami_label"].to_numpy(),
        y
    )

    assert np.array_equal(
        features["split"].to_numpy(),
        split
    )

    assert (
        features["annotation_sample"].is_unique
        is False
        or features.duplicated(
            ["record_key", "annotation_sample"]
        ).sum() == 0
    )

    # --------------------------------------------------------
    # Build numerical RR feature matrix
    # --------------------------------------------------------

    rr_feature_names = [

        "log_pre_rr",

        "log_post_rr",

        "log_local_median_rr",

        "pre_rr_ratio",

        "post_rr_ratio",

        "rr_missing",

        "rr_episode_mask",

        "rr_out_of_range",

        "morphology_contaminated",

    ]

    rr_features = features[
        rr_feature_names
    ].to_numpy(
        dtype=np.float32
    )

    morphology_excluded = features[
        "morphology_excluded"
    ].to_numpy(
        dtype=np.uint8
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    features.to_csv(
        OUTPUT_CSV,
        index=False
    )

    np.savez_compressed(

        OUTPUT_NPZ,

        X=X,

        y=y,

        split=split,

        rr_features=rr_features,

        feature_names=np.array(
            rr_feature_names
        ),

        morphology_excluded=morphology_excluded,

    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n")

    print("=" * 70)

    print(
        "V5a V2 PREPROCESSING SUMMARY"
    )

    print("=" * 70)

    print(
        f"Total beats: {len(features):,}"
    )

    print("\nRR validity:")

    print(
        features["rr_valid"].value_counts(
            dropna=False
        ).sort_index()
    )

    print("\nRR missing:")

    print(
        features["rr_missing"].value_counts(
            dropna=False
        ).sort_index()
    )

    print("\nRR episode masks:")

    print(
        features["rr_episode_mask"].value_counts(
            dropna=False
        ).sort_index()
    )

    print("\nRR out-of-range:")

    print(
        features["rr_out_of_range"].value_counts(
            dropna=False
        ).sort_index()
    )

    print("\nMorphology contaminated:")

    print(
        features[
            "morphology_contaminated"
        ].value_counts(
            dropna=False
        ).sort_index()
    )

    print("\nManual morphology exclusions:")

    print(
        int(
            features[
                "manual_morphology_exclusion"
            ].sum()
        )
    )

    print("\nTotal morphology excluded:")

    print(
        int(
            features[
                "morphology_excluded"
            ].sum()
        )
    )

    print("\nSplit distribution:")

    print(
        features.groupby(
            "split"
        ).size()
    )

    print("\nClass distribution:")

    print(
        features.groupby(
            ["split", "aami_label"]
        ).size().unstack(
            fill_value=0
        )
    )

    print("\nRR feature missing percentages:")

    for column in rr_feature_names[:5]:

        missing_percentage = (
            features[column].isna().mean()
            * 100
        )

        print(
            f"{column}: {missing_percentage:.4f}%"
        )

    print("\nSaved files:")

    print(
        OUTPUT_CSV
    )

    print(
        OUTPUT_NPZ
    )

    print("\nAlignment checks: PASSED")

    print(
        "V5a V2 preprocessing completed."
    )


if __name__ == "__main__":

    main()
