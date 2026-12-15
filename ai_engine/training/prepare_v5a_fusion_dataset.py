
from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_NPZ = (
    BASE_DIR
    / "data"
    / "processed"
    / "mitbih_beats_v5a_annotation_v2.npz"
)

INPUT_CSV = (
    BASE_DIR
    / "research"
    / "tables"
    / "mitbih_annotation_rr_features_v2.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
)

OUTPUT_NPZ = (
    OUTPUT_DIR
    / "mitbih_v5a_fusion_ready.npz"
)

OUTPUT_JSON = (
    OUTPUT_DIR
    / "v5a_rr_preprocessor.json"
)

RR_FEATURES = [
    "log_pre_rr",
    "log_post_rr",
    "log_local_median_rr",
    "pre_rr_ratio",
    "post_rr_ratio",
]

EXPECTED_SPLITS = {
    "train",
    "validation",
    "test",
}

EXPECTED_CLASSES = {
    "N",
    "S",
    "V",
    "F",
    "Q",
}


# ============================================================
# 2. FILE VALIDATION
# ============================================================

def validate_file_paths():

    if not INPUT_NPZ.exists():
        raise FileNotFoundError(
            f"NPZ file not found: {INPUT_NPZ}"
        )

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"CSV file not found: {INPUT_CSV}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


def validate_required_columns(metadata):

    required_columns = [
        "record",
        "patient_group",
        "aami_label",
        "split",
        *RR_FEATURES,
    ]

    missing = [
        column
        for column in required_columns
        if column not in metadata.columns
    ]

    if missing:
        raise ValueError(
            f"Missing CSV columns: {missing}"
        )


# ============================================================
# 3. LOAD SOURCE DATASET
# ============================================================

def load_source_dataset():

    print("\nLoading source dataset...")

    with np.load(
        INPUT_NPZ,
        allow_pickle=False
    ) as data:

        required_keys = [
            "X",
            "y",
            "split",
        ]

        missing = [
            key
            for key in required_keys
            if key not in data.files
        ]

        if missing:
            raise ValueError(
                f"Missing NPZ keys: {missing}"
            )

        X = data["X"].astype(
            np.float32,
            copy=True
        )

        y = data["y"].copy()

        split = data["split"].copy()

    metadata = pd.read_csv(
        INPUT_CSV
    ).reset_index(drop=True)

    return X, y, split, metadata


# ============================================================
# 4. SOURCE DATA VALIDATION
# ============================================================

def validate_dataset(
    X,
    y,
    split,
    metadata
):

    print("\nValidating source dataset...")

    if X.ndim != 2:
        raise ValueError(
            f"Invalid ECG dimensions: {X.shape}"
        )

    if X.shape[1] != 360:
        raise ValueError(
            f"Expected 360 samples, got {X.shape[1]}"
        )

    if not (
        len(X) == len(y) == len(split) == len(metadata)
    ):
        raise ValueError(
            "NPZ and CSV dataset lengths do not match."
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "ECG data contains NaN or infinity."
        )

    csv_labels = metadata[
        "aami_label"
    ].astype(str).to_numpy()

    csv_splits = metadata[
        "split"
    ].astype(str).to_numpy()

    if not np.array_equal(
        y.astype(str),
        csv_labels
    ):
        raise ValueError(
            "Label alignment failed."
        )

    if not np.array_equal(
        split.astype(str),
        csv_splits
    ):
        raise ValueError(
            "Split alignment failed."
        )

    actual_splits = set(
        np.unique(split.astype(str))
    )

    if actual_splits != EXPECTED_SPLITS:
        raise ValueError(
            f"Unexpected split values: {actual_splits}"
        )

    actual_classes = set(
        np.unique(y.astype(str))
    )

    if actual_classes != EXPECTED_CLASSES:
        raise ValueError(
            f"Unexpected AAMI classes: {actual_classes}"
        )

    # Patient-wise split leakage check.
    patient_split_counts = (
        metadata.groupby("patient_group")["split"]
        .nunique()
    )

    leaked = patient_split_counts[
        patient_split_counts > 1
    ]

    if len(leaked) > 0:
        raise ValueError(
            f"Patient leakage detected: {len(leaked)}"
        )

    print("Source dataset validation: PASSED")
    print("Label alignment: PASSED")
    print("Split alignment: PASSED")
    print("Patient-wise split check: PASSED")


# ============================================================
# 5. RR FEATURE EXTRACTION
# ============================================================

def prepare_rr_matrix(metadata):

    print("\nExtracting RR features...")

    # copy=True is important.
    # It prevents the NumPy read-only array error.

    rr = metadata[
        RR_FEATURES
    ].to_numpy(
        dtype=np.float64,
        copy=True
    )

    # Replace infinite values with NaN.
    rr[~np.isfinite(rr)] = np.nan

    missing_mask = np.isnan(rr)

    print(
        f"RR matrix shape: {rr.shape}"
    )

    print(
        f"Total missing RR values: "
        f"{int(missing_mask.sum()):,}"
    )

    print("\nMissing values per feature:")

    for index, feature in enumerate(RR_FEATURES):

        count = int(
            missing_mask[:, index].sum()
        )

        percentage = (
            count / len(rr)
        ) * 100

        print(
            f"{feature}: {count:,} "
            f"({percentage:.4f}%)"
        )

    return rr


# ============================================================
# 6. SPLIT INDICES
# ============================================================

def get_split_indices(split):

    split = split.astype(str)

    indices = {
        name: np.where(
            split == name
        )[0]

        for name in [
            "train",
            "validation",
            "test",
        ]
    }

    for name, idx in indices.items():

        if len(idx) == 0:
            raise ValueError(
                f"Empty split: {name}"
            )

    return indices


# ============================================================
# 7. TRAINING-ONLY MEDIAN IMPUTATION
# ============================================================

def fit_training_medians(
    rr,
    train_indices
):

    print(
        "\nFitting median imputer on TRAIN only..."
    )

    train_rr = rr[
        train_indices
    ]

    medians = np.nanmedian(
        train_rr,
        axis=0
    )

    if not np.isfinite(medians).all():
        raise ValueError(
            "A feature has no valid training values."
        )

    print("\nTraining medians:")

    for feature, value in zip(
        RR_FEATURES,
        medians
    ):

        print(
            f"{feature}: {value:.8f}"
        )

    return medians


def apply_imputation(
    rr,
    medians
):

    print(
        "\nApplying training medians..."
    )

    imputed = rr.copy()

    for index in range(
        imputed.shape[1]
    ):

        missing = ~np.isfinite(
            imputed[:, index]
        )

        imputed[
            missing,
            index
        ] = medians[index]

    if not np.isfinite(imputed).all():
        raise ValueError(
            "Imputation failed: NaN or infinity remains."
        )

    print("Imputation completed.")

    return imputed


# ============================================================
# 8. TRAINING-ONLY STANDARD SCALER
# ============================================================

def fit_training_scaler(
    imputed_rr,
    train_indices
):

    print(
        "\nFitting standard scaler on TRAIN only..."
    )

    train_rr = imputed_rr[
        train_indices
    ]

    # Population mean and standard deviation.
    # ddof=0 is used consistently.

    means = np.mean(
        train_rr,
        axis=0,
        dtype=np.float64
    )

    stds = np.std(
        train_rr,
        axis=0,
        ddof=0,
        dtype=np.float64
    )

    # Avoid division by zero.
    stds[stds < 1e-8] = 1.0

    print("\nTraining scaler parameters:")

    for feature, mean, std in zip(
        RR_FEATURES,
        means,
        stds
    ):

        print(
            f"{feature}: "
            f"mean={mean:.8f}, "
            f"std={std:.8f}"
        )

    return means, stds


def apply_scaler(
    imputed_rr,
    means,
    stds
):

    print(
        "\nApplying scaler to all splits..."
    )

    scaled = (
        imputed_rr.astype(np.float64)
        - means
    ) / stds

    scaled = scaled.astype(
        np.float32
    )

    if not np.isfinite(scaled).all():
        raise ValueError(
            "Scaled data contains NaN or infinity."
        )

    return scaled


# ============================================================
# 9. PREPROCESSING INTEGRITY CHECKS
# ============================================================

def validate_preprocessing(
    X,
    X_rr,
    y,
    split,
    train_indices,
    original_rr,
    imputed_rr,
    medians,
    means,
    stds
):

    print(
        "\nRunning preprocessing integrity checks..."
    )

    # --------------------------------------------------------
    # Shape checks
    # --------------------------------------------------------

    assert X.shape == (
        len(y),
        360
    )

    assert X_rr.shape == (
        len(y),
        len(RR_FEATURES)
    )

    # --------------------------------------------------------
    # Finite value checks
    # --------------------------------------------------------

    assert np.isfinite(X).all()

    assert np.isfinite(X_rr).all()

    # --------------------------------------------------------
    # Median verification
    # --------------------------------------------------------

    expected_medians = np.nanmedian(
        original_rr[train_indices],
        axis=0
    )

    if not np.allclose(
        medians,
        expected_medians,
        rtol=1e-10,
        atol=1e-10
    ):

        raise AssertionError(
            "Training median verification failed."
        )

    # --------------------------------------------------------
    # Mean verification
    # --------------------------------------------------------

    expected_means = np.mean(
        imputed_rr[train_indices],
        axis=0,
        dtype=np.float64
    )

    if not np.allclose(
        means,
        expected_means,
        rtol=1e-10,
        atol=1e-10
    ):

        raise AssertionError(
            "Training scaler mean verification failed."
        )

    # --------------------------------------------------------
    # Standard deviation verification
    # --------------------------------------------------------

    expected_stds = np.std(
        imputed_rr[train_indices],
        axis=0,
        ddof=0,
        dtype=np.float64
    )

    expected_stds[
        expected_stds < 1e-8
    ] = 1.0

    if not np.allclose(
        stds,
        expected_stds,
        rtol=1e-10,
        atol=1e-10
    ):

        raise AssertionError(
            "Training scaler std verification failed."
        )

    # --------------------------------------------------------
    # Transformed training statistics
    # --------------------------------------------------------

    train_scaled = X_rr[
        train_indices
    ].astype(np.float64)

    train_means = np.mean(
        train_scaled,
        axis=0
    )

    train_stds = np.std(
        train_scaled,
        axis=0,
        ddof=0
    )

    print(
        "\nDEBUG: Training scaled feature statistics"
    )

    for feature, mean, std in zip(
        RR_FEATURES,
        train_means,
        train_stds
    ):

        print(
            f"{feature}: "
            f"mean={mean:.10f}, "
            f"std={std:.10f}"
        )

    if not np.allclose(
        train_means,
        0.0,
        atol=1e-5,
        rtol=1e-5
    ):

        raise AssertionError(
            "Training scaled mean check failed."
        )

    if not np.allclose(
        train_stds,
        1.0,
        atol=1e-4,
        rtol=1e-4
    ):

        raise AssertionError(
            "Training scaled standard deviation check failed. "
            f"Actual values: {train_stds}"
        )

    # --------------------------------------------------------
    # Split integrity
    # --------------------------------------------------------

    split = split.astype(str)

    for name in [
        "train",
        "validation",
        "test",
    ]:

        count = int(
            np.sum(split == name)
        )

        if count == 0:
            raise AssertionError(
                f"Empty split: {name}"
            )

    print("\nShape checks: PASSED")
    print("Finite value checks: PASSED")
    print("Training median checks: PASSED")
    print("Training mean checks: PASSED")
    print("Training std checks: PASSED")
    print("Split integrity checks: PASSED")


# ============================================================
# 10. MORPHOLOGY AUDIT FLAGS
# ============================================================

def extract_morphology_exclusions(metadata):

    excluded = np.zeros(
        len(metadata),
        dtype=np.uint8
    )

    if "morphology_contaminated" in metadata.columns:

        values = metadata[
            "morphology_contaminated"
        ].fillna(0).to_numpy(
            dtype=np.uint8
        )

        excluded |= values

    if "manual_morphology_exclusion" in metadata.columns:

        values = metadata[
            "manual_morphology_exclusion"
        ].fillna(0).to_numpy(
            dtype=np.uint8
        )

        excluded |= values

    return excluded


# ============================================================
# 11. SAVE PREPROCESSOR CONFIGURATION
# ============================================================

def save_preprocessor(
    medians,
    means,
    stds
):

    config = {

        "experiment": "V5a",

        "description": (
            "CNN morphology and RR feature fusion"
        ),

        "rr_features": RR_FEATURES,

        "rr_input_dimension": len(RR_FEATURES),

        "imputation": {

            "method": "training_median",

            "fit_split": "train",

            "medians": medians.tolist(),

        },

        "scaling": {

            "method": "standard_scaler",

            "fit_split": "train",

            "ddof": 0,

            "means": means.tolist(),

            "stds": stds.tolist(),

        },

        "model_input_policy": {

            "use_rr_missing_indicators": False,

            "use_rr_episode_mask": False,

            "use_rr_out_of_range": False,

            "use_morphology_contaminated": False,

            "use_morphology_excluded": False,

        },

        "leakage_policy": {

            "validation_used_for_fitting": False,

            "test_used_for_fitting": False,

            "patient_wise_split": True,

        },

    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            config,
            file,
            indent=4
        )

    print(
        f"\nPreprocessor saved:\n{OUTPUT_JSON}"
    )


# ============================================================
# 12. FINAL REPORT
# ============================================================

def print_final_report(
    X,
    X_rr,
    y,
    split,
    morphology_excluded
):

    print("\n" + "=" * 70)

    print(
        "V5a CNN + RR FUSION DATASET SUMMARY"
    )

    print("=" * 70)

    print(
        f"Total beats: {len(X):,}"
    )

    print(
        f"ECG shape: {X.shape}"
    )

    print(
        f"RR shape: {X_rr.shape}"
    )

    print(
        f"RR feature count: {X_rr.shape[1]}"
    )

    print("\nRR feature names:")

    for index, feature in enumerate(
        RR_FEATURES,
        start=1
    ):

        print(
            f"{index}. {feature}"
        )

    print("\nSplit distribution:")

    split_series = pd.Series(
        split.astype(str)
    )

    print(
        split_series.value_counts().reindex(
            [
                "train",
                "validation",
                "test",
            ]
        )
    )

    print("\nClass distribution:")

    report = pd.crosstab(
        pd.Series(
            split.astype(str),
            name="split"
        ),

        pd.Series(
            y.astype(str),
            name="aami_label"
        )
    )

    print(
        report.reindex(
            index=[
                "train",
                "validation",
                "test",
            ],
            columns=[
                "N",
                "S",
                "V",
                "F",
                "Q",
            ],
            fill_value=0
        )
    )

    print("\nMorphology audit:")

    print(
        f"Excluded morphology samples: "
        f"{int(morphology_excluded.sum())}"
    )

    print(
        "These flags are audit metadata, not model inputs."
    )


# ============================================================
# 13. MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "V5a CNN + RR Fusion Dataset Preparation"
    )

    print("=" * 70)

    # 1. Check paths.
    validate_file_paths()

    # 2. Load data.
    X, y, split, metadata = (
        load_source_dataset()
    )

    print(
        f"\nTotal ECG beats: {len(X):,}"
    )

    print(
        f"ECG shape: {X.shape}"
    )

    # 3. Validate source.
    validate_required_columns(
        metadata
    )

    validate_dataset(
        X,
        y,
        split,
        metadata
    )

    # 4. Extract RR features.
    rr = prepare_rr_matrix(
        metadata
    )

    # 5. Get split indices.
    indices = get_split_indices(
        split
    )

    train_indices = indices[
        "train"
    ]

    print("\nSplit sizes:")

    for name, idx in indices.items():

        print(
            f"{name}: {len(idx):,}"
        )

    # 6. Fit imputer on training only.
    medians = fit_training_medians(
        rr,
        train_indices
    )

    # 7. Apply imputation.
    imputed_rr = apply_imputation(
        rr,
        medians
    )

    # 8. Fit scaler on training only.
    means, stds = fit_training_scaler(
        imputed_rr,
        train_indices
    )

    # 9. Apply scaler.
    X_rr = apply_scaler(
        imputed_rr,
        means,
        stds
    )

    # 10. Morphology audit information.
    morphology_excluded = (
        extract_morphology_exclusions(
            metadata
        )
    )

    # 11. Integrity checks.
    validate_preprocessing(
        X=X,
        X_rr=X_rr,
        y=y,
        split=split,
        train_indices=train_indices,
        original_rr=rr,
        imputed_rr=imputed_rr,
        medians=medians,
        means=means,
        stds=stds,
    )

    # 12. Save NPZ.
    print("\nSaving fusion dataset...")

    np.savez_compressed(

        OUTPUT_NPZ,

        X=X,

        X_rr=X_rr,

        y=y,

        split=split,

        rr_feature_names=np.array(
            RR_FEATURES
        ),

        record=metadata[
            "record"
        ].astype(str).to_numpy(),

        patient_group=metadata[
            "patient_group"
        ].astype(str).to_numpy(),

        morphology_excluded=morphology_excluded,

    )

    print(
        f"Dataset saved: {OUTPUT_NPZ}"
    )

    # 13. Save preprocessing configuration.
    save_preprocessor(
        medians,
        means,
        stds
    )

    # 14. Final report.
    print_final_report(
        X,
        X_rr,
        y,
        split,
        morphology_excluded
    )

    print("\n" + "=" * 70)

    print(
        "V5a FUSION DATASET PREPARATION COMPLETED"
    )

    print(
        "All integrity checks: PASSED"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()
