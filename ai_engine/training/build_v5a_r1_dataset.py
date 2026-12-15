"""
V5a-R1 dataset builder (MIT-BIH Arrhythmia Database, inter-patient protocol).

Policy (fixed before any V5a-R1 model is trained or evaluated):

1. Record selection
   - Paced records 102, 104, 107, 217 are excluded at record level BEFORE
     splitting or fitting anything (ANSI/AAMI recommendation, de Chazal 2004).
2. Split
   - Test       = DS2 (de Chazal et al., 2004), 22 records.
   - Train/val  = DS1. Validation records are chosen from DS1 by an
     exhaustive, deterministic search that uses DS1 labels only (never DS2).
   - Record 201 and 202 come from the same subject. 202 is in DS2.
       variant "clean"    : record 201 is removed entirely (no subject overlap).
       variant "standard" : record 201 stays in training (literature-comparable,
                            known 201/202 subject overlap is reported).
     Record 201 is never eligible for validation in either variant, so both
     variants share an identical validation and test set.
3. Beats
   - Windows of 360 samples (180 before, 180 after) centred on the MIT-BIH
     reference annotation sample (oracle fiducial point).
   - Original annotation symbol is read from the .atr file and stored.
   - AAMI EC57 mapping. Model classes: N, S, V, F. Q beats are kept in the
     metadata (in_model = 0) but not used for training or evaluation.
4. Signal preprocessing (no fitted parameters, applied per record)
   - Lead MLII.
   - Baseline removal: 200 ms then 600 ms median filters (de Chazal 2004).
   - 4th-order zero-phase Butterworth low-pass, 40 Hz.
5. RR features: annotation-based, identical definitions to V5a v2.
   Median imputation and z-score scaling are fitted on TRAIN only.

Run from the project root:
    python -m ai_engine.training.build_v5a_r1_dataset --variant clean
    python -m ai_engine.training.build_v5a_r1_dataset --variant standard
"""

from pathlib import Path
from itertools import combinations
import argparse
import json

import numpy as np
import pandas as pd
import wfdb
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt

from ai_engine.training.build_annotation_rr_features_v2 import (
    get_rr_features,
    load_episodes,
    window_is_contaminated,
    MANUAL_MORPHOLOGY_EXCLUSIONS,
)


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "mitdb"

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "v5a_r1"

TABLE_DIR = BASE_DIR / "research" / "tables" / "v5a_r1"


# ============================================================
# 2. PROTOCOL CONSTANTS
# ============================================================

FS = 360

BEFORE_R = 180
AFTER_R = 180
WINDOW_SIZE = BEFORE_R + AFTER_R

LEAD = "MLII"

PACED_RECORDS = ["102", "104", "107", "217"]

DS1 = [
    "101", "106", "108", "109", "112", "114", "115", "116",
    "118", "119", "122", "124", "201", "203", "205", "207",
    "208", "209", "215", "220", "223", "230",
]

DS2 = [
    "100", "103", "105", "111", "113", "117", "121", "123",
    "200", "202", "210", "212", "213", "214", "219", "221",
    "222", "228", "231", "232", "233", "234",
]

# Records 201 and 202 are recordings of the same subject.
SAME_SUBJECT = {"201": "patient_201_202", "202": "patient_201_202"}

NEVER_VALIDATION = {"201"}

AAMI_MAPPING = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}

BEAT_SYMBOLS = set(AAMI_MAPPING)

MODEL_CLASSES = ["N", "S", "V", "F"]

ALL_CLASSES = ["N", "S", "V", "F", "Q"]

RR_FEATURES = [
    "log_pre_rr",
    "log_post_rr",
    "log_local_median_rr",
    "pre_rr_ratio",
    "post_rr_ratio",
]

# Validation selection rule (DS1 only).
VAL_MIN_RECORDS = 3
VAL_MAX_RECORDS = 6
VAL_TARGET_FRACTION = 0.20
VAL_MIN_COUNTS = {"N": 1000, "S": 50, "V": 100, "F": 10}
TRAIN_MIN_SHARE = {"N": 0.6, "S": 0.6, "V": 0.6, "F": 0.6}

BASELINE_WINDOWS_MS = (200, 600)
LOWPASS_HZ = 40.0
LOWPASS_ORDER = 4


# ============================================================
# 3. SIGNAL PROCESSING
# ============================================================

def odd_length(ms, fs):

    n = int(round(ms * fs / 1000.0))

    return n if n % 2 == 1 else n + 1


def preprocess_signal(ecg, fs):
    """Baseline removal (cascaded median filters) + zero-phase low-pass."""

    ecg = np.asarray(ecg, dtype=np.float64)

    baseline = median_filter(
        ecg, size=odd_length(BASELINE_WINDOWS_MS[0], fs), mode="nearest"
    )

    baseline = median_filter(
        baseline, size=odd_length(BASELINE_WINDOWS_MS[1], fs), mode="nearest"
    )

    corrected = ecg - baseline

    b, a = butter(LOWPASS_ORDER, LOWPASS_HZ / (fs / 2.0), btype="low")

    return filtfilt(b, a, corrected).astype(np.float32)


def load_record(record_id):

    path = str(DATA_DIR / record_id)

    record = wfdb.rdrecord(path)

    annotation = wfdb.rdann(path, "atr")

    if float(record.fs) != FS:
        raise ValueError(f"{record_id}: unexpected fs {record.fs}")

    if LEAD not in record.sig_name:
        raise ValueError(f"{record_id}: lead {LEAD} missing {record.sig_name}")

    channel = record.sig_name.index(LEAD)

    raw = record.p_signal[:, channel]

    if not np.isfinite(raw).all():
        raise ValueError(f"{record_id}: non-finite samples")

    return raw, annotation, channel


def patient_id_of(record_id):

    return SAME_SUBJECT.get(record_id, f"patient_{record_id}")


# ============================================================
# 4. PER-RECORD BEAT EXTRACTION
# ============================================================

def nan_if(value, *flags):

    if any(flags) or not np.isfinite(value):
        return np.nan

    return float(value)


def safe_log(value):

    if not np.isfinite(value) or value <= 0:
        return np.nan

    return float(np.log(value))


def extract_record(record_id):

    raw, annotation, channel = load_record(record_id)

    signal = preprocess_signal(raw, FS)

    episodes, _ = load_episodes(annotation)

    items = sorted(
        (int(s), str(sym))
        for s, sym in zip(annotation.sample, annotation.symbol)
        if sym in BEAT_SYMBOLS
    )

    samples = np.array([s for s, _ in items], dtype=np.int64)

    symbols = [sym for _, sym in items]

    if len(np.unique(samples)) != len(samples):
        raise ValueError(f"{record_id}: duplicate beat annotation samples")

    rr = get_rr_features(samples, episodes, FS)

    rows = []
    windows = []
    boundary_skipped = []

    for i, (sample, symbol) in enumerate(zip(samples, symbols)):

        start = int(sample) - BEFORE_R
        end = int(sample) + AFTER_R

        if start < 0 or end > len(signal):
            boundary_skipped.append(
                {"record_id": record_id, "annotation_sample": int(sample),
                 "original_symbol": symbol}
            )
            continue

        pre_mask = int(rr["pre_episode_mask"][i])
        post_mask = int(rr["post_episode_mask"][i])
        pre_out = int(rr["pre_out_of_range"][i])
        post_out = int(rr["post_out_of_range"][i])

        pre_ms = nan_if(rr["pre_rr_ms"][i], pre_mask, pre_out)
        post_ms = nan_if(rr["post_rr_ms"][i], post_mask, post_out)
        local_ms = nan_if(rr["local_median_rr_ms"][i])

        pre_ratio = nan_if(rr["pre_rr_ratio"][i], pre_mask, pre_out)
        post_ratio = nan_if(rr["post_rr_ratio"][i], post_mask, post_out)

        contaminated = int(window_is_contaminated(int(sample), episodes))
        manual = int((record_id, int(sample)) in MANUAL_MORPHOLOGY_EXCLUSIONS)

        aami = AAMI_MAPPING[symbol]

        rows.append({
            "beat_uid": f"{record_id}:{int(sample)}",
            "record_id": record_id,
            "patient_id": patient_id_of(record_id),
            "lead": LEAD,
            "channel_index": channel,
            "annotation_sample": int(sample),
            "beat_index_in_record": i,
            "window_start": start,
            "window_end": end,
            "original_symbol": symbol,
            "aami_label": aami,
            "in_model": int(aami in MODEL_CLASSES),
            "pre_rr_ms": pre_ms,
            "post_rr_ms": post_ms,
            "local_median_rr_ms": local_ms,
            "log_pre_rr": safe_log(pre_ms),
            "log_post_rr": safe_log(post_ms),
            "log_local_median_rr": safe_log(local_ms),
            "pre_rr_ratio": pre_ratio,
            "post_rr_ratio": post_ratio,
            "rr_episode_mask": int(pre_mask or post_mask),
            "rr_out_of_range": int(pre_out or post_out),
            "morphology_contaminated": contaminated,
            "manual_morphology_exclusion": manual,
            "morphology_excluded": int(contaminated or manual),
        })

        windows.append(signal[start:end])

    X = np.asarray(windows, dtype=np.float32)

    return X, pd.DataFrame(rows), boundary_skipped


# ============================================================
# 5. VALIDATION RECORD SELECTION (DS1 LABELS ONLY)
# ============================================================

def select_validation_records(meta_ds1):
    """
    Exhaustive deterministic search over DS1 record subsets.

    Constraints: every model class reaches VAL_MIN_COUNTS in validation and
    training keeps at least TRAIN_MIN_SHARE of each class.
    Objective: validation fraction of beats and of every class as close as
    possible to VAL_TARGET_FRACTION (sum of absolute deviations).
    Ties are broken by the lexicographically smallest record tuple.
    """

    eligible_meta = meta_ds1[
        ~meta_ds1["record_id"].isin(NEVER_VALIDATION)
        & (meta_ds1["in_model"] == 1)
    ]

    counts = (
        pd.crosstab(eligible_meta["record_id"], eligible_meta["aami_label"])
        .reindex(columns=MODEL_CLASSES, fill_value=0)
    )

    records = sorted(counts.index, key=int)
    matrix = counts.loc[records].to_numpy(dtype=np.int64)
    totals = matrix.sum(axis=0)

    best = None

    for size in range(VAL_MIN_RECORDS, VAL_MAX_RECORDS + 1):

        for combo in combinations(range(len(records)), size):

            val = matrix[list(combo)].sum(axis=0)

            if any(
                val[k] < VAL_MIN_COUNTS[c]
                for k, c in enumerate(MODEL_CLASSES)
            ):
                continue

            train_share = (totals - val) / totals

            if any(
                train_share[k] < TRAIN_MIN_SHARE[c]
                for k, c in enumerate(MODEL_CLASSES)
            ):
                continue

            class_frac = val / totals
            beat_frac = val.sum() / totals.sum()

            score = (
                np.abs(class_frac - VAL_TARGET_FRACTION).sum()
                + abs(beat_frac - VAL_TARGET_FRACTION)
            )

            key = (round(float(score), 12), tuple(records[i] for i in combo))

            if best is None or key < best:
                best = key

    if best is None:
        raise RuntimeError("No DS1 validation subset satisfies the constraints.")

    return list(best[1]), float(best[0])


# ============================================================
# 6. TRAIN-ONLY RR PREPROCESSING
# ============================================================

def fit_and_apply_rr(meta, train_mask):

    raw = meta[RR_FEATURES].to_numpy(dtype=np.float64, copy=True)
    raw[~np.isfinite(raw)] = np.nan

    medians = np.nanmedian(raw[train_mask], axis=0)

    if not np.isfinite(medians).all():
        raise ValueError("RR feature without valid training values.")

    imputed = np.where(np.isnan(raw), medians, raw)

    means = imputed[train_mask].mean(axis=0)
    stds = imputed[train_mask].std(axis=0, ddof=0)
    stds[stds < 1e-8] = 1.0

    scaled = ((imputed - means) / stds).astype(np.float32)

    if not np.isfinite(scaled).all():
        raise ValueError("Scaled RR features contain non-finite values.")

    train_scaled = scaled[train_mask].astype(np.float64)

    assert np.allclose(train_scaled.mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(train_scaled.std(axis=0), 1.0, atol=1e-3)

    params = {
        "medians": medians.tolist(),
        "means": means.tolist(),
        "stds": stds.tolist(),
    }

    return scaled, raw.astype(np.float32), params


# ============================================================
# 7. LEAKAGE CHECKS
# ============================================================

def check_leakage(meta, variant):

    report = {}

    present_paced = sorted(set(meta["record_id"]) & set(PACED_RECORDS))
    if present_paced:
        raise RuntimeError(f"Paced records present: {present_paced}")
    report["paced_records_present"] = []

    record_splits = meta.groupby("record_id")["split"].nunique()
    if (record_splits > 1).any():
        raise RuntimeError("A record appears in more than one split.")
    report["records_in_multiple_splits"] = []

    test_records = set(meta.loc[meta["split"] == "test", "record_id"])
    if test_records != set(DS2):
        raise RuntimeError("Test set is not exactly DS2.")
    report["test_equals_ds2"] = True

    trainval_records = set(meta.loc[meta["split"] != "test", "record_id"])
    if not trainval_records <= set(DS1):
        raise RuntimeError("Train/validation contains non-DS1 records.")
    report["train_validation_subset_of_ds1"] = True

    patient_splits = meta.groupby("patient_id")["split"].unique()
    overlaps = {
        p: sorted(s) for p, s in patient_splits.items() if len(s) > 1
    }

    allowed = {}
    if variant == "standard":
        allowed = {"patient_201_202": ["test", "train"]}

    unexpected = {p: s for p, s in overlaps.items() if allowed.get(p) != s}
    if unexpected:
        raise RuntimeError(f"Patient leakage: {unexpected}")

    report["patients_in_multiple_splits"] = overlaps
    report["patient_overlap_note"] = (
        "None." if not overlaps else
        "Known DS1/DS2 benchmark overlap: records 201 (train) and 202 (test) "
        "are the same subject. Use the 'clean' variant for leakage-free results."
    )

    val_patients = set(meta.loc[meta["split"] == "validation", "patient_id"])
    test_patients = set(meta.loc[meta["split"] == "test", "patient_id"])
    if val_patients & test_patients:
        raise RuntimeError("Validation/test patient overlap.")

    if meta["beat_uid"].duplicated().any():
        raise RuntimeError("Duplicate beat_uid.")
    report["beat_uid_unique"] = True

    return report


# ============================================================
# 8. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant", choices=["clean", "standard"], default="clean"
    )
    args = parser.parse_args()
    variant = args.variant

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"V5a-R1 DATASET BUILDER  (variant = {variant})")
    print("=" * 70)

    available = sorted(
        p.stem for p in DATA_DIR.glob("*.hea")
        if (DATA_DIR / f"{p.stem}.dat").exists()
        and (DATA_DIR / f"{p.stem}.atr").exists()
    )

    expected = set(DS1) | set(DS2) | set(PACED_RECORDS)
    if set(available) != expected or len(expected) != 48:
        raise RuntimeError(
            f"Local records do not match MIT-BIH 48-record set: "
            f"missing={sorted(expected - set(available))}, "
            f"extra={sorted(set(available) - expected)}"
        )

    excluded = [
        {"record_id": r, "reason": "paced record (AAMI / de Chazal 2004)"}
        for r in PACED_RECORDS
    ]

    if variant == "clean":
        excluded.append({
            "record_id": "201",
            "reason": "same subject as 202 (DS2 test); removed to prevent "
                      "subject overlap",
        })

    excluded_ids = {e["record_id"] for e in excluded}

    included = sorted(
        (r for r in available if r not in excluded_ids), key=int
    )

    print(f"Records available: {len(available)}")
    print(f"Records excluded : {sorted(excluded_ids, key=int)}")
    print(f"Records included : {len(included)}")

    X_parts, meta_parts, boundary = [], [], []

    for k, record_id in enumerate(included, start=1):

        X_r, meta_r, skipped = extract_record(record_id)

        X_parts.append(X_r)
        meta_parts.append(meta_r)
        boundary.extend(skipped)

        print(
            f"  [{k:2d}/{len(included)}] {record_id}: "
            f"{len(meta_r):5d} beats, boundary skipped {len(skipped)}"
        )

    X_all = np.concatenate(X_parts, axis=0)
    meta = pd.concat(meta_parts, ignore_index=True)

    assert len(X_all) == len(meta)

    meta["ds_set"] = np.where(meta["record_id"].isin(DS2), "DS2", "DS1")

    # --------------------------------------------------------
    # Validation selection (identical across variants because
    # record 201 is never eligible for validation).
    # --------------------------------------------------------

    val_records, val_score = select_validation_records(
        meta[meta["ds_set"] == "DS1"]
    )

    meta["split"] = "train"
    meta.loc[meta["record_id"].isin(val_records), "split"] = "validation"
    meta.loc[meta["ds_set"] == "DS2", "split"] = "test"

    print(f"\nValidation records (DS1 rule): {val_records}  score={val_score:.4f}")

    leakage = check_leakage(meta, variant)

    # --------------------------------------------------------
    # Model subset (N, S, V, F) and train-only RR preprocessing.
    # --------------------------------------------------------

    model_mask = meta["in_model"].to_numpy() == 1

    meta_m = meta[model_mask].reset_index(drop=True)
    X = X_all[model_mask]

    train_mask = (meta_m["split"] == "train").to_numpy()

    X_rr, X_rr_raw, rr_params = fit_and_apply_rr(meta_m, train_mask)

    if not np.isfinite(X).all():
        raise RuntimeError("ECG windows contain non-finite values.")

    # --------------------------------------------------------
    # Save NPZ (fixed-width strings, no pickled objects).
    # --------------------------------------------------------

    def s(col, width):
        return meta_m[col].astype(str).to_numpy(dtype=f"<U{width}")

    npz_path = OUTPUT_DIR / f"mitbih_v5a_r1_{variant}.npz"

    np.savez_compressed(
        npz_path,
        X=X,
        X_rr=X_rr,
        X_rr_raw=X_rr_raw,
        rr_feature_names=np.array(RR_FEATURES, dtype="<U32"),
        y=s("aami_label", 1),
        original_symbol=s("original_symbol", 2),
        split=s("split", 10),
        beat_uid=s("beat_uid", 16),
        record_id=s("record_id", 3),
        patient_id=s("patient_id", 20),
        annotation_sample=meta_m["annotation_sample"].to_numpy(np.int64),
        window_start=meta_m["window_start"].to_numpy(np.int64),
        morphology_excluded=meta_m["morphology_excluded"].to_numpy(np.uint8),
        class_names=np.array(MODEL_CLASSES, dtype="<U1"),
    )

    preprocessor = {
        "dataset": f"V5a-R1 ({variant})",
        "protocol": "de Chazal 2004 inter-patient, AAMI EC57 classes",
        "excluded_records": excluded,
        "validation_records": val_records,
        "validation_selection": {
            "method": "exhaustive DS1 subset search, DS1 labels only",
            "never_validation": sorted(NEVER_VALIDATION),
            "size_range": [VAL_MIN_RECORDS, VAL_MAX_RECORDS],
            "target_fraction": VAL_TARGET_FRACTION,
            "min_counts": VAL_MIN_COUNTS,
            "train_min_share": TRAIN_MIN_SHARE,
            "score": val_score,
        },
        "signal": {
            "lead": LEAD,
            "fs": FS,
            "window": [BEFORE_R, AFTER_R],
            "centre": "reference annotation sample",
            "baseline_median_filters_ms": list(BASELINE_WINDOWS_MS),
            "baseline_median_filters_samples": [
                odd_length(ms, FS) for ms in BASELINE_WINDOWS_MS
            ],
            "lowpass": {"type": "butterworth", "order": LOWPASS_ORDER,
                        "cutoff_hz": LOWPASS_HZ, "zero_phase": True},
        },
        "model_classes": MODEL_CLASSES,
        "rr_features": RR_FEATURES,
        "rr_preprocessing": {
            "imputation": "training median",
            "scaling": "standard (ddof=0)",
            "fit_split": "train",
            **rr_params,
        },
    }

    with open(OUTPUT_DIR / f"v5a_r1_{variant}_preprocessor.json", "w",
              encoding="utf-8") as fh:
        json.dump(preprocessor, fh, indent=2)

    # --------------------------------------------------------
    # Audit tables.
    # --------------------------------------------------------

    meta.to_csv(TABLE_DIR / f"{variant}_beat_metadata.csv", index=False)

    class_dist = (
        pd.crosstab(meta["split"], meta["aami_label"])
        .reindex(index=["train", "validation", "test"], columns=ALL_CLASSES,
                 fill_value=0)
    )
    class_dist["total_model_classes"] = class_dist[MODEL_CLASSES].sum(axis=1)
    class_dist.to_csv(TABLE_DIR / f"{variant}_class_distribution.csv")

    symbol_dist = (
        pd.crosstab([meta["aami_label"], meta["original_symbol"]],
                    meta["split"])
        .reindex(columns=["train", "validation", "test"], fill_value=0)
    )
    symbol_dist.to_csv(TABLE_DIR / f"{variant}_symbol_distribution.csv")

    record_audit = (
        pd.crosstab([meta["split"], meta["record_id"], meta["patient_id"]],
                    meta["aami_label"])
        .reindex(columns=ALL_CLASSES, fill_value=0)
        .reset_index()
    )
    record_audit["rr_episode_masked"] = record_audit["record_id"].map(
        meta.groupby("record_id")["rr_episode_mask"].sum())
    record_audit["morphology_excluded"] = record_audit["record_id"].map(
        meta.groupby("record_id")["morphology_excluded"].sum())
    record_audit.to_csv(TABLE_DIR / f"{variant}_record_audit.csv", index=False)

    pd.DataFrame(excluded).to_csv(
        TABLE_DIR / f"{variant}_excluded_records.csv", index=False)
    pd.DataFrame(boundary).to_csv(
        TABLE_DIR / f"{variant}_boundary_skipped_beats.csv", index=False)

    audit = {
        "variant": variant,
        "records_included": len(included),
        "beats_all_classes": int(len(meta)),
        "beats_model_classes": int(len(meta_m)),
        "q_beats_excluded_from_model": int((meta["aami_label"] == "Q").sum()),
        "boundary_skipped_beats": len(boundary),
        "split_beats_model": meta_m["split"].value_counts().to_dict(),
        "split_records": {
            sp: sorted(meta.loc[meta["split"] == sp, "record_id"].unique(),
                       key=int)
            for sp in ["train", "validation", "test"]
        },
        "rr_missing_percent_by_feature": {
            f: round(float(meta_m[f].isna().mean() * 100), 4)
            for f in RR_FEATURES
        },
        "leakage_checks": leakage,
    }

    with open(TABLE_DIR / f"{variant}_dataset_audit.json", "w",
              encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)

    # --------------------------------------------------------
    # Console report.
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("CLASS DISTRIBUTION (all beats; Q excluded from model)")
    print("=" * 70)
    print(class_dist.to_string())

    print("\nRecords per split:")
    for sp, recs in audit["split_records"].items():
        print(f"  {sp:10s} ({len(recs):2d}): {' '.join(recs)}")

    print(f"\nPatients in multiple splits: {leakage['patients_in_multiple_splits']}")
    print(f"Note: {leakage['patient_overlap_note']}")
    print("Leakage checks: PASSED")

    print(f"\nModel dataset: X={X.shape}  X_rr={X_rr.shape}")
    print(f"Saved: {npz_path}")
    print(f"Tables: {TABLE_DIR}")


if __name__ == "__main__":
    main()
