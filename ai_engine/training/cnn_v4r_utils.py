"""
CNN V4R helpers (no PyTorch needed).

V4R = CNN V4 made more robust to new patients.

Why: on the DS1 / DS2 test set, CNN V4 calls about 1,900
normal beats of record 213 "V" and about 600 "F", and 305
normal beats of record 117 "V". Record 213 is a TEST record,
so nothing here is tuned on it. Every choice is made on DS1
only (training records, validation records and DS1 patient
cross-validation).

This file holds the plain numpy / pandas parts so they can be
unit tested without PyTorch:

- beat preprocessing (per-beat baseline centering / scaling)
- train-time augmentation (amplitude, baseline, noise, shift)
- class weights
- per-patient "normal beat false alarm" table
- DS1 cross-validation fold roles
- the variant selection rule (fixed before any run)
"""

import numpy as np
import pandas as pd


# ============================================================
# 1. VARIANTS
# ============================================================

# beat_norm:
#   "global"       = same as V4 (one train mean / std for all beats)
#   "center"       = remove each beat's own median first
#                    (removes the record's baseline offset)
#   "center_scale" = also divide each beat by its own spread
#                    (removes the record's amplitude scale)
# augment:      random amplitude, baseline, noise and shift
#               during training only
# weight_power: class weight = (total / count) ** power
#               V4 uses 0.5 (square root). 0.25 is milder,
#               so normal beats are pushed away less.

VARIANTS = {

    "v4_baseline": {
        "beat_norm": "global",
        "augment": False,
        "weight_power": 0.5,
    },

    "center_aug": {
        "beat_norm": "center",
        "augment": True,
        "weight_power": 0.5,
    },

    "center_scale_aug": {
        "beat_norm": "center_scale",
        "augment": True,
        "weight_power": 0.5,
    },

    "center_aug_mild_weights": {
        "beat_norm": "center",
        "augment": True,
        "weight_power": 0.25,
    },
}

# Order used when two variants tie (simplest first).
VARIANT_ORDER = list(VARIANTS.keys())

CLASS_NAMES = ["N", "S", "V", "F"]

# Final models: one per seed. The test result is the average
# of their probabilities (ensemble) plus mean +/- SD per seed.
FINAL_SEEDS = [42, 7, 2026]

# Augmentation strength (in normalized units, train std = 1).
AUGMENT = {
    "scale_min": 0.7,
    "scale_max": 1.4,
    "offset_sd": 0.2,
    "drift_sd": 0.3,
    "noise_sd": 0.03,
    "max_shift": 8,
}

# Selection rule (written down before any run):
# 1. Highest mean pooled out-of-fold Macro F1 on DS1.
# 2. Variants within TIE_MARGIN of the best count as equal;
#    among them pick the lowest worst-patient normal false
#    alarm rate (N called V or F).
# 3. If still equal, the simpler variant (VARIANT_ORDER).
TIE_MARGIN = 0.01


# ============================================================
# 2. BEAT PREPROCESSING
# ============================================================

def center_beats(X):

    """Subtract each beat's own median (baseline offset)."""

    X = np.asarray(X, dtype=np.float32)

    return X - np.median(X, axis=1, keepdims=True)


def scale_beats(X, eps=1e-3):

    """Divide each beat by its own standard deviation."""

    X = np.asarray(X, dtype=np.float32)

    spread = X.std(axis=1, keepdims=True)

    return X / np.maximum(spread, eps)


def preprocess_beats(X, beat_norm):

    """Per-beat step. Uses no labels and no other beats."""

    if beat_norm == "global":
        return np.asarray(X, dtype=np.float32)

    if beat_norm == "center":
        return center_beats(X)

    if beat_norm == "center_scale":
        return scale_beats(center_beats(X))

    raise ValueError(f"Unknown beat_norm: {beat_norm}")


def fit_global_norm(X_train):

    """Mean and std from training beats only."""

    mean = float(np.mean(X_train))
    std = float(np.std(X_train))

    if std < 1e-8:
        raise ValueError("Training standard deviation is too small.")

    return {"mean": mean, "std": std}


def apply_global_norm(X, norm):

    return (
        (np.asarray(X, dtype=np.float32) - norm["mean"])
        / norm["std"]
    ).astype(np.float32)


# ============================================================
# 3. AUGMENTATION (training only)
# ============================================================

def augment_batch(X, rng, settings=AUGMENT):

    """
    Random changes a new patient could show:
    bigger / smaller beats, baseline offset and slope,
    small noise, and a small R-peak shift (XQRS timing).

    X: [beats, time] in normalized units. Returns a new array.
    """

    X = np.asarray(X, dtype=np.float32)

    n, length = X.shape

    scale = np.exp(
        rng.uniform(
            np.log(settings["scale_min"]),
            np.log(settings["scale_max"]),
            size=(n, 1)
        )
    )

    offset = rng.normal(0.0, settings["offset_sd"], size=(n, 1))

    ramp = np.linspace(-0.5, 0.5, length)[None, :]

    drift = rng.normal(0.0, settings["drift_sd"], size=(n, 1)) * ramp

    noise = rng.normal(0.0, settings["noise_sd"], size=(n, length))

    out = X * scale + offset + drift + noise

    # Shift each beat left or right, repeating the edge value.
    max_shift = int(settings["max_shift"])

    if max_shift > 0:

        shifts = rng.integers(-max_shift, max_shift + 1, size=n)

        index = np.arange(length)[None, :] - shifts[:, None]
        index = np.clip(index, 0, length - 1)

        out = np.take_along_axis(out, index, axis=1)

    return out.astype(np.float32)


# ============================================================
# 4. CLASS WEIGHTS
# ============================================================

def class_weights(counts, power=0.5):

    """weight = (total / count) ** power, scaled to mean 1."""

    counts = np.asarray(counts, dtype=np.float64)

    if np.any(counts <= 0):
        raise ValueError(f"A class has no training beats: {counts}")

    weights = (counts.sum() / counts) ** power

    return weights / weights.mean()


# ============================================================
# 5. NORMAL BEAT FALSE ALARMS PER RECORD
# ============================================================

def normal_false_alarms(records, y_true, y_pred, class_names=CLASS_NAMES):

    """
    For each record: how many normal beats were called V or F.
    This is the record 213 failure, measured on any record.
    """

    n_id = class_names.index("N")
    v_id = class_names.index("V")
    f_id = class_names.index("F")

    df = pd.DataFrame({
        "record": np.asarray(records).astype(str),
        "y_true": np.asarray(y_true),
        "y_pred": np.asarray(y_pred),
    })

    normal = df[df["y_true"] == n_id]

    table = normal.groupby("record").agg(
        N_beats=("y_true", "size"),
        N_to_V=("y_pred", lambda s: int((s == v_id).sum())),
        N_to_F=("y_pred", lambda s: int((s == f_id).sum())),
    ).reset_index()

    table["false_alarm_rate"] = (
        (table["N_to_V"] + table["N_to_F"]) / table["N_beats"]
    )

    return table.sort_values(
        "false_alarm_rate", ascending=False
    ).reset_index(drop=True)


# ============================================================
# 6. DS1 CROSS-VALIDATION ROLES
# ============================================================

def inner_fold(k, n_folds=5):

    return (k + 1) % n_folds


def cv_role_masks(fold, k, n_folds=5):

    """
    Same rotation as run_v5a_r1_cv.py:
    held-out = fold k, inner validation = fold k+1, fit = rest.
    Beats with fold -1 (not in any fold) are in no role.
    """

    fold = np.asarray(fold)

    return {
        "fit": (fold >= 0) & (fold != k) & (fold != inner_fold(k, n_folds)),
        "inner_validation": fold == inner_fold(k, n_folds),
        "held_out": fold == k,
    }


def record_to_fold(folds_df):

    """record id -> fold, from ds1_folds.csv."""

    mapping = {}

    for _, row in folds_df.iterrows():

        for record in str(row["record_ids"]).split(";"):

            record = record.strip()

            if record:
                mapping[record] = int(row["fold"])

    return mapping


# ============================================================
# 7. SELECTION RULE
# ============================================================

def choose_variant(summary, tie_margin=TIE_MARGIN, order=VARIANT_ORDER):

    """
    summary: one row per variant with columns
    variant, macro_f1, worst_patient_false_alarm
    (both are means over CV seeds).
    """

    summary = summary.copy()

    best = summary["macro_f1"].max()

    close = summary[summary["macro_f1"] >= best - tie_margin].copy()

    close["order"] = close["variant"].map(
        {name: i for i, name in enumerate(order)}
    )

    close = close.sort_values(
        ["worst_patient_false_alarm", "order"]
    )

    return str(close.iloc[0]["variant"])


# ============================================================
# 8. TEST REPORT (after the final models are fixed)
# ============================================================

# Records named in the V4 error analysis. They are only
# reported here; nothing is chosen from them.
REPORT_RECORDS = ["213", "117"]


def headline_metrics(predictions, class_names=CLASS_NAMES):

    """
    predictions: DataFrame with record, true_label and
    predicted_label (as letters). Returns one dict of numbers
    for the V4 vs V4R table.
    """

    df = predictions.copy()
    df["record"] = df["record"].astype(str)

    t = df["true_label"].astype(str).to_numpy()
    p = df["predicted_label"].astype(str).to_numpy()

    row = {"beats": len(df), "accuracy": float((t == p).mean())}

    f1_values = []

    for name in class_names:

        tp = int(((t == name) & (p == name)).sum())
        se = tp / max(int((t == name).sum()), 1)
        ppv = tp / max(int((p == name).sum()), 1)
        f1 = 2 * se * ppv / (se + ppv) if (se + ppv) > 0 else 0.0

        row[f"{name}_Se"] = se
        row[f"{name}_+P"] = ppv
        row[f"{name}_F1"] = f1

        f1_values.append(f1)

    row["macro_f1"] = float(np.mean(f1_values))

    normal = t == "N"

    row["all_N_to_V"] = int((normal & (p == "V")).sum())
    row["all_N_to_F"] = int((normal & (p == "F")).sum())

    for record in REPORT_RECORDS:

        r = normal & (df["record"].to_numpy() == record)

        row[f"rec{record}_N_beats"] = int(r.sum())
        row[f"rec{record}_N_to_V"] = int((r & (p == "V")).sum())
        row[f"rec{record}_N_to_F"] = int((r & (p == "F")).sum())

    return row
