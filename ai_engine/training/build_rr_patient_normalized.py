"""
Patient-normalised RR features for DS1 (V5a-R1 CV experiment, arm "patnorm").

Baseline estimate B_i for beat i (label-free, causal)
  RR_j      : interval between annotated beats j and j+1 (ms).
  valid_j   : RR_j not overlapping an annotated episode and within
              [200, 6000] ms (identical validity rules to V5a-R1).
  p_j       : (RR_{j-1} + RR_j) / 2 for consecutive valid intervals,
              available at the time of beat j+1 (end of RR_j).
  B_i       : median of all p_j available STRICTLY BEFORE beat i and no more
              than 300 s before beat i. The current beat's own pre-RR is
              therefore never part of its baseline.
  B_i is NaN when fewer than 3 pairs are available (first beats of a
  record); the CV runner imputes it with the training-fold median.

Features (5, same dimensionality as V5a-R1):
  1 log(pre_RR / B)            causal
  2 log(post_RR / B)           needs the next R peak
  3 log(local_median_RR / B)   causal (median of previous 10 valid RR)
  4 pre_RR / local_median_RR   identical to V5a-R1 feature 4
  5 post_RR / pre_RR           identical to V5a-R1 feature 5 (next R peak)

Inputs : data/processed/v5a_r1_cv/ds1_clean_inputs.npz (DS1 rows only)
         MIT-BIH annotation files of DS1 records only.
Output : data/processed/v5a_r1_cv/rr_patient_normalized_ds1.npz

    python -m ai_engine.training.build_rr_patient_normalized
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import wfdb

from ai_engine.training.build_annotation_rr_features_v2 import (
    get_rr_features,
    load_episodes,
)
from ai_engine.training.build_v5a_r1_dataset import (
    BEAT_SYMBOLS,
    DS2,
    FS,
)


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "raw" / "mitdb"
CV_DIR = BASE_DIR / "data" / "processed" / "v5a_r1_cv"
TABLE_DIR = BASE_DIR / "research" / "tables" / "v5a_r1_cv"

INPUT_NPZ = CV_DIR / "ds1_clean_inputs.npz"
OUTPUT_NPZ = CV_DIR / "rr_patient_normalized_ds1.npz"

WINDOW_S = 300.0
MIN_PAIRS = 3

FEATURE_NAMES = [
    "log_pre_rr_over_baseline",
    "log_post_rr_over_baseline",
    "log_local_median_rr_over_baseline",
    "pre_rr_ratio",
    "post_rr_ratio",
]


# ============================================================
# CORE COMPUTATION (pure function of beat positions)
# ============================================================

def _log_ratio(a, b):

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    out = np.full(a.shape, np.nan)
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    out[ok] = np.log(a[ok] / b[ok])

    return out


def compute_features(beat_samples, episodes, fs=FS):
    """
    Return per-beat features from annotated beat positions only.
    Class symbols are never passed in.
    """

    beat_samples = np.asarray(beat_samples, dtype=np.int64)
    n = len(beat_samples)

    rr = get_rr_features(beat_samples, episodes, fs)

    pre_mask = (rr["pre_episode_mask"] | rr["pre_out_of_range"]).astype(bool)
    post_mask = (rr["post_episode_mask"] | rr["post_out_of_range"]).astype(bool)

    pre_ms = np.where(pre_mask, np.nan, rr["pre_rr_ms"]).astype(np.float64)
    post_ms = np.where(post_mask, np.nan, rr["post_rr_ms"]).astype(np.float64)
    local_ms = rr["local_median_rr_ms"].astype(np.float64)

    pre_ratio = np.where(pre_mask, np.nan, rr["pre_rr_ratio"]).astype(np.float64)
    post_ratio = np.where(post_mask, np.nan, rr["post_rr_ratio"]).astype(np.float64)

    # Interval j (between beats j and j+1) == pre-RR of beat j+1.
    interval_ms = rr["pre_rr_ms"][1:].astype(np.float64)
    interval_valid = ~pre_mask[1:] & np.isfinite(interval_ms)

    pair_val = []
    pair_time = []

    for j in range(1, n - 1):
        if interval_valid[j - 1] and interval_valid[j]:
            pair_val.append(0.5 * (interval_ms[j - 1] + interval_ms[j]))
            pair_time.append(beat_samples[j + 1])

    pair_val = np.asarray(pair_val, dtype=np.float64)
    pair_time = np.asarray(pair_time, dtype=np.int64)

    window = int(round(WINDOW_S * fs))

    baseline = np.full(n, np.nan)
    n_pairs = np.zeros(n, dtype=np.int64)

    for i in range(n):
        lo = np.searchsorted(pair_time, beat_samples[i] - window, side="left")
        hi = np.searchsorted(pair_time, beat_samples[i], side="left")
        n_pairs[i] = hi - lo
        if n_pairs[i] >= MIN_PAIRS:
            baseline[i] = float(np.median(pair_val[lo:hi]))

    features = np.column_stack([
        _log_ratio(pre_ms, baseline),
        _log_ratio(post_ms, baseline),
        _log_ratio(local_ms, baseline),
        pre_ratio,
        post_ratio,
    ])

    return {
        "features": features,
        "baseline_ms": baseline,
        "n_pairs": n_pairs,
        "history_s": beat_samples / float(fs),
        "log_pre_rr": _log_ratio(pre_ms, np.ones(n)),
        "log_post_rr": _log_ratio(post_ms, np.ones(n)),
        "log_local_median_rr": _log_ratio(local_ms, np.ones(n)),
    }


def beats_from_annotation(annotation):

    items = sorted(
        (int(s), str(sym))
        for s, sym in zip(annotation.sample, annotation.symbol)
        if sym in BEAT_SYMBOLS
    )

    return np.array([s for s, _ in items], dtype=np.int64)


def record_features(record_id, annotation=None):

    if record_id in DS2:
        raise RuntimeError(f"DS2 record {record_id} requested (protected).")

    if annotation is None:
        annotation = wfdb.rdann(str(DATA_DIR / record_id), "atr")

    episodes, _ = load_episodes(annotation)
    samples = beats_from_annotation(annotation)

    out = compute_features(samples, episodes, FS)
    out["beat_samples"] = samples

    return out


# ============================================================
# MAIN
# ============================================================

def main():

    if OUTPUT_NPZ.exists():
        sys.exit(f"{OUTPUT_NPZ} exists; not overwriting.")

    d = np.load(INPUT_NPZ, allow_pickle=False)

    beat_uid = d["beat_uid"]
    record_id = d["record_id"]
    ann_sample = d["annotation_sample"]
    X_rr_raw = d["X_rr_raw"].astype(np.float64)

    if set(record_id) & set(DS2):
        raise RuntimeError("DS2 rows present in CV input.")

    n = len(beat_uid)
    feats = np.full((n, 5), np.nan)
    baseline = np.full(n, np.nan)
    n_pairs = np.zeros(n, dtype=np.int64)
    history = np.zeros(n)
    recomputed = np.full((n, 3), np.nan)

    for r in sorted(set(record_id), key=int):

        out = record_features(r)
        pos = {int(s): k for k, s in enumerate(out["beat_samples"])}

        rows = np.where(record_id == r)[0]
        idx = np.array([pos[int(s)] for s in ann_sample[rows]])

        feats[rows] = out["features"][idx]
        baseline[rows] = out["baseline_ms"][idx]
        n_pairs[rows] = out["n_pairs"][idx]
        history[rows] = out["history_s"][idx]
        recomputed[rows, 0] = out["log_pre_rr"][idx]
        recomputed[rows, 1] = out["log_post_rr"][idx]
        recomputed[rows, 2] = out["log_local_median_rr"][idx]

    # Alignment with the V5a-R1 baseline features (same beats, same rules).
    for k in range(3):
        a, b = recomputed[:, k], X_rr_raw[:, k]
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN pattern f{k}"
        ok = ~np.isnan(a)
        assert np.allclose(a[ok], b[ok], atol=1e-5), f"value mismatch f{k}"

    for k in (3, 4):
        a, b = feats[:, k], X_rr_raw[:, k]
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN pattern f{k}"
        ok = ~np.isnan(a)
        assert np.allclose(a[ok], b[ok], atol=1e-5), f"value mismatch f{k}"

    np.savez_compressed(
        OUTPUT_NPZ,
        beat_uid=beat_uid,
        X_rr_raw=feats.astype(np.float32),
        rr_feature_names=np.array(FEATURE_NAMES, dtype="<U40"),
        baseline_ms=baseline.astype(np.float32),
        n_pairs=n_pairs,
        history_s=history.astype(np.float32),
    )

    # Audit (DS1 only).
    full = history >= WINDOW_S
    audit = pd.DataFrame({
        "record_id": record_id,
        "baseline_ms": baseline,
        "full_history": full,
    }).groupby("record_id").agg(
        beats=("baseline_ms", "size"),
        baseline_missing=("baseline_ms", lambda s: int(s.isna().sum())),
        baseline_median_ms=("baseline_ms", "median"),
        baseline_p05_ms=("baseline_ms", lambda s: s.quantile(0.05)),
        baseline_p95_ms=("baseline_ms", lambda s: s.quantile(0.95)),
        beats_with_full_300s_history=("full_history", "sum"),
    )
    audit = audit.loc[sorted(audit.index, key=int)].round(1)
    audit.to_csv(TABLE_DIR / "patnorm_baseline_audit.csv")

    summary = {
        "window_s": WINDOW_S,
        "min_pairs": MIN_PAIRS,
        "beats": int(n),
        "baseline_missing": int(np.isnan(baseline).sum()),
        "beats_with_full_history": int(full.sum()),
        "feature_missing_percent": {
            name: round(float(np.isnan(feats[:, k]).mean() * 100), 4)
            for k, name in enumerate(FEATURE_NAMES)
        },
    }
    with open(TABLE_DIR / "patnorm_feature_summary.json", "w",
              encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("=" * 70)
    print("PATIENT-NORMALISED RR FEATURES (DS1 only)")
    print("=" * 70)
    print(json.dumps(summary, indent=2))
    print("\nPer-record baseline audit:")
    print(audit.to_string())
    print("\nAlignment with V5a-R1 features 1-5: PASSED")
    print(f"Saved: {OUTPUT_NPZ}")


if __name__ == "__main__":
    main()
