"""
Deterministic patient-grouped 5-fold partition of DS1 (V5a-R1 clean variant).

DS2 protection
  Rows are selected by record ID (DS1 list, record 201 excluded) BEFORE any
  label array is indexed; only DS1 rows are written to the CV input file.
  Every downstream CV script reads ONLY data/processed/v5a_r1_cv/
  ds1_clean_inputs.npz and therefore never sees a DS2 beat.

Fold algorithm (uses DS1 labels only, no randomness)
  1. Greedy initialisation: patients are ordered by their share of the rare
     classes (F, then S, then V; ties by patient ID) and each is placed in the
     fold where it causes the least over-filling of any class quota (1/K).
  2. Local search: single-patient moves and pairwise swaps are applied in a
     fixed order while they strictly reduce the cost.
  Cost = sum over folds and classes |fold share - 1/K|, plus a large penalty
  if any fold has fewer than MIN_PATIENTS patients.

Nested rotation (fixed): for held-out fold k, inner-validation fold is
(k + 1) mod K and the remaining K - 2 folds are used for model fitting
(approximately 60 % of DS1).

    python -m ai_engine.training.make_ds1_folds
"""

from pathlib import Path
from itertools import combinations
import json
import sys

import numpy as np
import pandas as pd

from ai_engine.training.build_v5a_r1_dataset import DS1, DS2


BASE_DIR = Path(__file__).resolve().parents[2]

SOURCE_NPZ = BASE_DIR / "data" / "processed" / "v5a_r1" / "mitbih_v5a_r1_clean.npz"

OUT_DIR = BASE_DIR / "data" / "processed" / "v5a_r1_cv"
TABLE_DIR = BASE_DIR / "research" / "tables" / "v5a_r1_cv"

OUT_NPZ = OUT_DIR / "ds1_clean_inputs.npz"

K = 5
MIN_PATIENTS = 4
CLASSES = ["N", "S", "V", "F"]

DS1_CLEAN = [r for r in DS1 if r != "201"]


def inner_fold(k):

    return (k + 1) % K


def fold_cost(assign, M, totals):

    shares = np.array([M[assign == k].sum(axis=0) for k in range(K)]) / totals
    sizes = np.bincount(assign, minlength=K)
    penalty = 10.0 if sizes.min() < MIN_PATIENTS else 0.0

    return float(np.abs(shares - 1.0 / K).sum() + penalty)


def build_folds(counts):

    patients = list(counts.index)
    M = counts[CLASSES].to_numpy(dtype=float)
    totals = M.sum(axis=0)

    rarity = (
        M[:, 3] / totals[3] + M[:, 1] / totals[1] + M[:, 2] / totals[2]
    )

    order = sorted(range(len(patients)), key=lambda i: (-rarity[i], patients[i]))

    assign = np.full(len(patients), -1)

    for i in order:

        best = None

        for k in range(K):

            trial = assign.copy()
            trial[i] = k
            placed = trial >= 0

            shares = np.array([
                M[placed & (trial == f)].sum(axis=0) for f in range(K)
            ]) / totals

            overfill = (np.clip(shares - 1.0 / K, 0, None)).sum()
            size_tiebreak = 0.001 * np.sum(trial[placed] == k)

            c = overfill + size_tiebreak

            if best is None or c < best[0]:
                best = (c, k)

        assign[i] = best[1]

    cost = fold_cost(assign, M, totals)
    improved = True

    while improved:

        improved = False

        for i, j in combinations(range(len(patients)), 2):
            if assign[i] == assign[j]:
                continue
            trial = assign.copy()
            trial[i], trial[j] = trial[j], trial[i]
            c = fold_cost(trial, M, totals)
            if c < cost - 1e-12:
                assign, cost, improved = trial, c, True

        for i in range(len(patients)):
            for k in range(K):
                if assign[i] == k:
                    continue
                trial = assign.copy()
                trial[i] = k
                c = fold_cost(trial, M, totals)
                if c < cost - 1e-12:
                    assign, cost, improved = trial, c, True

    return dict(zip(patients, assign.tolist())), cost


def main():

    if OUT_NPZ.exists():
        sys.exit(f"{OUT_NPZ} already exists; folds are fixed. Not overwriting.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    src = np.load(SOURCE_NPZ, allow_pickle=False)

    # Select DS1 rows by record ID before any label array is indexed.
    record_id = src["record_id"]
    keep = np.isin(record_id, DS1_CLEAN)

    if set(record_id[keep]) & set(DS2):
        raise RuntimeError("DS2 record in DS1 selection.")

    if set(record_id[keep]) != set(DS1_CLEAN):
        raise RuntimeError("Not all DS1 clean records present.")

    split = src["split"][keep]
    if set(split) - {"train", "validation"}:
        raise RuntimeError("Non-DS1 split label in DS1 selection.")

    data = {
        key: src[key][keep]
        for key in [
            "X", "X_rr_raw", "y", "original_symbol", "beat_uid", "record_id",
            "patient_id", "annotation_sample", "window_start",
            "morphology_excluded",
        ]
    }
    data["rr_feature_names"] = src["rr_feature_names"]
    data["class_names"] = src["class_names"]

    counts = (
        pd.crosstab(data["patient_id"], data["y"])
        .reindex(columns=CLASSES, fill_value=0)
        .sort_index()
    )
    counts.index.name = "patient_id"
    counts.columns.name = None

    folds, cost = build_folds(counts)

    data["fold"] = np.array(
        [folds[p] for p in data["patient_id"]], dtype=np.int64
    )

    np.savez_compressed(OUT_NPZ, **data)

    # --------------------------------------------------------
    # Audit tables
    # --------------------------------------------------------

    patient_records = (
        pd.DataFrame({"patient_id": data["patient_id"],
                      "record_id": data["record_id"]})
        .drop_duplicates()
        .groupby("patient_id")["record_id"]
        .apply(lambda s: " ".join(sorted(s, key=int)))
    )

    fold_table = counts.copy()
    fold_table.insert(0, "record_ids", patient_records)
    fold_table.insert(0, "fold", [folds[p] for p in fold_table.index])
    fold_table = fold_table.reset_index().sort_values(["fold", "patient_id"])
    fold_table.to_csv(TABLE_DIR / "ds1_folds.csv", index=False)

    totals = counts.sum()

    audit_rows = []
    for k in range(K):
        sub = fold_table[fold_table["fold"] == k]
        row = {"fold": k, "n_patients": len(sub),
               "records": " ".join(sub["record_ids"])}
        for c in CLASSES:
            row[c] = int(sub[c].sum())
            row[f"{c}_share"] = round(float(sub[c].sum() / totals[c]), 4)
        row["total"] = int(sub[CLASSES].to_numpy().sum())
        audit_rows.append(row)
    fold_audit = pd.DataFrame(audit_rows)
    fold_audit.to_csv(TABLE_DIR / "fold_audit.csv", index=False)

    rot_rows = []
    for k in range(K):
        roles = {
            "fit": [f for f in range(K) if f not in (k, inner_fold(k))],
            "inner_validation": [inner_fold(k)],
            "held_out": [k],
        }
        for role, fs in roles.items():
            sub = fold_table[fold_table["fold"].isin(fs)]
            row = {"outer_fold": k, "role": role,
                   "folds": " ".join(map(str, fs)),
                   "n_patients": len(sub)}
            for c in CLASSES:
                row[c] = int(sub[c].sum())
            row["total"] = int(sub[CLASSES].to_numpy().sum())
            row["fraction_of_ds1"] = round(row["total"] / int(totals.sum()), 4)
            rot_rows.append(row)
    rotation = pd.DataFrame(rot_rows)
    rotation.to_csv(TABLE_DIR / "rotation_audit.csv", index=False)

    config = {
        "source": SOURCE_NPZ.relative_to(BASE_DIR).as_posix(),
        "ds1_records_used": DS1_CLEAN,
        "excluded_from_ds1": {"201": "same subject as DS2 record 202"},
        "k": K,
        "min_patients_per_fold": MIN_PATIENTS,
        "algorithm": "greedy rare-class-first initialisation + deterministic "
                     "move/swap local search; DS1 labels only",
        "final_cost": cost,
        "rotation": "held-out k, inner validation (k+1) mod 5, fit = rest",
        "fit_fraction_note": "about 60% of DS1 used for model fitting per "
                             "rotation; not conventional 80/20 5-fold CV",
        "patient_to_fold": folds,
    }
    with open(TABLE_DIR / "folds_config.json", "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)

    # --------------------------------------------------------
    # Leakage assertions
    # --------------------------------------------------------

    per_patient = pd.Series(data["fold"]).groupby(data["patient_id"]).nunique()
    assert (per_patient == 1).all(), "Patient split across folds"
    per_record = pd.Series(data["fold"]).groupby(data["record_id"]).nunique()
    assert (per_record == 1).all(), "Record split across folds"
    assert len(np.unique(data["beat_uid"])) == len(data["beat_uid"])

    print("=" * 70)
    print("DS1 PATIENT-GROUPED FOLDS (clean variant)")
    print("=" * 70)
    print(f"DS1 beats: {len(data['y'])}   patients: {counts.shape[0]}   "
          f"cost: {cost:.4f}")
    print("\nFold composition:")
    print(fold_audit[["fold", "n_patients", "records", *CLASSES, "total"]]
          .to_string(index=False))
    print("\nNested rotation (fit / inner_validation / held_out):")
    print(rotation.to_string(index=False))
    print("\nEach patient in exactly one fold: PASSED")
    print(f"Saved: {OUT_NPZ}")
    print(f"Tables: {TABLE_DIR}")


if __name__ == "__main__":
    main()
