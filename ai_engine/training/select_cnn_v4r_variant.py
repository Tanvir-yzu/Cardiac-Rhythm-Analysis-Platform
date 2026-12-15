"""
CNN V4R - pick the fix on DS1 only (patient cross-validation).

Why this step exists
--------------------
Record 213 is a DS2 test record. If we tried fixes and kept the
one that looks best on 213, the test score would no longer be an
honest estimate for new patients (test-set leakage).

So each variant is compared with 5-fold patient cross-validation
inside DS1, using the same folds as the V5a-R1 CV
(research/tables/v5a_r1_cv/ds1_folds.csv):

  held-out fold k   -> scored
  fold (k+1) mod 5  -> picks the best epoch
  other 3 folds     -> training

No DS2 beat is loaded by this script.

Scores per variant (pooled over the 5 held-out folds):
- Macro F1 (N, S, V, F)
- worst-patient normal false alarm rate: for each held-out DS1
  patient, the share of normal beats called V or F; the worst
  patient is the record-213-type failure, measured on DS1.

The rule that picks the winner is in cnn_v4r_utils.choose_variant
and was fixed before any run.

Run (Windows, from the repo folder):
    python ai_engine\\training\\select_cnn_v4r_variant.py

Options:
    --variants center_aug center_scale_aug   (default: all)
    --seeds 0 1                              (default: 0)
    --folds 0 1                              (default: 0-4)
    --max-epochs 40 --patience 8

Finished runs are skipped, so you can stop and run it again.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from ai_engine.preprocessing.splits import DS2_RECORDS
from ai_engine.training.cnn_v4r_core import (
    DEVICE,
    load_beats,
    load_model,
    macro_f1,
    predict_proba,
    prepare_inputs,
    train_model,
)
from ai_engine.training.cnn_v4r_utils import (
    CLASS_NAMES,
    TIE_MARGIN,
    VARIANTS,
    choose_variant,
    cv_role_masks,
    normal_false_alarms,
    record_to_fold,
)

FOLDS_FILE = BASE_DIR / "research" / "tables" / "v5a_r1_cv" / "ds1_folds.csv"

OUT_DIR = BASE_DIR / "research" / "tables" / "cnn_v4r_selection"
RUN_DIR = OUT_DIR / "runs"

N_FOLDS = 5


def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(N_FOLDS)))
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)

    return parser.parse_args()


def load_ds1():

    data = load_beats(splits=("train", "validation"))

    if np.isin(data["records"], DS2_RECORDS).any():
        raise RuntimeError("A DS2 (test) record reached the selection step.")

    folds_df = pd.read_csv(FOLDS_FILE, dtype={"record_ids": str})
    mapping = record_to_fold(folds_df)

    data["fold"] = np.array(
        [mapping.get(r, -1) for r in data["records"]], dtype=np.int64
    )

    unused = sorted(set(data["records"][data["fold"] < 0]))

    print(f"DS1 beats: {len(data['y']):,}")
    print(f"Records not in any fold (not used here): {unused}")

    return data


def run_one(data, variant, seed, k, args):

    path = RUN_DIR / f"{variant}_seed{seed}_fold{k}.csv"

    if path.exists():
        print(f"[skip] {path.name} already done")
        return

    masks = cv_role_masks(data["fold"], k, N_FOLDS)

    X_fit, norm = prepare_inputs(data["X"][masks["fit"]], variant)
    X_val, _ = prepare_inputs(data["X"][masks["inner_validation"]], variant, norm)
    X_out, _ = prepare_inputs(data["X"][masks["held_out"]], variant, norm)

    y_fit = data["y"][masks["fit"]]
    y_val = data["y"][masks["inner_validation"]]
    y_out = data["y"][masks["held_out"]]

    if np.bincount(y_fit, minlength=len(CLASS_NAMES)).min() == 0:
        raise ValueError(f"Fold {k}: a class has no training beats.")

    state, info, _ = train_model(
        X_fit, y_fit, X_val, y_val, variant, seed,
        max_epochs=args.max_epochs, patience=args.patience,
        log_prefix=f"{variant} seed{seed} fold{k} | ",
    )

    proba = predict_proba(load_model(state), X_out)

    out = pd.DataFrame({
        "record": data["records"][masks["held_out"]],
        "y_true": y_out,
        "y_pred": proba.argmax(axis=1),
        "best_epoch": info["best_epoch"],
        "inner_val_macro_f1": info["best_val_macro_f1"],
    })

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)

    print(f"Saved {path.name} | held-out macro F1 {macro_f1(y_out, out['y_pred']):.4f}")


def found_seeds():

    seeds = set()

    for f in RUN_DIR.glob("*_seed*_fold*.csv"):
        seeds.add(int(f.stem.split("_seed")[1].split("_fold")[0]))

    return sorted(seeds)


def summarize(variants):

    seeds = found_seeds()

    rows = []
    patient_tables = []

    for variant in variants:

        for seed in seeds:

            files = [RUN_DIR / f"{variant}_seed{seed}_fold{k}.csv" for k in range(N_FOLDS)]

            if not all(f.exists() for f in files):
                continue

            pooled = pd.concat(
                [pd.read_csv(f, dtype={"record": str}) for f in files],
                ignore_index=True,
            )

            alarms = normal_false_alarms(pooled["record"], pooled["y_true"], pooled["y_pred"])
            alarms.insert(0, "seed", seed)
            alarms.insert(0, "variant", variant)
            patient_tables.append(alarms)

            row = {
                "variant": variant,
                "seed": seed,
                "macro_f1": macro_f1(pooled["y_true"], pooled["y_pred"]),
                "worst_patient_false_alarm": float(alarms["false_alarm_rate"].max()),
                "worst_patient": str(alarms.iloc[0]["record"]),
                "mean_patient_false_alarm": float(alarms["false_alarm_rate"].mean()),
            }

            for i, name in enumerate(CLASS_NAMES):
                tp = int(((pooled["y_true"] == i) & (pooled["y_pred"] == i)).sum())
                row[f"{name}_Se"] = tp / max(int((pooled["y_true"] == i).sum()), 1)
                row[f"{name}_+P"] = tp / max(int((pooled["y_pred"] == i).sum()), 1)

            rows.append(row)

    if not rows:
        print("No complete variant yet (all 5 folds needed).")
        return

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT_DIR / "cv_per_seed.csv", index=False)
    pd.concat(patient_tables).to_csv(OUT_DIR / "cv_per_patient_false_alarms.csv", index=False)

    summary = per_seed.groupby("variant").agg(
        seeds=("seed", "size"),
        macro_f1=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"),
        worst_patient_false_alarm=("worst_patient_false_alarm", "mean"),
        mean_patient_false_alarm=("mean_patient_false_alarm", "mean"),
        V_plus_P=("V_+P", "mean"),
        F_Se=("F_Se", "mean"),
        S_Se=("S_Se", "mean"),
    ).reset_index()

    summary.to_csv(OUT_DIR / "cv_summary.csv", index=False)

    print("\n========== DS1 CROSS-VALIDATION ==========")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    missing = [v for v in VARIANTS if v not in set(summary["variant"])]

    if missing:
        print(f"\nNot complete yet: {missing}. No variant picked.")
        return

    selected = choose_variant(summary)

    result = {
        "selected_variant": selected,
        "settings": VARIANTS[selected],
        "rule": (
            "highest mean pooled out-of-fold Macro F1 on DS1; variants within "
            f"{TIE_MARGIN} of the best are equal, then lowest worst-patient "
            "normal false alarm rate, then the simpler variant"
        ),
        "seeds": sorted(set(per_seed["seed"].tolist())),
        "uses_test_data": False,
    }

    with open(OUT_DIR / "selected_variant.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nSelected variant: {selected}")
    print(f"Saved: {OUT_DIR / 'selected_variant.json'}")
    print("\nNext step:")
    print("python ai_engine\\training\\train_cnn_v4r.py")


def main():

    args = parse_args()

    for v in args.variants:
        if v not in VARIANTS:
            raise ValueError(f"Unknown variant {v}. Choose from {list(VARIANTS)}")

    print("=" * 70)
    print("CNN V4R - VARIANT SELECTION ON DS1 (no test data)")
    print("=" * 70)
    print(f"Device: {DEVICE}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_ds1()

    for variant in args.variants:
        for seed in args.seeds:
            for k in args.folds:
                run_one(data, variant, seed, k, args)

    summarize(list(VARIANTS))


if __name__ == "__main__":
    main()
