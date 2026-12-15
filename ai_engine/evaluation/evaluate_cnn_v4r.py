"""
CNN V4R - final test on DS2 (run once, after training).

Loads the models of all seeds from train_cnn_v4r.py, scores the
DS2 test set and writes:

- per-seed results and mean +/- SD over seeds
- the ensemble result (average probability of the seeds)
- AAMI report, confusion matrix, per-beat predictions and
  errors by record for the ensemble
- a V4 vs V4R table (macro F1, V +P, F, records 213 and 117)

Nothing here changes the models; the test set only scores them.

Run (Windows, from the repo folder):
    python ai_engine\\evaluation\\evaluate_cnn_v4r.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from ai_engine.evaluation.metrics import aami_summary, errors_by_record
from ai_engine.training.cnn_v4r_core import (
    DEVICE,
    load_beats,
    load_model,
    predict_proba,
    prepare_inputs,
)
from ai_engine.training.cnn_v4r_utils import (
    CLASS_NAMES,
    FINAL_SEEDS,
    headline_metrics,
)
from ai_engine.training import train_cnn_v4r

MODEL_DIR = BASE_DIR / "model_artifacts" / "cnn_v4r"
TABLE_DIR = BASE_DIR / "research" / "tables" / "cnn_v4r"

V4_PREDICTIONS = (
    BASE_DIR / "research" / "tables" / "cnn_v4_ds1_ds2_test_predictions.csv"
)


def prediction_frame(data, proba):

    df = pd.DataFrame({
        "record": data["records"],
        "r_peak_sample": data["r_peak_samples"],
        "true_label": np.asarray(CLASS_NAMES)[data["y"]],
        "predicted_label": np.asarray(CLASS_NAMES)[proba.argmax(axis=1)],
    })

    df["correct"] = df["true_label"] == df["predicted_label"]

    for i, name in enumerate(CLASS_NAMES):
        df[f"prob_{name}"] = proba[:, i].round(6)

    return df


def main():

    print("=" * 70)
    print("CNN V4R - FINAL TEST EVALUATION (DS2)")
    print("=" * 70)
    print(f"Device: {DEVICE}")

    variant = train_cnn_v4r.chosen_variant()

    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    # Training normalization is fitted again and checked
    # against each checkpoint.
    train = load_beats(splits=("train",))
    _, norm = prepare_inputs(train["X"], variant)

    test = load_beats(splits=("test",))
    X_test, _ = prepare_inputs(test["X"], variant, norm)

    print(f"Test beats: {len(test['y']):,}")

    seed_rows = []
    probas = []

    for seed in FINAL_SEEDS:

        path = MODEL_DIR / f"cnn_v4r_{variant}_seed{seed}.pth"

        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run train_cnn_v4r.py first."
            )

        checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)

        if checkpoint["class_names"] != CLASS_NAMES:
            raise ValueError("Class order in checkpoint does not match.")

        if checkpoint["variant"] != variant:
            raise ValueError(f"{path.name} was trained as {checkpoint['variant']}.")

        saved = checkpoint["normalization"]

        if not (
            np.isclose(saved["mean"], norm["mean"], rtol=1e-5, atol=1e-6)
            and np.isclose(saved["std"], norm["std"], rtol=1e-5, atol=1e-6)
        ):
            raise ValueError(f"Normalization mismatch in {path.name}.")

        proba = predict_proba(load_model(checkpoint["model_state_dict"]), X_test)
        probas.append(proba)

        row = headline_metrics(prediction_frame(test, proba))
        row = {"seed": seed, "best_epoch": checkpoint["epoch"], **row}
        seed_rows.append(row)

        print(
            f"Seed {seed}: macro F1 {row['macro_f1']:.4f} | "
            f"V +P {row['V_+P']:.4f} | 213 N->V {row['rec213_N_to_V']}"
        )

    per_seed = pd.DataFrame(seed_rows)
    per_seed.to_csv(TABLE_DIR / "cnn_v4r_test_per_seed.csv", index=False)

    # --------------------------------------------------------
    # ENSEMBLE
    # --------------------------------------------------------

    ensemble_proba = np.mean(probas, axis=0)
    predictions = prediction_frame(test, ensemble_proba)

    predictions.to_csv(TABLE_DIR / "cnn_v4r_test_predictions.csv", index=False)

    errors_by_record(predictions, CLASS_NAMES).to_csv(
        TABLE_DIR / "cnn_v4r_test_errors_by_record.csv", index=False
    )

    y_pred = ensemble_proba.argmax(axis=1)

    aami, aami_df = aami_summary(test["y"], y_pred, CLASS_NAMES)
    aami_df.to_csv(TABLE_DIR / "cnn_v4r_aami_report.csv", index=False)

    cm = pd.crosstab(
        pd.Categorical(predictions["true_label"], CLASS_NAMES),
        pd.Categorical(predictions["predicted_label"], CLASS_NAMES),
        rownames=["True Class"], colnames=["Predicted Class"], dropna=False,
    )
    cm.to_csv(TABLE_DIR / "cnn_v4r_confusion_matrix.csv")

    # --------------------------------------------------------
    # V4 vs V4R
    # --------------------------------------------------------

    numeric = per_seed.drop(columns=["seed", "best_epoch"])

    columns = {
        "V4R ensemble": headline_metrics(predictions),
        "V4R seed mean": numeric.mean().to_dict(),
        "V4R seed SD": numeric.std().to_dict(),
    }

    if V4_PREDICTIONS.exists():
        v4 = pd.read_csv(V4_PREDICTIONS, dtype={"record": str})
        columns = {"V4 (current)": headline_metrics(v4), **columns}
    else:
        print(f"V4 predictions not found ({V4_PREDICTIONS.name}); table without V4.")

    comparison = pd.DataFrame(columns)
    comparison.index.name = "metric"
    comparison.to_csv(TABLE_DIR / "cnn_v4r_vs_v4.csv")

    with open(TABLE_DIR / "cnn_v4r_test_info.json", "w") as f:
        json.dump({"variant": variant, "seeds": FINAL_SEEDS}, f, indent=2)

    show = [
        "macro_f1", "accuracy", "N_Se", "S_Se", "V_Se", "V_+P",
        "F_Se", "F_+P", "all_N_to_V", "all_N_to_F",
        "rec213_N_to_V", "rec213_N_to_F", "rec117_N_to_V",
    ]

    print("\n========== AAMI (ensemble) ==========")
    print(aami_df[["class", "support", "Se", "+P", "FPR", "F1"]].to_string(
        index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nMacro F1 (N, S, V, F): {aami['macro_f1_without_q']:.4f}")

    print("\n========== V4 vs V4R ==========")
    print(comparison.loc[show].to_string(float_format=lambda v: f"{v:.4f}"))

    print(f"\nTables: {TABLE_DIR}")


if __name__ == "__main__":
    main()
