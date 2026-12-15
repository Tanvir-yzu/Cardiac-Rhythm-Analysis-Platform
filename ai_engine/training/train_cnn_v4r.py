"""
CNN V4R - final training (one model per seed).

Uses the variant picked on DS1 by select_cnn_v4r_variant.py
(research/tables/cnn_v4r_selection/selected_variant.json).
To train a variant by hand, set VARIANT below.

Train / validation = the same DS1 split as CNN V4
(validation records 116, 205, 220, 223). No test beat is used.

Run (Windows, from the repo folder):
    python ai_engine\\training\\train_cnn_v4r.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from ai_engine.training.cnn_v4r_core import (
    DATA_FILE,
    DEVICE,
    load_beats,
    load_model,
    macro_f1,
    predict_proba,
    prepare_inputs,
    train_model,
)
from ai_engine.training.cnn_v4r_utils import (
    AUGMENT,
    CLASS_NAMES,
    FINAL_SEEDS,
    VARIANTS,
    normal_false_alarms,
)

# None = use selected_variant.json
VARIANT = None

NUM_EPOCHS = 80
PATIENCE = 15

SELECTION_FILE = (
    BASE_DIR / "research" / "tables" / "cnn_v4r_selection" / "selected_variant.json"
)

MODEL_DIR = BASE_DIR / "model_artifacts" / "cnn_v4r"
TABLE_DIR = BASE_DIR / "research" / "tables" / "cnn_v4r"


def chosen_variant():

    if VARIANT is not None:
        print(f"Variant set by hand: {VARIANT}")
        return VARIANT

    if not SELECTION_FILE.exists():
        raise FileNotFoundError(
            f"{SELECTION_FILE} not found.\n"
            "Run first: python ai_engine\\training\\select_cnn_v4r_variant.py"
        )

    with open(SELECTION_FILE) as f:
        variant = json.load(f)["selected_variant"]

    print(f"Variant picked on DS1: {variant}")

    return variant


def main():

    print("=" * 70)
    print("CNN V4R - FINAL TRAINING")
    print("=" * 70)
    print(f"Device: {DEVICE}")

    variant = chosen_variant()

    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")

    print(f"Settings: {VARIANTS[variant]}")
    print(f"Seeds: {FINAL_SEEDS}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    data = load_beats(splits=("train", "validation"))

    train = data["split"] == "train"
    val = data["split"] == "validation"

    X_train, norm = prepare_inputs(data["X"][train], variant)
    X_val, _ = prepare_inputs(data["X"][val], variant, norm)

    y_train = data["y"][train]
    y_val = data["y"][val]

    print(f"Training beats: {len(y_train):,}")
    print(f"Validation beats: {len(y_val):,}")

    summary_rows = []
    val_probas = []

    for seed in FINAL_SEEDS:

        print("\n" + "-" * 70)
        print(f"Seed {seed}")
        print("-" * 70)

        state, info, history = train_model(
            X_train, y_train, X_val, y_val, variant, seed,
            max_epochs=NUM_EPOCHS, patience=PATIENCE,
            log_prefix=f"seed {seed} | ",
        )

        checkpoint = {
            "model_state_dict": state,
            "variant": variant,
            "settings": VARIANTS[variant],
            "augment": AUGMENT,
            "seed": seed,
            "epoch": info["best_epoch"],
            "best_val_macro_f1": info["best_val_macro_f1"],
            "class_names": CLASS_NAMES,
            "class_counts": info["class_counts"],
            "class_weights": info["class_weights"],
            "normalization": norm,
            "split_name": "ds1_ds2",
            "data_file": DATA_FILE.name,
            "version": "CNN_V4R",
        }

        path = MODEL_DIR / f"cnn_v4r_{variant}_seed{seed}.pth"
        torch.save(checkpoint, path)

        pd.DataFrame(history).to_csv(
            TABLE_DIR / f"cnn_v4r_{variant}_seed{seed}_training_history.csv",
            index=False,
        )

        proba = predict_proba(load_model(state), X_val)
        val_probas.append(proba)

        summary_rows.append({
            "variant": variant,
            "seed": seed,
            "best_epoch": info["best_epoch"],
            "val_macro_f1": macro_f1(y_val, proba.argmax(axis=1)),
            "checkpoint": path.name,
        })

        print(f"Saved: {path}")

    ensemble = np.mean(val_probas, axis=0).argmax(axis=1)

    summary_rows.append({
        "variant": variant,
        "seed": "ensemble",
        "best_epoch": "",
        "val_macro_f1": macro_f1(y_val, ensemble),
        "checkpoint": "",
    })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(TABLE_DIR / "cnn_v4r_validation_summary.csv", index=False)

    alarms = normal_false_alarms(data["records"][val], y_val, ensemble)
    alarms.to_csv(TABLE_DIR / "cnn_v4r_validation_false_alarms.csv", index=False)

    print("\n========== VALIDATION (DS1) ==========")
    print(summary.to_string(index=False))
    print("\nNormal beats called V or F, per validation record (ensemble):")
    print(alarms.to_string(index=False))

    print("\nNext step:")
    print("python ai_engine\\evaluation\\evaluate_cnn_v4r.py")


if __name__ == "__main__":
    main()
