
import sys
from pathlib import Path

# ============================================================
# PROJECT ROOT
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

# Ensure project root is available before project imports
sys.path.insert(0, str(BASE_DIR))

# ============================================================
# THIRD-PARTY IMPORTS
# ============================================================

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# ============================================================
# PROJECT IMPORTS
# ============================================================

from ai_engine.classification.cnn import ECG1DCNN
from ai_engine.training.dataset import create_dataloaders

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = BASE_DIR / "model_artifacts" / "cnn_v3_best.pth"

TABLE_DIR = BASE_DIR / "research" / "tables"
FIGURE_DIR = BASE_DIR / "research" / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = TABLE_DIR / "cnn_v3_classification_report.csv"
CONFUSION_PATH = TABLE_DIR / "cnn_v3_confusion_matrix.csv"
FIGURE_PATH = FIGURE_DIR / "cnn_v3_confusion_matrix.png"
SUMMARY_PATH = TABLE_DIR / "cnn_v3_test_summary.csv"

CLASS_NAMES = ["N", "S", "V", "F", "Q"]
NUM_CLASSES = len(CLASS_NAMES)
BATCH_SIZE = 128

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("ECG CNN VERSION 3 - FINAL EVALUATION")
    print("=" * 65)

    print(f"Project root: {BASE_DIR}")
    print(f"Device: {DEVICE}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {MODEL_PATH}\n"
            "Run train_cnn_v3.py first."
        )

    # --------------------------------------------------------
    # LOAD TEST DATA
    # --------------------------------------------------------

    print("\nLoading test dataset...")

    _, _, test_loader, normalization = create_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=0
    )

    # --------------------------------------------------------
    # LOAD CHECKPOINT
    # --------------------------------------------------------

    print("\nLoading CNN Version 3 checkpoint...")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if checkpoint["class_names"] != CLASS_NAMES:
        raise ValueError(
            "Checkpoint class order does not match evaluation."
        )

    print(f"Best training epoch: {checkpoint['epoch']}")

    print(
        "Best validation Macro F1: "
        f"{checkpoint['best_val_macro_f1']:.4f}"
    )

    # --------------------------------------------------------
    # VERIFY NORMALIZATION
    # --------------------------------------------------------

    saved_norm = checkpoint["normalization"]

    if not np.isclose(
        float(saved_norm["mean"]),
        float(normalization["mean"]),
        rtol=1e-5,
        atol=1e-6
    ):
        raise ValueError("Normalization mean mismatch.")

    if not np.isclose(
        float(saved_norm["std"]),
        float(normalization["std"]),
        rtol=1e-5,
        atol=1e-6
    ):
        raise ValueError("Normalization std mismatch.")

    print("\nNormalization:")
    print(f"Mean: {normalization['mean']}")
    print(f"Std: {normalization['std']}")

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    model = ECG1DCNN(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # --------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------

    all_targets = []
    all_predictions = []

    print("\nEvaluating test set...")

    with torch.inference_mode():

        for signals, labels in test_loader:

            signals = signals.to(
                DEVICE,
                non_blocking=True
            )

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=DEVICE.type == "cuda"
            ):
                outputs = model(signals)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_targets.extend(
                labels.numpy()
            )

    y_true = np.asarray(all_targets)
    y_pred = np.asarray(all_predictions)

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        average="weighted",
        zero_division=0
    )

    print("\n========== FINAL TEST METRICS ==========")
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Macro F1:    {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        REPORT_PATH,
        index=True
    )

    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES))
    )

    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        CONFUSION_PATH,
        index=True
    )

    print("\n========== CONFUSION MATRIX ==========")
    print(cm)

    # --------------------------------------------------------
    # CONFUSION MATRIX FIGURE
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 7))

    image = ax.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    ax.set_title("CNN Version 3 - Confusion Matrix")

    fig.colorbar(image, ax=ax)

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))

    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")

    threshold = cm.max() / 2.0

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[i, j] > threshold
                    else "black"
                )
            )

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # --------------------------------------------------------
    # SUMMARY CSV
    # --------------------------------------------------------

    pd.DataFrame([{
        "model": "CNN_V3",
        "test_samples": len(y_true),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "best_epoch": checkpoint["epoch"],
        "best_validation_macro_f1": (
            checkpoint["best_val_macro_f1"]
        ),
        "normalization_mean": normalization["mean"],
        "normalization_std": normalization["std"],
    }]).to_csv(
        SUMMARY_PATH,
        index=False
    )

    # --------------------------------------------------------
    # COMPLETED
    # --------------------------------------------------------

    print("\n========== SAVED RESULTS ==========")
    print(f"Classification report: {REPORT_PATH}")
    print(f"Confusion matrix: {CONFUSION_PATH}")
    print(f"Confusion matrix figure: {FIGURE_PATH}")
    print(f"Test summary: {SUMMARY_PATH}")

    print("\nCNN Version 3 evaluation completed.")


if __name__ == "__main__":
    main()
