
import sys
from pathlib import Path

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
    precision_score,
    recall_score,
)

# ============================================================
# PROJECT ROOT
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

# ============================================================
# PROJECT IMPORTS
# ============================================================

from ai_engine.classification.cnn import ECG1DCNN
from ai_engine.training.dataset import create_dataloaders

# ============================================================
# CONFIGURATION
# ============================================================

CLASS_NAMES = ["N", "S", "V", "F", "Q"]
NUM_CLASSES = len(CLASS_NAMES)

BATCH_SIZE = 128
NUM_WORKERS = 0

MODEL_PATH = (
    BASE_DIR / "model_artifacts" / "cnn_v4_best.pth"
)

TABLE_DIR = BASE_DIR / "research" / "tables"
FIGURE_DIR = BASE_DIR / "research" / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = (
    TABLE_DIR / "cnn_v4_classification_report.csv"
)

CONFUSION_PATH = (
    TABLE_DIR / "cnn_v4_confusion_matrix.csv"
)

FIGURE_PATH = (
    FIGURE_DIR / "cnn_v4_confusion_matrix.png"
)

SUMMARY_PATH = (
    TABLE_DIR / "cnn_v4_test_summary.csv"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print("ECG CNN VERSION 4 - FINAL TEST EVALUATION")

    print("=" * 70)

    print(f"Project root: {BASE_DIR}")

    print(f"Device: {DEVICE}")

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    # --------------------------------------------------------
    # CHECK CHECKPOINT
    # --------------------------------------------------------

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"\nCheckpoint not found:\n{MODEL_PATH}\n\n"
            "Run training first:\n"
            "python ai_engine\\training\\train_cnn_v4.py"
        )

    # --------------------------------------------------------
    # LOAD TEST DATA
    # --------------------------------------------------------

    print("\nLoading ECG datasets...")

    _, _, test_loader, normalization = (
        create_dataloaders(
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS
        )
    )

    print(
        f"Test samples: {len(test_loader.dataset):,}"
    )

    # --------------------------------------------------------
    # LOAD CHECKPOINT
    # --------------------------------------------------------

    print("\nLoading CNN Version 4 checkpoint...")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if checkpoint["class_names"] != CLASS_NAMES:

        raise ValueError(
            "Checkpoint class order does not match "
            "the evaluation class order."
        )

    print(
        f"Best training epoch: {checkpoint['epoch']}"
    )

    print(
        "Best validation Macro F1: "
        f"{checkpoint['best_val_macro_f1']:.4f}"
    )

    # --------------------------------------------------------
    # VERIFY NORMALIZATION
    # --------------------------------------------------------

    saved_norm = checkpoint["normalization"]

    current_mean = float(normalization["mean"])
    current_std = float(normalization["std"])

    saved_mean = float(saved_norm["mean"])
    saved_std = float(saved_norm["std"])

    if not np.isclose(
        saved_mean,
        current_mean,
        rtol=1e-5,
        atol=1e-6
    ):

        raise ValueError(
            f"Normalization mean mismatch: "
            f"checkpoint={saved_mean}, current={current_mean}"
        )

    if not np.isclose(
        saved_std,
        current_std,
        rtol=1e-5,
        atol=1e-6
    ):

        raise ValueError(
            f"Normalization std mismatch: "
            f"checkpoint={saved_std}, current={current_std}"
        )

    print("\nNormalization verified:")

    print(f"Mean: {current_mean}")

    print(f"Std: {current_std}")

    # --------------------------------------------------------
    # VERIFY MODEL CONFIGURATION
    # --------------------------------------------------------

    training_config = checkpoint.get(
        "training_config",
        {}
    )

    if training_config.get("sampler") != "None":

        raise ValueError(
            "Unexpected sampler configuration in checkpoint."
        )

    if training_config.get("focal_loss") is not False:

        raise ValueError(
            "Unexpected Focal Loss configuration in checkpoint."
        )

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
                enabled=(DEVICE.type == "cuda")
            ):

                outputs = model(signals)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_targets.extend(
                labels.numpy()
            )

    y_true = np.asarray(
        all_targets,
        dtype=np.int64
    )

    y_pred = np.asarray(
        all_predictions,
        dtype=np.int64
    )

    if len(y_true) != len(test_loader.dataset):

        raise RuntimeError(
            "Evaluated sample count does not match "
            "the test dataset size."
        )

    # --------------------------------------------------------
    # OVERALL METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    macro_precision = precision_score(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0
    )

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

    print(f"Accuracy:        {accuracy:.4f}")

    print(f"Macro Precision: {macro_precision:.4f}")

    print(f"Macro Recall:    {macro_recall:.4f}")

    print(f"Macro F1:        {macro_f1:.4f}")

    print(f"Weighted F1:     {weighted_f1:.4f}")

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

    report_df = pd.DataFrame(
        report
    ).transpose()

    report_df.to_csv(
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

    confusion_df = pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    confusion_df.index.name = "True Class"

    confusion_df.columns.name = "Predicted Class"

    confusion_df.to_csv(
        CONFUSION_PATH,
        index=True
    )

    print("\n========== CONFUSION MATRIX ==========")

    print(cm)

    # --------------------------------------------------------
    # CONFUSION MATRIX FIGURE
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    image = ax.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    ax.set_title(
        "CNN Version 4 - Confusion Matrix"
    )

    fig.colorbar(
        image,
        ax=ax
    )

    ax.set_xticks(
        range(NUM_CLASSES)
    )

    ax.set_yticks(
        range(NUM_CLASSES)
    )

    ax.set_xticklabels(
        CLASS_NAMES
    )

    ax.set_yticklabels(
        CLASS_NAMES
    )

    ax.set_xlabel(
        "Predicted Class"
    )

    ax.set_ylabel(
        "True Class"
    )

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

    summary = {

        "model": "CNN_V4",

        "test_samples": len(y_true),

        "accuracy": accuracy,

        "macro_precision": macro_precision,

        "macro_recall": macro_recall,

        "macro_f1": macro_f1,

        "weighted_f1": weighted_f1,

        "best_epoch": checkpoint["epoch"],

        "best_validation_macro_f1": (
            checkpoint["best_val_macro_f1"]
        ),

        "normalization_mean": current_mean,

        "normalization_std": current_std,

        "loss": "ClassWeightedCrossEntropy",

        "class_weight_method": "sqrt_inverse_frequency",

        "sampler": "None",

        "focal_loss": False
    }

    pd.DataFrame(
        [summary]
    ).to_csv(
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

    print("\nCNN Version 4 evaluation completed.")


if __name__ == "__main__":
    main()
