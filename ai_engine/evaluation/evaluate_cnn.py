
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

BASE_DIR = Path(__file__).resolve().parents[2]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ai_engine.classification.cnn import ECG1DCNN

from ai_engine.training.dataset import create_dataloaders


# ============================================================
# PATHS
# ============================================================

CHECKPOINT_PATH = (
    BASE_DIR / "model_artifacts" / "cnn_v2_best.pth"
)

RESULT_DIR = BASE_DIR / "research" / "tables"

FIGURE_DIR = BASE_DIR / "research" / "figures"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["N", "S", "V", "F", "Q"]


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)

    print("ECG CNN VERSION 2 - FINAL EVALUATION")

    print("=" * 60)

    if not CHECKPOINT_PATH.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}\n"
            "Run train_cnn.py first."
        )

    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nDevice:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    # --------------------------------------------------------
    # TEST DATA
    # --------------------------------------------------------

    print("\nLoading test dataset...")

    _, _, test_loader, _ = create_dataloaders(
        batch_size=128,
        num_workers=0
    )

    # --------------------------------------------------------
    # LOAD CHECKPOINT
    # --------------------------------------------------------

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    model = ECG1DCNN(
        num_classes=len(CLASS_NAMES)
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        "Best training epoch:",
        checkpoint["epoch"]
    )

    print(
        "Best validation Macro F1:",
        f"{checkpoint['val_macro_f1']:.4f}"
    )

    # --------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------

    all_targets = []

    all_predictions = []

    use_amp = device.type == "cuda"

    with torch.no_grad():

        for signals, labels in test_loader:

            signals = signals.to(
                device,
                non_blocking=True
            )

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp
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

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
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
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )

    print("\n========== CLASSIFICATION REPORT ==========")

    print(report)

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(
        report_dict
    ).transpose()

    report_path = (
        RESULT_DIR / "cnn_v2_classification_report.csv"
    )

    report_df.to_csv(report_path)

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES)))
    )

    print("\n========== CONFUSION MATRIX ==========")

    print(cm)

    cm_path = (
        RESULT_DIR / "cnn_v2_confusion_matrix.csv"
    )

    np.savetxt(
        cm_path,
        cm,
        delimiter=",",
        fmt="%d"
    )

    # --------------------------------------------------------
    # SAVE FIGURE
    # --------------------------------------------------------

    import matplotlib.pyplot as plt

    from sklearn.metrics import ConfusionMatrixDisplay

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASS_NAMES
    )

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title(
        "MIT-BIH ECG Classification - CNN Version 2"
    )

    fig.tight_layout()

    figure_path = (
        FIGURE_DIR / "cnn_v2_confusion_matrix.png"
    )

    fig.savefig(
        figure_path,
        dpi=300
    )

    plt.close(fig)

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n========== SAVED RESULTS ==========")

    print("Classification report:", report_path)

    print("Confusion matrix:", cm_path)

    print("Confusion matrix figure:", figure_path)

    print("\nCNN Version 2 evaluation completed.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
