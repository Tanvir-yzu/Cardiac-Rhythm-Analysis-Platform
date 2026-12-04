
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix

# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from ai_engine.classification.cnn import ECG1DCNN
from ai_engine.training.dataset import create_dataloaders

MODEL_FILES = {
    "V2": BASE_DIR / "model_artifacts" / "cnn_v2_best.pth",
    "V4": BASE_DIR / "model_artifacts" / "cnn_v4_best.pth",
}

OUTPUT_DIR = BASE_DIR / "research" / "tables"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["N", "S", "V", "F", "Q"]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# Load checkpoint safely
# --------------------------------------------------

def load_checkpoint(path):
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        checkpoint = torch.load(
            path,
            map_location=DEVICE,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            path,
            map_location=DEVICE
        )

    if isinstance(checkpoint, dict):
        possible_keys = [
            "model_state_dict",
            "state_dict",
            "model"
        ]

        for key in possible_keys:
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]

    return checkpoint


# --------------------------------------------------
# Analyze one model
# --------------------------------------------------

def analyze_model(model_name, checkpoint_path, val_loader):

    print(f"\nAnalyzing CNN {model_name}...")

    model = ECG1DCNN(num_classes=5).to(DEVICE)

    state_dict = load_checkpoint(checkpoint_path)
    model.load_state_dict(state_dict)

    model.eval()

    all_true = []
    all_pred = []
    all_probs = []

    with torch.no_grad():

        for X, y in val_loader:

            X = X.to(DEVICE)

            logits = model(X)
            probabilities = torch.softmax(logits, dim=1)

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            all_true.extend(y.cpu().numpy())
            all_pred.extend(predictions.cpu().numpy())
            all_probs.extend(probabilities.cpu().numpy())

    y_true = np.asarray(all_true)
    y_pred = np.asarray(all_pred)
    probabilities = np.asarray(all_probs)

    # --------------------------------------------------
    # Per-sample prediction results
    # --------------------------------------------------

    results = pd.DataFrame({
        "sample_index": np.arange(len(y_true)),
        "true_label": [CLASS_NAMES[i] for i in y_true],
        "predicted_label": [CLASS_NAMES[i] for i in y_pred],
        "correct": y_true == y_pred,
        "confidence": probabilities.max(axis=1),
        "true_class_probability": probabilities[
            np.arange(len(y_true)), y_true
        ],
    })

    for i, class_name in enumerate(CLASS_NAMES):
        results[f"prob_{class_name}"] = probabilities[:, i]

    # Prediction margin: highest probability minus second highest
    sorted_probs = np.sort(probabilities, axis=1)
    results["prediction_margin"] = (
        sorted_probs[:, -1] - sorted_probs[:, -2]
    )

    # --------------------------------------------------
    # Save all predictions
    # --------------------------------------------------

    results_path = OUTPUT_DIR / (
        f"cnn_{model_name.lower()}_validation_predictions.csv"
    )

    results.to_csv(results_path, index=False)

    # --------------------------------------------------
    # Save misclassified samples
    # --------------------------------------------------

    errors = results[results["correct"] == False].copy()

    errors_path = OUTPUT_DIR / (
        f"cnn_{model_name.lower()}_validation_errors.csv"
    )

    errors.to_csv(errors_path, index=False)

    # --------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(5))
    )

    cm_df = pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    cm_path = OUTPUT_DIR / (
        f"cnn_{model_name.lower()}_validation_confusion_matrix.csv"
    )

    cm_df.to_csv(cm_path)

    # --------------------------------------------------
    # Classification report
    # --------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(5)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_path = OUTPUT_DIR / (
        f"cnn_{model_name.lower()}_validation_report.csv"
    )

    report_df.to_csv(report_path)

    # --------------------------------------------------
    # Error summary
    # --------------------------------------------------

    print(f"\nCNN {model_name} Results")
    print("-" * 45)

    print(f"Validation samples: {len(y_true)}")
    print(f"Correct predictions: {(y_true == y_pred).sum()}")
    print(f"Incorrect predictions: {len(errors)}")

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=list(range(5)),
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(cm_df)

    print("\nMost common classification errors:")

    error_pairs = (
        errors.groupby(["true_label", "predicted_label"])
        .size()
        .sort_values(ascending=False)
        .head(15)
    )

    print(error_pairs)

    print("\nSaved files:")
    print(results_path)
    print(errors_path)
    print(cm_path)
    print(report_path)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("ECG CNN Error Analysis")
    print("=" * 50)

    print(f"Device: {DEVICE}")

    train_loader, val_loader, test_loader, normalization = (
        create_dataloaders(
            batch_size=128,
            num_workers=0
        )
    )

    print(f"Validation batches: {len(val_loader)}")

    # IMPORTANT:
    # Only validation data is used here.
    # test_loader is intentionally not evaluated.

    for model_name, checkpoint_path in MODEL_FILES.items():

        analyze_model(
            model_name,
            checkpoint_path,
            val_loader
        )

    print("\nError analysis completed successfully.")


if __name__ == "__main__":
    main()
