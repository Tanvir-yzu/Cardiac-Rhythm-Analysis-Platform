
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from ai_engine.training.dataset import create_dataloaders


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

TABLE_DIR = BASE_DIR / "research" / "tables"
FIGURE_DIR = BASE_DIR / "research" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["N", "S", "V", "F", "Q"]

MODELS = {
    "CNN V2": TABLE_DIR / "cnn_v2_validation_predictions.csv",
    "CNN V4": TABLE_DIR / "cnn_v4_validation_predictions.csv",
}

ERROR_PAIRS = [
    ("N", "F"),
    ("S", "N"),
    ("V", "N"),
]

SAMPLES_PER_GROUP = 4


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def find_column(df, candidates, description):
    """Find a CSV column using possible column-name aliases."""
    lookup = {str(col).lower(): col for col in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise ValueError(
        f"Could not find {description} column.\n"
        f"Available columns: {list(df.columns)}\n"
        f"Expected one of: {candidates}"
    )


def convert_label(value):
    """Convert numeric or text labels to AAMI class names."""
    if pd.isna(value):
        raise ValueError("Found an empty class label.")

    if isinstance(value, (int, np.integer)):
        return CLASS_NAMES[int(value)]

    if isinstance(value, (float, np.floating)) and value.is_integer():
        return CLASS_NAMES[int(value)]

    value = str(value).strip().upper()

    if value.isdigit():
        return CLASS_NAMES[int(value)]

    if value not in CLASS_NAMES:
        raise ValueError(f"Unknown class label: {value}")

    return value


def load_validation_waveforms():
    """
    Reconstruct validation waveforms in exactly the same order
    as the validation DataLoader.

    CSV sample_index refers to this validation-loader order,
    not the global NPZ index.
    """
    _, val_loader, _, _ = create_dataloaders(
        batch_size=128,
        num_workers=0,
    )

    all_x = []
    all_y = []

    for batch_x, batch_y in val_loader:
        all_x.append(batch_x.cpu().numpy())
        all_y.append(batch_y.cpu().numpy())

    X = np.concatenate(all_x, axis=0)
    y = np.concatenate(all_y, axis=0)

    print(f"Validation waveforms: {X.shape}")
    print(f"Validation labels: {y.shape}")

    return X, y


# --------------------------------------------------
# Plotting
# --------------------------------------------------

def plot_model_errors(model_name, csv_path, X, y):
    print(f"\nProcessing {model_name}...")

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Prediction CSV not found: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    print("CSV columns:", list(df.columns))

    index_col = find_column(
        df,
        ["sample_index", "index", "validation_index"],
        "sample index",
    )

    true_col = find_column(
        df,
        ["true_label", "true_class", "actual_label", "y_true"],
        "true label",
    )

    pred_col = find_column(
        df,
        ["predicted_label", "predicted_class", "pred_label", "y_pred"],
        "predicted label",
    )

    confidence_col = next(
        (
            col for col in df.columns
            if str(col).lower() in [
                "confidence",
                "max_confidence",
                "prediction_confidence",
            ]
        ),
        None,
    )

    true_prob_col = next(
        (
            col for col in df.columns
            if str(col).lower() in [
                "true_class_probability",
                "true_probability",
                "true_prob",
            ]
        ),
        None,
    )

    df["true_name"] = df[true_col].apply(convert_label)
    df["pred_name"] = df[pred_col].apply(convert_label)

    df[index_col] = pd.to_numeric(
        df[index_col],
        errors="raise",
    ).astype(int)

    # Check that CSV indexes refer to available validation samples.
    if (
        (df[index_col] < 0).any()
        or (df[index_col] >= len(X)).any()
    ):
        raise IndexError(
            "CSV sample_index is outside the validation dataset. "
            "Check that the CSV was generated using the same "
            "validation DataLoader."
        )

    # Verify true labels against the reconstructed DataLoader.
    for _, row in df.iterrows():
        idx = row[index_col]
        actual_label = CLASS_NAMES[int(y[idx])]

        if actual_label != row["true_name"]:
            raise ValueError(
                f"Label mismatch at sample_index={idx}: "
                f"CSV={row['true_name']}, DataLoader={actual_label}. "
                "The CSV and DataLoader may use different ordering."
            )

    # Add optional metadata.
    if confidence_col:
        df["plot_confidence"] = pd.to_numeric(
            df[confidence_col],
            errors="coerce",
        )
    else:
        df["plot_confidence"] = np.nan

    if true_prob_col:
        df["plot_true_probability"] = pd.to_numeric(
            df[true_prob_col],
            errors="coerce",
        )
    else:
        df["plot_true_probability"] = np.nan

    # Create 3 rows x 8 columns:
    # 4 errors + 4 correctly classified examples per row.
    fig, axes = plt.subplots(
        nrows=len(ERROR_PAIRS),
        ncols=SAMPLES_PER_GROUP * 2,
        figsize=(22, 10),
    )

    fig.suptitle(
        f"{model_name}: Validation ECG Error Analysis",
        fontsize=17,
        fontweight="bold",
    )

    for row_idx, (true_class, predicted_class) in enumerate(
        ERROR_PAIRS
    ):

        error_samples = df[
            (df["true_name"] == true_class)
            & (df["pred_name"] == predicted_class)
        ].copy()

        correct_samples = df[
            (df["true_name"] == true_class)
            & (df["pred_name"] == true_class)
        ].copy()

        # Select deterministic examples.
        error_samples = error_samples.sort_values(
            "sample_index"
        ).head(SAMPLES_PER_GROUP)

        correct_samples = correct_samples.sort_values(
            "sample_index"
        ).head(SAMPLES_PER_GROUP)

        print(
            f"{true_class} -> {predicted_class}: "
            f"{len(error_samples)} selected errors"
        )

        print(
            f"{true_class} correctly classified: "
            f"{len(correct_samples)} selected examples"
        )

        groups = [
            (error_samples, "MISCLASSIFIED"),
            (correct_samples, "CORRECT"),
        ]

        for group_idx, (samples, group_name) in enumerate(groups):

            for sample_idx in range(SAMPLES_PER_GROUP):

                col_idx = (
                    group_idx * SAMPLES_PER_GROUP + sample_idx
                )

                ax = axes[row_idx, col_idx]

                if sample_idx >= len(samples):
                    ax.axis("off")
                    continue

                sample = samples.iloc[sample_idx]
                validation_index = int(sample[index_col])

                waveform = X[validation_index, 0, :]

                ax.plot(
                    np.arange(len(waveform)),
                    waveform,
                    linewidth=0.9,
                )

                confidence = sample["plot_confidence"]
                true_probability = sample["plot_true_probability"]

                title = (
                    f"{group_name}\n"
                    f"Index: {validation_index}"
                )

                if pd.notna(confidence):
                    title += f"\nConfidence: {confidence:.3f}"

                if pd.notna(true_probability):
                    title += f"\nTrue prob: {true_probability:.3f}"

                ax.set_title(title, fontsize=8)
                ax.set_xlabel("Sample")
                ax.set_ylabel("Amplitude")
                ax.grid(alpha=0.25)

        # Add row label.
        axes[row_idx, 0].set_ylabel(
            f"{true_class} → {predicted_class}\nAmplitude",
            fontsize=9,
        )

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    output_path = (
        FIGURE_DIR
        / f"{model_name.lower().replace(' ', '_')}_error_waveforms.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    print("=" * 60)
    print("ECG CNN ERROR VISUALIZATION")
    print("=" * 60)

    X, y = load_validation_waveforms()

    for model_name, csv_path in MODELS.items():
        plot_model_errors(
            model_name=model_name,
            csv_path=csv_path,
            X=X,
            y=y,
        )

    print("\nVisualization completed successfully.")
    print(f"Output directory: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
