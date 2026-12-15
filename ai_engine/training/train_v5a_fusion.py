
from pathlib import Path
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from ai_engine.classification.fusion import V5aFusionModel


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "mitbih_v5a_fusion_ready.npz"
)

OUTPUT_DIR = (
    BASE_DIR
    / "model_artifacts"
    / "v5a_fusion"
)

CHECKPOINT_PATH = OUTPUT_DIR / "v5a_fusion_best.pth"

METRICS_PATH = OUTPUT_DIR / "v5a_test_metrics.json"

CONFUSION_PATH = (
    OUTPUT_DIR / "v5a_test_confusion_matrix.csv"
)

CLASS_REPORT_PATH = (
    OUTPUT_DIR / "v5a_test_classification_report.csv"
)

HISTORY_PATH = (
    OUTPUT_DIR / "v5a_training_history.csv"
)

# NEW: Validation report files
VAL_CONFUSION_PATH = (
    OUTPUT_DIR / "v5a_validation_confusion_matrix.csv"
)

VAL_REPORT_PATH = (
    OUTPUT_DIR / "v5a_validation_classification_report.csv"
)

VAL_PREDICTIONS_PATH = (
    OUTPUT_DIR / "v5a_validation_predictions.csv"
)


# Training configuration
SEED = 42

BATCH_SIZE = 128

EPOCHS = 80

LEARNING_RATE = 0.0005

WEIGHT_DECAY = 0.0005

PATIENCE = 15

MIN_DELTA = 0.0001

NUM_WORKERS = 0

PIN_MEMORY = True

CLASS_NAMES = ["N", "S", "V", "F", "Q"]

CLASS_TO_INDEX = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# ============================================================
# DEVICE
# ============================================================

def get_device():

    if torch.cuda.is_available():

        device = torch.device("cuda")

        print("\nGPU:", torch.cuda.get_device_name(0))

        print("CUDA version:", torch.version.cuda)

        print(
            "GPU Memory:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / (1024 ** 3),
                2
            ),
            "GB"
        )

    else:

        device = torch.device("cpu")

        print("\nGPU unavailable. Using CPU.")

    return device


# ============================================================
# DATASET
# ============================================================

class ECGFusionDataset(Dataset):

    def __init__(self, X, X_rr, y):

        self.X = torch.from_numpy(
            np.asarray(X, dtype=np.float32)
        )

        self.X_rr = torch.from_numpy(
            np.asarray(X_rr, dtype=np.float32)
        )

        self.y = torch.from_numpy(
            np.asarray(y, dtype=np.int64)
        )

    def __len__(self):

        return len(self.y)

    def __getitem__(self, index):

        ecg = self.X[index].unsqueeze(0)

        rr = self.X_rr[index]

        label = self.y[index]

        return ecg, rr, label


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset():

    print("\nLoading V5a fusion dataset...")

    if not DATASET_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    # Only use allow_pickle=True for this trusted local dataset.
    with np.load(
        DATASET_PATH,
        allow_pickle=True
    ) as data:

        required_keys = {
            "X",
            "X_rr",
            "y",
            "split",
            "morphology_excluded",
            "record",
            "patient_group",
            "rr_feature_names",
        }

        missing_keys = required_keys - set(data.files)

        if missing_keys:

            raise KeyError(
                f"Missing dataset keys: {sorted(missing_keys)}"
            )

        X = data["X"].astype(
            np.float32,
            copy=True
        )

        X_rr = data["X_rr"].astype(
            np.float32,
            copy=True
        )

        y_raw = data["y"].astype(str)

        split = data["split"].astype(str)

        morphology_excluded = (
            data["morphology_excluded"].astype(bool)
        )

        record = data["record"].astype(str)

        patient_group = data["patient_group"].astype(str)

        rr_feature_names = (
            data["rr_feature_names"].astype(str)
        )

    # --------------------------------------------------------
    # SHAPE VALIDATION
    # --------------------------------------------------------

    if X.shape != (108538, 360):

        raise ValueError(
            f"Unexpected ECG shape: {X.shape}"
        )

    if X_rr.shape != (len(X), 5):

        raise ValueError(
            f"Unexpected RR feature shape: {X_rr.shape}"
        )

    arrays = {
        "y": y_raw,
        "split": split,
        "morphology_excluded": morphology_excluded,
        "record": record,
        "patient_group": patient_group,
    }

    for name, array in arrays.items():

        if len(array) != len(X):

            raise ValueError(
                f"{name} length mismatch: "
                f"{len(array)} != {len(X)}"
            )

    if not np.isfinite(X).all():

        raise ValueError(
            "ECG contains NaN or infinity."
        )

    if not np.isfinite(X_rr).all():

        raise ValueError(
            "RR features contain NaN or infinity."
        )

    # --------------------------------------------------------
    # LABEL VALIDATION
    # --------------------------------------------------------

    unknown_labels = (
        set(np.unique(y_raw)) - set(CLASS_NAMES)
    )

    if unknown_labels:

        raise ValueError(
            f"Unknown labels found: {unknown_labels}"
        )

    y = np.array(
        [
            CLASS_TO_INDEX[label]
            for label in y_raw
        ],
        dtype=np.int64
    )

    # --------------------------------------------------------
    # SPLIT VALIDATION
    # --------------------------------------------------------

    expected_splits = {
        "train",
        "validation",
        "test"
    }

    actual_splits = set(
        np.unique(split)
    )

    if actual_splits != expected_splits:

        raise ValueError(
            f"Unexpected split values: {actual_splits}"
        )

    # --------------------------------------------------------
    # PATIENT-WISE LEAKAGE CHECK
    # --------------------------------------------------------

    split_frame = pd.DataFrame({

        "patient": patient_group,

        "split": split,

    })

    patient_split_counts = (
        split_frame
        .groupby("patient")["split"]
        .nunique()
    )

    if (patient_split_counts > 1).any():

        raise ValueError(
            "Patient leakage detected across splits."
        )

    # --------------------------------------------------------
    # RECORD SPLIT CHECK
    # --------------------------------------------------------

    record_split_counts = (
        pd.DataFrame({
            "record": record,
            "split": split,
        })
        .groupby("record")["split"]
        .nunique()
    )

    if (record_split_counts > 1).any():

        raise ValueError(
            "Record leakage detected across splits."
        )

    print("\nDataset loaded successfully.")

    print("ECG:", X.shape)

    print("RR:", X_rr.shape)

    print("Labels:", y.shape)

    print(
        "RR features:",
        rr_feature_names.tolist()
    )

    print("\nSplit distribution:")

    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        count = int(
            np.sum(split == split_name)
        )

        print(
            f"{split_name}: {count:,}"
        )

    print(
        "\nMorphology-excluded samples:",
        int(morphology_excluded.sum())
    )

    print(
        "Unique patients:",
        len(np.unique(patient_group))
    )

    print(
        "Unique records:",
        len(np.unique(record))
    )

    return (
        X,
        X_rr,
        y,
        split,
        morphology_excluded,
        record,
    )


# ============================================================
# DATA LOADERS
# ============================================================

def create_loaders(
    X,
    X_rr,
    y,
    split
):

    train_idx = np.where(
        split == "train"
    )[0]

    val_idx = np.where(
        split == "validation"
    )[0]

    test_idx = np.where(
        split == "test"
    )[0]

    if min(
        len(train_idx),
        len(val_idx),
        len(test_idx)
    ) == 0:

        raise ValueError(
            "One or more dataset splits are empty."
        )

    train_dataset = ECGFusionDataset(
        X[train_idx],
        X_rr[train_idx],
        y[train_idx]
    )

    val_dataset = ECGFusionDataset(
        X[val_idx],
        X_rr[val_idx],
        y[val_idx]
    )

    test_dataset = ECGFusionDataset(
        X[test_idx],
        X_rr[test_idx],
        y[test_idx]
    )

    pin_memory = (
        PIN_MEMORY
        and torch.cuda.is_available()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )

    print("\nSplit sizes:")

    print("Train:", len(train_dataset))

    print("Validation:", len(val_dataset))

    print("Test:", len(test_dataset))

    return (
        train_loader,
        val_loader,
        test_loader,
        train_idx,
        val_idx,
        test_idx,
    )


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(y_train):

    counts = np.bincount(
        y_train,
        minlength=len(CLASS_NAMES)
    ).astype(np.float64)

    if np.any(counts == 0):

        raise ValueError(
            "A class is missing from training data."
        )

    # Square-root inverse-frequency weighting
    weights = 1.0 / np.sqrt(counts)

    # Normalize weights to mean 1
    weights = weights / weights.mean()

    print("\nTraining class distribution:")

    for name, count, weight in zip(
        CLASS_NAMES,
        counts,
        weights
    ):

        print(
            f"{name}: "
            f"count={int(count):,}, "
            f"weight={weight:.6f}"
        )

    return torch.tensor(
        weights,
        dtype=torch.float32
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred
):

    return {

        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred
            )
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=np.arange(
                    len(CLASS_NAMES)
                ),
                average="macro",
                zero_division=0,
            )
        ),

        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=np.arange(
                    len(CLASS_NAMES)
                ),
                average="weighted",
                zero_division=0,
            )
        ),

    }


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    use_amp,
):

    model.train()

    running_loss = 0.0

    all_predictions = []

    all_targets = []

    for ecg, rr, labels in loader:

        ecg = ecg.to(
            device,
            non_blocking=True
        )

        rr = rr.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):

            logits = model(
                ecg,
                rr
            )

            loss = criterion(
                logits,
                labels
            )

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        scaler.step(optimizer)

        scaler.update()

        running_loss += (
            loss.item()
            * labels.size(0)
        )

        predictions = logits.argmax(
            dim=1
        )

        all_predictions.extend(
            predictions.detach()
            .cpu()
            .numpy()
        )

        all_targets.extend(
            labels.detach()
            .cpu()
            .numpy()
        )

    epoch_loss = (
        running_loss
        / len(loader.dataset)
    )

    metrics = calculate_metrics(
        np.asarray(all_targets),
        np.asarray(all_predictions)
    )

    return epoch_loss, metrics


# ============================================================
# EVALUATE
# ============================================================

def evaluate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    running_loss = 0.0

    all_predictions = []

    all_targets = []

    with torch.no_grad():

        for ecg, rr, labels in loader:

            ecg = ecg.to(
                device,
                non_blocking=True
            )

            rr = rr.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )

            logits = model(
                ecg,
                rr
            )

            loss = criterion(
                logits,
                labels
            )

            running_loss += (
                loss.item()
                * labels.size(0)
            )

            predictions = logits.argmax(
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_targets.extend(
                labels.cpu().numpy()
            )

    y_true = np.asarray(
        all_targets
    )

    y_pred = np.asarray(
        all_predictions
    )

    epoch_loss = (
        running_loss
        / len(loader.dataset)
    )

    metrics = calculate_metrics(
        y_true,
        y_pred
    )

    return (
        epoch_loss,
        metrics,
        y_true,
        y_pred,
    )


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    epoch,
    best_macro_f1,
    config,
):

    torch.save(

        {
            "epoch": epoch,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "best_val_macro_f1": best_macro_f1,

            "class_names": CLASS_NAMES,

            "config": config,
        },

        CHECKPOINT_PATH,

    )


# ============================================================
# SAVE VALIDATION REPORTS
# ============================================================

def save_validation_reports(
    y_true,
    y_pred,
    epoch,
):

    labels = np.arange(
        len(CLASS_NAMES)
    )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    cm_df = pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )

    cm_df.index.name = "Actual"

    cm_df.to_csv(
        VAL_CONFUSION_PATH
    )

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(
        report
    ).transpose()

    report_df.to_csv(
        VAL_REPORT_PATH
    )

    # --------------------------------------------------------
    # VALIDATION PREDICTIONS
    # --------------------------------------------------------

    predictions_df = pd.DataFrame({

        "actual": [
            CLASS_NAMES[int(i)]
            for i in y_true
        ],

        "predicted": [
            CLASS_NAMES[int(i)]
            for i in y_pred
        ],

    })

    predictions_df.to_csv(
        VAL_PREDICTIONS_PATH,
        index=False,
    )

    print(
        f"\nValidation reports saved for epoch {epoch}."
    )

    print("\nValidation confusion matrix:")

    print(cm_df)

    print("\nValidation classification report:")

    print(report_df.round(4))


# ============================================================
# SAVE TEST REPORTS
# ============================================================

def save_test_reports(
    y_true,
    y_pred
):

    labels = np.arange(
        len(CLASS_NAMES)
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    cm_df = pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )

    cm_df.index.name = "Actual"

    cm_df.to_csv(
        CONFUSION_PATH
    )

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(
        report
    ).transpose()

    report_df.to_csv(
        CLASS_REPORT_PATH
    )

    print("\nTest confusion matrix:")

    print(cm_df)

    print("\nTest classification report:")

    print(report_df.round(4))


# ============================================================
# TEST EVALUATION
# ============================================================

def evaluate_test_subset(
    model,
    X,
    X_rr,
    y,
    test_indices,
    device,
    subset_name,
):

    if len(test_indices) == 0:

        raise ValueError(
            f"Empty test subset: {subset_name}"
        )

    dataset = ECGFusionDataset(
        X[test_indices],
        X_rr[test_indices],
        y[test_indices],
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            PIN_MEMORY
            and torch.cuda.is_available()
        ),
    )

    criterion = nn.CrossEntropyLoss()

    (
        _,
        metrics,
        y_true,
        y_pred,
    ) = evaluate(
        model,
        loader,
        criterion,
        device,
    )

    print(f"\n{subset_name}")

    print("-" * 60)

    print(
        f"Samples: {len(test_indices):,}"
    )

    print(
        f"Accuracy: {metrics['accuracy']:.4f}"
    )

    print(
        f"Macro F1: {metrics['macro_f1']:.4f}"
    )

    print(
        f"Weighted F1: {metrics['weighted_f1']:.4f}"
    )

    return (
        metrics,
        y_true,
        y_pred,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)

    print("V5a CNN + RR FUSION TRAINING")

    print("=" * 70)

    device = get_device()

    # --------------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------------

    (
        X,
        X_rr,
        y,
        split,
        morphology_excluded,
        record,
    ) = load_dataset()

    # --------------------------------------------------------
    # DATA LOADERS
    # --------------------------------------------------------

    (
        train_loader,
        val_loader,
        test_loader,
        train_idx,
        val_idx,
        test_idx,
    ) = create_loaders(
        X,
        X_rr,
        y,
        split
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = V5aFusionModel(
        num_classes=5,
        rr_features=5,
    ).to(device)

    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        f"\nModel parameters: {total_params:,}"
    )

    # --------------------------------------------------------
    # LOSS
    # --------------------------------------------------------

    class_weights = calculate_class_weights(
        y[train_idx]
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
    )

    use_amp = (
        device.type == "cuda"
    )

    try:

        scaler = torch.amp.GradScaler(
            device.type,
            enabled=use_amp,
        )

    except (AttributeError, TypeError):

        scaler = torch.cuda.amp.GradScaler(
            enabled=use_amp
        )

    # --------------------------------------------------------
    # TRAINING CONFIGURATION
    # --------------------------------------------------------

    best_macro_f1 = -1.0

    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    config = {

        "experiment": "V5a CNN + RR Fusion",

        "seed": SEED,

        "batch_size": BATCH_SIZE,

        "epochs": EPOCHS,

        "learning_rate": LEARNING_RATE,

        "weight_decay": WEIGHT_DECAY,

        "patience": PATIENCE,

        "min_delta": MIN_DELTA,

        "class_weighting": "sqrt_inverse_frequency",

        "loss": "weighted_cross_entropy",

        "selection_metric": "validation_macro_f1",

        "rr_features": 5,

        "test_used_for_selection": False,

    }

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        start_time = time.time()

        # TRAIN
        train_loss, train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            use_amp,
        )

        # VALIDATION
        (
            val_loss,
            val_metrics,
            val_y_true,
            val_y_pred,
        ) = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        # Scheduler
        scheduler.step(
            val_metrics["macro_f1"]
        )

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        elapsed = (
            time.time() - start_time
        )

        # ----------------------------------------------------
        # PRINT METRICS
        # ----------------------------------------------------

        print(
            f"\nEpoch {epoch:03d}/{EPOCHS}"
        )

        print(
            f"Train Loss: {train_loss:.5f} | "
            f"Train Acc: {train_metrics['accuracy']:.4f} | "
            f"Train Macro F1: {train_metrics['macro_f1']:.4f}"
        )

        print(
            f"Val Loss: {val_loss:.5f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val Macro F1: {val_metrics['macro_f1']:.4f} | "
            f"Val Weighted F1: {val_metrics['weighted_f1']:.4f}"
        )

        print(
            f"LR: {current_lr:.7f} | "
            f"Time: {elapsed:.1f}s"
        )

        # ----------------------------------------------------
        # HISTORY
        # ----------------------------------------------------

        history.append({

            "epoch": epoch,

            "train_loss": train_loss,

            "train_accuracy": train_metrics["accuracy"],

            "train_macro_f1": train_metrics["macro_f1"],

            "val_loss": val_loss,

            "val_accuracy": val_metrics["accuracy"],

            "val_macro_f1": val_metrics["macro_f1"],

            "val_weighted_f1": val_metrics["weighted_f1"],

            "learning_rate": current_lr,

        })

        # ----------------------------------------------------
        # BEST MODEL SELECTION
        # ----------------------------------------------------

        if (
            val_metrics["macro_f1"]
            > best_macro_f1 + MIN_DELTA
        ):

            best_macro_f1 = (
                val_metrics["macro_f1"]
            )

            best_epoch = epoch

            epochs_without_improvement = 0

            # Save checkpoint
            save_checkpoint(
                model,
                optimizer,
                epoch,
                best_macro_f1,
                config,
            )

            # NEW: Save best validation reports
            save_validation_reports(
                val_y_true,
                val_y_pred,
                epoch,
            )

            print(
                "\nBEST MODEL AND VALIDATION REPORTS SAVED"
            )

        else:

            epochs_without_improvement += 1

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if (
            epochs_without_improvement
            >= PATIENCE
        ):

            print(
                "\nEarly stopping triggered."
            )

            break

    # --------------------------------------------------------
    # SAVE TRAINING HISTORY
    # --------------------------------------------------------

    pd.DataFrame(history).to_csv(
        HISTORY_PATH,
        index=False,
    )

    print("\nTraining completed.")

    print(
        f"Best epoch: {best_epoch}"
    )

    print(
        f"Best validation Macro F1: {best_macro_f1:.4f}"
    )

    if not CHECKPOINT_PATH.exists():

        raise FileNotFoundError(
            "Best checkpoint was not created."
        )

    # --------------------------------------------------------
    # LOAD BEST CHECKPOINT
    # --------------------------------------------------------

    try:

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=device,
            weights_only=False,
        )

    except TypeError:

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=device,
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        "\nLoaded best validation checkpoint."
    )

    # --------------------------------------------------------
    # FINAL FULL TEST EVALUATION
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("FINAL TEST EVALUATION")

    print("=" * 70)

    (
        full_metrics,
        y_true,
        y_pred,
    ) = evaluate_test_subset(
        model=model,
        X=X,
        X_rr=X_rr,
        y=y,
        test_indices=test_idx,
        device=device,
        subset_name="FULL TEST SET",
    )

    # Save test reports
    save_test_reports(
        y_true,
        y_pred
    )

    # --------------------------------------------------------
    # SECONDARY QUALITY-CONTROLLED EVALUATION
    # --------------------------------------------------------

    clean_test_indices = test_idx[
        ~morphology_excluded[test_idx]
    ]

    excluded_count = (
        len(test_idx)
        - len(clean_test_indices)
    )

    print(
        f"\nMorphology-excluded test samples: "
        f"{excluded_count}"
    )

    (
        clean_metrics,
        _,
        _,
    ) = evaluate_test_subset(
        model=model,
        X=X,
        X_rr=X_rr,
        y=y,
        test_indices=clean_test_indices,
        device=device,
        subset_name=(
            "SECONDARY QUALITY-CONTROLLED TEST SET"
        ),
    )

    # --------------------------------------------------------
    # SAVE FINAL METRICS
    # --------------------------------------------------------

    final_results = {

        "experiment": "V5a CNN + RR Fusion",

        "best_epoch": best_epoch,

        "best_validation_macro_f1": best_macro_f1,

        "full_test": {

            **full_metrics,

            "samples": int(len(test_idx)),

        },

        "quality_controlled_test": {

            **clean_metrics,

            "samples": int(
                len(clean_test_indices)
            ),

            "excluded_samples": int(
                excluded_count
            ),

        },

        "configuration": config,

    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            final_results,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # FINISHED
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        "V5a TRAINING AND EVALUATION COMPLETED"
    )

    print("=" * 70)

    print("\nSaved files:")

    print(CHECKPOINT_PATH)

    print(HISTORY_PATH)

    print(CONFUSION_PATH)

    print(CLASS_REPORT_PATH)

    print(VAL_CONFUSION_PATH)

    print(VAL_REPORT_PATH)

    print(VAL_PREDICTIONS_PATH)

    print(METRICS_PATH)


if __name__ == "__main__":

    main()
