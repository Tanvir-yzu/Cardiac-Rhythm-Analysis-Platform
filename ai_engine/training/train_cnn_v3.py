
import sys
import copy
import random
import time
from pathlib import Path

# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


# ============================================================
# IMPORTS
# ============================================================

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, WeightedRandomSampler

from ai_engine.classification.cnn import ECG1DCNN
from ai_engine.training.dataset import create_dataloaders


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_DIR = BASE_DIR / "model_artifacts"
TABLE_DIR = BASE_DIR / "research" / "tables"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = MODEL_DIR / "cnn_v3_best.pth"
HISTORY_PATH = TABLE_DIR / "cnn_v3_training_history.csv"

CLASS_NAMES = ["N", "S", "V", "F", "Q"]
NUM_CLASSES = len(CLASS_NAMES)

BATCH_SIZE = 128
EPOCHS = 80

LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.0005

FOCAL_GAMMA = 1.5

EARLY_STOPPING_PATIENCE = 15

NUM_WORKERS = 0
SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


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
# FOCAL LOSS
# ============================================================

class FocalLoss(nn.Module):

    def __init__(self, gamma=1.5):

        super().__init__()

        self.gamma = gamma

    def forward(self, logits, targets):

        log_probs = torch.log_softmax(
            logits,
            dim=1
        )

        log_pt = log_probs.gather(
            dim=1,
            index=targets.unsqueeze(1)
        ).squeeze(1)

        pt = torch.exp(log_pt)

        loss = -(
            (1.0 - pt) ** self.gamma
        ) * log_pt

        return loss.mean()


# ============================================================
# DATASET LABEL EXTRACTION
# ============================================================

def get_dataset_labels(dataset):

    possible_names = [
        "y",
        "labels",
        "targets",
        "target",
    ]

    for name in possible_names:

        if hasattr(dataset, name):

            values = getattr(dataset, name)

            if torch.is_tensor(values):

                values = values.detach().cpu().numpy()

            values = np.asarray(values).reshape(-1)

            if len(values) == len(dataset):

                return values.astype(np.int64)

    raise AttributeError(
        "Could not find labels in ECGDataset.\n"
        "Expected one of: y, labels, targets, target.\n"
        "Check ai_engine/training/dataset.py."
    )


# ============================================================
# BALANCED TRAINING LOADER
# ============================================================

def create_balanced_train_loader(original_loader):

    dataset = original_loader.dataset

    labels = get_dataset_labels(dataset)

    class_counts = np.bincount(
        labels,
        minlength=NUM_CLASSES
    )

    if np.any(class_counts == 0):

        raise ValueError(
            f"Missing class in training dataset: {class_counts}"
        )

    # Moderate inverse-frequency weighting
    class_weights = 1.0 / np.sqrt(class_counts)

    sample_weights = class_weights[labels]

    sample_weights = torch.as_tensor(
        sample_weights,
        dtype=torch.double
    )

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    balanced_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )

    print("\nTraining class distribution:")

    for class_id, count in enumerate(class_counts):

        print(
            f"{CLASS_NAMES[class_id]}: "
            f"{count:,} | "
            f"Sampling weight: {class_weights[class_id]:.6f}"
        )

    return balanced_loader


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score
    )

    labels = list(range(NUM_CLASSES))

    return {

        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="weighted",
            zero_division=0
        ),

        "macro_precision": precision_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        )
    }


# ============================================================
# TRAIN / VALIDATION EPOCH
# ============================================================

def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None,
    scaler=None
):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_samples = 0

    all_targets = []
    all_predictions = []

    use_amp = DEVICE.type == "cuda"

    for signals, labels in loader:

        signals = signals.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        if training:

            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=use_amp
            ):

                outputs = model(signals)

                loss = criterion(
                    outputs,
                    labels
                )

            if training:

                scaler.scale(loss).backward()

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                scaler.step(optimizer)

                scaler.update()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        total_samples += batch_size

        predictions = outputs.argmax(dim=1)

        all_targets.extend(
            labels.detach().cpu().numpy()
        )

        all_predictions.extend(
            predictions.detach().cpu().numpy()
        )

    metrics = calculate_metrics(
        all_targets,
        all_predictions
    )

    metrics["loss"] = (
        total_loss / max(total_samples, 1)
    )

    return metrics


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    set_seed(SEED)

    print("=" * 65)
    print("ECG CNN VERSION 3 - TRAINING")
    print("=" * 65)

    print(f"Project: {BASE_DIR}")
    print(f"Device: {DEVICE}")

    if torch.cuda.is_available():

        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

        torch.cuda.reset_peak_memory_stats()

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    print("\nLoading ECG datasets...")

    (
        train_loader,
        val_loader,
        test_loader,
        normalization
    ) = create_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS
    )

    # The test loader is deliberately not used during training.
    del test_loader

    # --------------------------------------------------------
    # BALANCED TRAINING
    # --------------------------------------------------------

    train_loader = create_balanced_train_loader(
        train_loader
    )

    print(
        f"\nTrain samples: {len(train_loader.dataset):,}"
    )

    print(
        f"Validation samples: {len(val_loader.dataset):,}"
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = ECG1DCNN(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    criterion = FocalLoss(
        gamma=FOCAL_GAMMA
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=4,
        min_lr=1e-6
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=DEVICE.type == "cuda"
    )

    # --------------------------------------------------------
    # TRAINING STATE
    # --------------------------------------------------------

    best_val_f1 = -1.0

    best_epoch = 0

    patience_counter = 0

    history = []

    print("\nStarting training...\n")

    start_time = time.time()

    # --------------------------------------------------------
    # EPOCH LOOP
    # --------------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.time()

        # TRAIN
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler
        )

        # VALIDATION
        with torch.no_grad():

            val_metrics = run_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion
            )

        scheduler.step(
            val_metrics["macro_f1"]
        )

        current_lr = optimizer.param_groups[0]["lr"]

        epoch_time = time.time() - epoch_start

        # ----------------------------------------------------
        # HISTORY
        # ----------------------------------------------------

        row = {

            "epoch": epoch,

            "train_loss": train_metrics["loss"],

            "train_accuracy": train_metrics["accuracy"],

            "train_macro_f1": train_metrics["macro_f1"],

            "val_loss": val_metrics["loss"],

            "val_accuracy": val_metrics["accuracy"],

            "val_macro_f1": val_metrics["macro_f1"],

            "val_weighted_f1": val_metrics["weighted_f1"],

            "val_macro_precision": val_metrics["macro_precision"],

            "val_macro_recall": val_metrics["macro_recall"],

            "learning_rate": current_lr,

            "epoch_seconds": epoch_time
        }

        history.append(row)

        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False
        )

        # ----------------------------------------------------
        # PRINT RESULTS
        # ----------------------------------------------------

        print(
            f"Epoch [{epoch:02d}/{EPOCHS}] "
            f"| Train Loss: {train_metrics['loss']:.4f} "
            f"| Train F1: {train_metrics['macro_f1']:.4f} "
            f"| Val Loss: {val_metrics['loss']:.4f} "
            f"| Val F1: {val_metrics['macro_f1']:.4f} "
            f"| Val Acc: {val_metrics['accuracy']:.4f} "
            f"| LR: {current_lr:.6f} "
            f"| Time: {epoch_time:.1f}s"
        )

        # ----------------------------------------------------
        # SAVE BEST MODEL
        # ----------------------------------------------------

        if val_metrics["macro_f1"] > best_val_f1:

            best_val_f1 = val_metrics["macro_f1"]

            best_epoch = epoch

            patience_counter = 0

            checkpoint = {

                "model_state_dict": copy.deepcopy(
                    model.state_dict()
                ),

                "epoch": epoch,

                "best_val_macro_f1": best_val_f1,

                "val_loss": val_metrics["loss"],

                "class_names": CLASS_NAMES,

                "focal_gamma": FOCAL_GAMMA,

                "normalization": normalization,

                "seed": SEED
            }

            torch.save(
                checkpoint,
                CHECKPOINT_PATH
            )

            print(
                f"  [BEST MODEL SAVED] "
                f"Validation Macro F1: {best_val_f1:.4f}"
            )

        else:

            patience_counter += 1

            print(
                f"  No improvement: "
                f"{patience_counter}/{EARLY_STOPPING_PATIENCE}"
            )

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if patience_counter >= EARLY_STOPPING_PATIENCE:

            print("\nEarly stopping triggered.")

            break

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    total_time = time.time() - start_time

    print("\n" + "=" * 65)
    print("CNN VERSION 3 TRAINING COMPLETED")
    print("=" * 65)

    print(f"Best epoch: {best_epoch}")

    print(
        f"Best validation Macro F1: {best_val_f1:.4f}"
    )

    print(
        f"Training time: {total_time / 60:.2f} minutes"
    )

    print(f"\nCheckpoint: {CHECKPOINT_PATH}")

    print(f"History: {HISTORY_PATH}")

    if torch.cuda.is_available():

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 3)
        )

        print(
            f"Peak GPU memory: {peak_memory:.2f} GB"
        )


if __name__ == "__main__":

    main()
