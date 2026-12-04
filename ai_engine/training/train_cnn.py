
import sys
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import f1_score


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ai_engine.classification.cnn import ECG1DCNN
from ai_engine.training.dataset import create_dataloaders


# ============================================================
# CONFIGURATION
# ============================================================

BATCH_SIZE = 128
EPOCHS = 60

LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4

EARLY_STOPPING_PATIENCE = 10

NUM_CLASSES = 5

CLASS_NAMES = ["N", "S", "V", "F", "Q"]

SEED = 42

MODEL_DIR = BASE_DIR / "model_artifacts"
TABLE_DIR = BASE_DIR / "research" / "tables"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = MODEL_DIR / "cnn_v2_best.pth"

HISTORY_PATH = TABLE_DIR / "cnn_v2_training_history.csv"


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# CLASS WEIGHTS
# ============================================================

def get_class_weights(train_loader, device):

    """
    Calculate square-root inverse-frequency class weights.

    Uses training labels only.
    """

    counts = torch.zeros(NUM_CLASSES, dtype=torch.long)

    for _, labels in train_loader:

        counts += torch.bincount(
            labels,
            minlength=NUM_CLASSES
        )

    if torch.any(counts == 0):

        raise ValueError(
            f"Missing training class: {counts.tolist()}"
        )

    # Square-root inverse-frequency weighting

    weights = torch.sqrt(
        counts.sum().float() /
        (NUM_CLASSES * counts.float())
    )

    # Normalize weights to mean 1

    weights = weights / weights.mean()

    print("\n========== CLASS DISTRIBUTION ==========")

    for name, count, weight in zip(
        CLASS_NAMES,
        counts.tolist(),
        weights.tolist()
    ):

        print(
            f"{name}: {count:,} | "
            f"Weight: {weight:.4f}"
        )

    return weights.to(device)


# ============================================================
# TRAINING / VALIDATION EPOCH
# ============================================================

def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scaler=None
):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_samples = 0

    all_predictions = []
    all_targets = []

    use_amp = device.type == "cuda"

    for signals, labels in loader:

        signals = signals.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        if training:

            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.set_grad_enabled(training):

            with torch.amp.autocast(
                device_type=device.type,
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

        all_predictions.extend(
            predictions.detach().cpu().numpy()
        )

        all_targets.extend(
            labels.detach().cpu().numpy()
        )

    average_loss = total_loss / total_samples

    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0
    )

    return average_loss, macro_f1


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    epoch,
    val_loss,
    val_f1,
    class_weights,
    normalization
):

    checkpoint = {

        "model_name": "ECG1DCNN_V2",

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "best_val_loss": val_loss,

        "val_macro_f1": val_f1,

        "class_names": CLASS_NAMES,

        "class_weights": class_weights.detach().cpu(),

        "normalization": normalization,

    }

    torch.save(
        checkpoint,
        CHECKPOINT_PATH
    )


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

def save_history(history):

    fieldnames = [
        "epoch",
        "train_loss",
        "train_macro_f1",
        "val_loss",
        "val_macro_f1",
        "learning_rate"
    ]

    with open(
        HISTORY_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(history)


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    set_seed(SEED)

    print("=" * 60)
    print("ECG 1D CNN - VERSION 2 TRAINING")
    print("=" * 60)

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

        print(
            "GPU Memory:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / (1024 ** 3),
                2
            ),
            "GB"
        )

        torch.backends.cudnn.benchmark = True

    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    print("\nLoading ECG dataset...")

    (
        train_loader,
        val_loader,
        test_loader,
        normalization
    ) = create_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=0
    )

    print("\nDataset information:")

    print(
        "Training batches:",
        len(train_loader)
    )

    print(
        "Validation batches:",
        len(val_loader)
    )

    print(
        "Testing batches:",
        len(test_loader)
    )

    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    class_weights = get_class_weights(
        train_loader,
        device
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = ECG1DCNN(
        num_classes=NUM_CLASSES
    ).to(device)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("\nModel parameters:", f"{total_parameters:,}")

    # --------------------------------------------------------
    # LOSS
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # --------------------------------------------------------
    # SCHEDULER
    # --------------------------------------------------------

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6
    )

    # --------------------------------------------------------
    # MIXED PRECISION
    # --------------------------------------------------------

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda")
    )

    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    best_val_f1 = -1.0

    best_val_loss = float("inf")

    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(1, EPOCHS + 1):

        print("\n" + "-" * 60)

        print(
            f"EPOCH [{epoch}/{EPOCHS}]"
        )

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        train_loss, train_f1 = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            scaler=scaler
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        val_loss, val_f1 = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device
        )

        # ----------------------------------------------------
        # SCHEDULER
        # ----------------------------------------------------

        scheduler.step(-val_f1)

        current_lr = optimizer.param_groups[0]["lr"]

        # ----------------------------------------------------
        # LOGGING
        # ----------------------------------------------------

        print(
            f"Learning Rate: {current_lr:.7f}"
        )

        print(
            f"Train Loss: {train_loss:.4f}"
        )

        print(
            f"Train Macro F1: {train_f1:.4f}"
        )

        print(
            f"Validation Loss: {val_loss:.4f}"
        )

        print(
            f"Validation Macro F1: {val_f1:.4f}"
        )

        # ----------------------------------------------------
        # HISTORY
        # ----------------------------------------------------

        history.append({

            "epoch": epoch,

            "train_loss": train_loss,

            "train_macro_f1": train_f1,

            "val_loss": val_loss,

            "val_macro_f1": val_f1,

            "learning_rate": current_lr

        })

        save_history(history)

        # ----------------------------------------------------
        # BEST MODEL SELECTION
        # ----------------------------------------------------

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1

            best_val_loss = val_loss

            best_epoch = epoch

            epochs_without_improvement = 0

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_loss=val_loss,
                val_f1=val_f1,
                class_weights=class_weights,
                normalization=normalization
            )

            print(
                "\nBest validation Macro F1 model saved!"
            )

            print(
                "Checkpoint:",
                CHECKPOINT_PATH
            )

        else:

            epochs_without_improvement += 1

            print(
                "\nNo Macro F1 improvement:",
                epochs_without_improvement,
                "/",
                EARLY_STOPPING_PATIENCE
            )

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):

            print(
                "\nEarly stopping triggered."
            )

            break

    # ========================================================
    # TRAINING SUMMARY
    # ========================================================

    print("\n" + "=" * 60)

    print("CNN VERSION 2 TRAINING COMPLETED")

    print("=" * 60)

    print("Best epoch:", best_epoch)

    print(
        "Best validation Macro F1:",
        f"{best_val_f1:.4f}"
    )

    print(
        "Best validation loss:",
        f"{best_val_loss:.4f}"
    )

    print(
        "Checkpoint:",
        CHECKPOINT_PATH
    )

    print(
        "Training history:",
        HISTORY_PATH
    )

    print("\nTest set was not used for model selection.")

    if device.type == "cuda":

        print(
            "Peak GPU memory:",
            round(
                torch.cuda.max_memory_allocated()
                / (1024 ** 3),
                3
            ),
            "GB"
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
