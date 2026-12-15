
import sys
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import f1_score

# ============================================================
# PROJECT ROOT
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

# ============================================================
# PROJECT IMPORTS
# ============================================================

from ai_engine.classification.cnn import ECG1DCNN
from ai_engine.training.dataset import DATA_FILES, create_dataloaders

# ============================================================
# DATA SPLIT
# ============================================================

# "ds1_ds2": de Chazal inter-patient split, classes N, S, V, F
#            (run build_inter_patient_split.py first)
# "legacy":  earlier patient split, classes N, S, V, F, Q
SPLIT_NAME = "ds1_ds2"

SPLIT_CLASSES = {
    "ds1_ds2": ["N", "S", "V", "F"],
    "legacy": ["N", "S", "V", "F", "Q"],
}

DATA_FILE = DATA_FILES[SPLIT_NAME]

# Output names keep the old V4 results for comparison.
FILE_SUFFIX = "" if SPLIT_NAME == "legacy" else f"_{SPLIT_NAME}"

# ============================================================
# CONFIGURATION
# ============================================================

CLASS_NAMES = SPLIT_CLASSES[SPLIT_NAME]
NUM_CLASSES = len(CLASS_NAMES)

BATCH_SIZE = 128
NUM_EPOCHS = 80

LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.001

PATIENCE = 15
MIN_DELTA = 0.0001

NUM_WORKERS = 0
SEED = 42

MODEL_DIR = BASE_DIR / "model_artifacts"
TABLE_DIR = BASE_DIR / "research" / "tables"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = MODEL_DIR / f"cnn_v4{FILE_SUFFIX}_best.pth"
HISTORY_PATH = TABLE_DIR / f"cnn_v4{FILE_SUFFIX}_training_history.csv"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(train_loader):

    """
    Square-root inverse-frequency class weighting.

    weight_i = sqrt(total_samples / class_count_i)

    Normalize weights to mean = 1.

    No oversampling.
    No WeightedRandomSampler.
    No Focal Loss.
    """

    class_counts = np.zeros(
        NUM_CLASSES,
        dtype=np.int64
    )

    print("\nCalculating training class distribution...")

    for _, labels in train_loader:

        labels = labels.detach().cpu().numpy()

        class_counts += np.bincount(
            labels.astype(np.int64),
            minlength=NUM_CLASSES
        )

    if np.any(class_counts == 0):

        raise ValueError(
            "At least one training class has zero samples: "
            f"{class_counts.tolist()}"
        )

    total_samples = int(class_counts.sum())

    weights = np.sqrt(
        total_samples / class_counts.astype(np.float64)
    )

    weights = weights / weights.mean()

    class_weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )

    print("\nTraining class distribution:")

    for index, class_name in enumerate(CLASS_NAMES):

        print(
            f"{class_name}: "
            f"{class_counts[index]:,} samples | "
            f"weight: {weights[index]:.4f}"
        )

    return class_counts, class_weights


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler
):

    model.train()

    running_loss = 0.0
    total_samples = 0

    for signals, labels in loader:

        signals = signals.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=(DEVICE.type == "cuda")
        ):

            outputs = model(signals)

            loss = criterion(
                outputs,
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

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size
        total_samples += batch_size

    return running_loss / max(total_samples, 1)


# ============================================================
# VALIDATION
# ============================================================

def validate(
    model,
    loader,
    criterion
):

    model.eval()

    running_loss = 0.0
    total_samples = 0

    all_targets = []
    all_predictions = []

    with torch.inference_mode():

        for signals, labels in loader:

            signals = signals.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=(DEVICE.type == "cuda")
            ):

                outputs = model(signals)

                loss = criterion(
                    outputs,
                    labels
                )

            predictions = outputs.argmax(dim=1)

            batch_size = labels.size(0)

            running_loss += loss.item() * batch_size
            total_samples += batch_size

            all_targets.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

    y_true = np.asarray(all_targets)
    y_pred = np.asarray(all_predictions)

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

    validation_loss = (
        running_loss / max(total_samples, 1)
    )

    return (
        validation_loss,
        macro_f1,
        weighted_f1
    )


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(SEED)

    print("=" * 70)
    print("ECG CNN VERSION 4 - TRAINING")
    print("=" * 70)

    print(f"Project root: {BASE_DIR}")
    print(f"Device: {DEVICE}")

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("\nTraining configuration:")

    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Weight decay: {WEIGHT_DECAY}")
    print(f"Patience: {PATIENCE}")
    print(f"Data split: {SPLIT_NAME}")
    print(f"Classes: {', '.join(CLASS_NAMES)}")

    print("\nTraining strategy:")

    print("- Original training distribution")
    print("- No WeightedRandomSampler")
    print("- No Focal Loss")
    print("- Square-root inverse-frequency weights")
    print("- Class-weighted CrossEntropyLoss")
    print("- Validation Macro F1 model selection")

    # --------------------------------------------------------
    # LOAD DATASETS
    # --------------------------------------------------------

    print("\nLoading ECG datasets...")

    train_loader, val_loader, _, normalization = (
        create_dataloaders(
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            data_file=DATA_FILE,
            class_names=CLASS_NAMES
        )
    )

    print("\nDataset sizes:")

    print(
        f"Training samples: "
        f"{len(train_loader.dataset):,}"
    )

    print(
        f"Validation samples: "
        f"{len(val_loader.dataset):,}"
    )

    # Test loader is intentionally not used.

    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    class_counts, class_weights = calculate_class_weights(
        train_loader
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = ECG1DCNN(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        f"\nModel parameters: {total_parameters:,}"
    )

    # --------------------------------------------------------
    # LOSS
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # --------------------------------------------------------
    # SCHEDULER
    # --------------------------------------------------------

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=4,
        threshold=0.0001,
        min_lr=1e-6
    )

    # --------------------------------------------------------
    # MIXED PRECISION
    # --------------------------------------------------------

    scaler = torch.cuda.amp.GradScaler(
        enabled=(DEVICE.type == "cuda")
    )

    # --------------------------------------------------------
    # TRAINING STATE
    # --------------------------------------------------------

    best_val_macro_f1 = -1.0
    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    print("\nStarting training...")

    print("=" * 70)

    for epoch in range(1, NUM_EPOCHS + 1):

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler
        )

        (
            val_loss,
            val_macro_f1,
            val_weighted_f1
        ) = validate(
            model,
            val_loader,
            criterion
        )

        current_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(val_macro_f1)

        improved = (
            val_macro_f1 >
            best_val_macro_f1 + MIN_DELTA
        )

        if improved:

            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch

            epochs_without_improvement = 0

            checkpoint = {

                "model_state_dict": copy.deepcopy(
                    model.state_dict()
                ),

                "epoch": epoch,

                "best_val_macro_f1": float(
                    best_val_macro_f1
                ),

                "val_loss": float(val_loss),

                "val_weighted_f1": float(
                    val_weighted_f1
                ),

                "class_names": CLASS_NAMES,

                "split_name": SPLIT_NAME,

                "data_file": DATA_FILE.name,

                "class_counts": class_counts.tolist(),

                "class_weights": (
                    class_weights.detach().cpu().tolist()
                ),

                "normalization": {
                    "mean": float(normalization["mean"]),
                    "std": float(normalization["std"])
                },

                "model_config": {
                    "architecture": "ECG1DCNN",
                    "num_classes": NUM_CLASSES
                },

                "training_config": {
                    "version": "CNN_V4",
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "loss": "ClassWeightedCrossEntropy",
                    "class_weight_method": "sqrt_inverse_frequency",
                    "sampler": "None",
                    "focal_loss": False,
                    "selection_metric": "validation_macro_f1",
                    "seed": SEED
                }
            }

            torch.save(
                checkpoint,
                CHECKPOINT_PATH
            )

            status = "BEST MODEL SAVED"

        else:

            epochs_without_improvement += 1

            status = (
                f"No improvement "
                f"({epochs_without_improvement}/{PATIENCE})"
            )

        # ----------------------------------------------------
        # SAVE HISTORY
        # ----------------------------------------------------

        history.append({

            "epoch": epoch,

            "train_loss": train_loss,

            "val_loss": val_loss,

            "val_macro_f1": val_macro_f1,

            "val_weighted_f1": val_weighted_f1,

            "learning_rate": current_lr,

            "best_val_macro_f1": best_val_macro_f1

        })

        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False
        )

        # ----------------------------------------------------
        # PRINT EPOCH RESULTS
        # ----------------------------------------------------

        print(
            f"\nEpoch [{epoch:03d}/{NUM_EPOCHS}]"
        )

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Macro F1: {val_macro_f1:.4f}")
        print(f"Validation Weighted F1: {val_weighted_f1:.4f}")
        print(f"Learning Rate: {current_lr:.7f}")

        print(f"Status: {status}")

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")

            break

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 70)

    print("CNN VERSION 4 TRAINING COMPLETED")

    print("=" * 70)

    print(f"Best epoch: {best_epoch}")

    print(
        f"Best validation Macro F1: "
        f"{best_val_macro_f1:.4f}"
    )

    print(f"\nCheckpoint: {CHECKPOINT_PATH}")

    print(f"Training history: {HISTORY_PATH}")

    if not CHECKPOINT_PATH.exists():

        raise RuntimeError(
            "Training completed but no checkpoint was saved."
        )

    print("\nNext step:")

    print(
        "python ai_engine\\evaluation\\evaluate_cnn_v4.py"
    )


if __name__ == "__main__":
    main()
