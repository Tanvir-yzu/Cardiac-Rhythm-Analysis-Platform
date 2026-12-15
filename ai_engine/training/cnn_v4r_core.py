"""
CNN V4R training core (PyTorch).

Shared by:
- select_cnn_v4r_variant.py  (DS1 cross-validation, picks a variant)
- train_cnn_v4r.py           (final models, one per seed)
- evaluate_cnn_v4r.py        (DS2 test, once)

The model is the same ECG1DCNN as V4. Only the input
preprocessing, augmentation and class weights change.
"""

import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import f1_score

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from ai_engine.classification.cnn import ECG1DCNN
from ai_engine.training.cnn_v4r_utils import (
    AUGMENT,
    CLASS_NAMES,
    VARIANTS,
    apply_global_norm,
    augment_batch,
    class_weights,
    fit_global_norm,
    preprocess_beats,
)

DATA_FILE = BASE_DIR / "data" / "processed" / "mitbih_beats_ds1_ds2.npz"

BATCH_SIZE = 128
LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.001
MIN_DELTA = 0.0001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# DATA
# ============================================================

def load_beats(data_file=DATA_FILE, splits=("train", "validation", "test")):

    """
    Raw beats of the chosen splits, classes N, S, V, F only.
    Returns dict with X, y (class ids), split, records.
    """

    data_file = Path(data_file)

    if not data_file.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_file}\n"
            "Run ai_engine\\preprocessing\\build_inter_patient_split.py first."
        )

    with np.load(data_file) as data:

        if "records" not in data.files:
            raise ValueError(
                f"{data_file.name} has no record ids. "
                "Rebuild it with build_inter_patient_split.py."
            )

        y = data["y"].astype(str)
        split = data["split"].astype(str)

        keep = np.isin(split, list(splits)) & np.isin(y, CLASS_NAMES)

        out = {
            "X": data["X"][keep].astype(np.float32),
            "y": np.array([CLASS_NAMES.index(v) for v in y[keep]], dtype=np.int64),
            "split": split[keep],
            "records": data["records"].astype(str)[keep],
            "r_peak_samples": data["r_peak_samples"][keep],
        }

    if not np.isfinite(out["X"]).all():
        raise ValueError("ECG beats contain NaN or infinite values.")

    return out


def prepare_inputs(X, variant_name, norm=None):

    """
    Per-beat step, then global normalization.
    Pass norm=None for training beats (it is fitted on them).
    """

    variant = VARIANTS[variant_name]

    X = preprocess_beats(X, variant["beat_norm"])

    if norm is None:
        norm = fit_global_norm(X)

    return apply_global_norm(X, norm), norm


# ============================================================
# LOADERS
# ============================================================

class AugmentCollate:

    """Applies augment_batch to each training batch."""

    def __init__(self, seed, enabled):
        self.rng = np.random.default_rng(seed)
        self.enabled = enabled

    def __call__(self, batch):

        X = np.stack([item[0] for item in batch])
        y = np.array([item[1] for item in batch], dtype=np.int64)

        if self.enabled:
            X = augment_batch(X, self.rng, AUGMENT)

        return (
            torch.from_numpy(X).unsqueeze(1),
            torch.from_numpy(y),
        )


class BeatArray(torch.utils.data.Dataset):

    def __init__(self, X, y):
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


def make_loader(X, y, train, seed, augment=False):

    generator = torch.Generator()
    generator.manual_seed(seed)

    return torch.utils.data.DataLoader(
        BeatArray(X, y),
        batch_size=BATCH_SIZE,
        shuffle=train,
        generator=generator if train else None,
        num_workers=0,
        collate_fn=AugmentCollate(seed, enabled=(train and augment)),
        pin_memory=torch.cuda.is_available(),
    )


# ============================================================
# TRAINING
# ============================================================

def set_seed(seed):

    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def predict_proba(model, X):

    """Softmax probabilities for normalized beats X."""

    model.eval()

    loader = make_loader(X, np.zeros(len(X), dtype=np.int64), train=False, seed=0)

    parts = []

    with torch.inference_mode():

        for signals, _ in loader:

            signals = signals.to(DEVICE, non_blocking=True)

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=(DEVICE.type == "cuda"),
            ):
                outputs = model(signals)

            parts.append(torch.softmax(outputs.float(), dim=1).cpu().numpy())

    return np.concatenate(parts, axis=0)


def macro_f1(y_true, y_pred):

    return float(f1_score(
        y_true, y_pred,
        labels=list(range(len(CLASS_NAMES))),
        average="macro",
        zero_division=0,
    ))


def train_model(
    X_fit, y_fit, X_val, y_val,
    variant_name, seed,
    max_epochs=80, patience=15,
    log_prefix="",
):

    """
    Train one ECG1DCNN. The best epoch is chosen by validation
    Macro F1 (validation = DS1 records only).
    Returns (best_state_dict, info, history).
    """

    variant = VARIANTS[variant_name]

    set_seed(seed)

    counts = np.bincount(y_fit, minlength=len(CLASS_NAMES))

    weights = class_weights(counts, variant["weight_power"])

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE)
    )

    model = ECG1DCNN(num_classes=len(CLASS_NAMES)).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4,
        threshold=0.0001, min_lr=1e-6,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

    fit_loader = make_loader(X_fit, y_fit, train=True, seed=seed, augment=variant["augment"])

    best_f1, best_epoch, stale = -1.0, 0, 0
    best_state = None
    history = []

    for epoch in range(1, max_epochs + 1):

        model.train()

        running, seen = 0.0, 0

        for signals, labels in fit_loader:

            signals = signals.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=(DEVICE.type == "cuda"),
            ):
                loss = criterion(model(signals), labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running += loss.item() * labels.size(0)
            seen += labels.size(0)

        val_pred = predict_proba(model, X_val).argmax(axis=1)
        val_f1 = macro_f1(y_val, val_pred)

        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_f1)

        if val_f1 > best_f1 + MIN_DELTA:
            best_f1, best_epoch, stale = val_f1, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            status = "best"
        else:
            stale += 1
            status = f"no improvement ({stale}/{patience})"

        history.append({
            "epoch": epoch,
            "train_loss": running / max(seen, 1),
            "val_macro_f1": val_f1,
            "learning_rate": lr,
            "best_val_macro_f1": best_f1,
        })

        print(
            f"{log_prefix}epoch {epoch:3d} | loss {running / max(seen, 1):.4f} "
            f"| val macro F1 {val_f1:.4f} | {status}"
        )

        if stale >= patience:
            break

    info = {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "class_counts": counts.tolist(),
        "class_weights": weights.tolist(),
    }

    return best_state, info, history


def load_model(state_dict):

    model = ECG1DCNN(num_classes=len(CLASS_NAMES)).to(DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    return model
