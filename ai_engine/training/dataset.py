
"""
PyTorch ECG Dataset and DataLoader

MIT-BIH Arrhythmia Database
AAMI 5-class classification
"""

import numpy as np
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader


# =====================================================
# Project Configuration
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "mitbih_beats.npz"
)

CLASS_NAMES = ["N", "S", "V", "F", "Q"]

LABEL_TO_ID = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}

ID_TO_LABEL = {
    index: name
    for name, index in LABEL_TO_ID.items()
}


# =====================================================
# ECG Dataset Class
# =====================================================

class ECGDataset(Dataset):

    def __init__(self, X, y):

        X = np.asarray(X, dtype=np.float32)

        y = np.asarray(y, dtype=np.int64)

        if X.ndim != 2:
            raise ValueError(
                f"Expected X shape [samples, time], got {X.shape}"
            )

        if len(X) != len(y):
            raise ValueError(
                "ECG signals and labels have different lengths."
            )

        self.X = torch.from_numpy(
            np.ascontiguousarray(X)
        )

        # CNN format: [samples, channels, time]
        self.X = self.X.unsqueeze(1)

        self.y = torch.from_numpy(
            np.ascontiguousarray(y)
        )

    def __len__(self):

        return len(self.X)

    def __getitem__(self, index):

        return self.X[index], self.y[index]


# =====================================================
# Load and Normalize Dataset
# =====================================================

def load_ecg_datasets():

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    print("Reading:", DATA_FILE)

    with np.load(DATA_FILE) as data:

        X = data["X"].astype(np.float32)

        y = data["y"].astype(str)

        split = data["split"].astype(str)

    if len(X) == 0:

        raise ValueError("ECG dataset is empty.")

    if not np.isfinite(X).all():

        raise ValueError(
            "ECG dataset contains NaN or infinite values."
        )

    unknown_labels = set(y) - set(CLASS_NAMES)

    if unknown_labels:

        raise ValueError(
            f"Unknown AAMI labels: {unknown_labels}"
        )

    y_encoded = np.array(
        [LABEL_TO_ID[label] for label in y],
        dtype=np.int64
    )

    # -------------------------------------------------
    # Split masks
    # -------------------------------------------------

    train_mask = split == "train"

    val_mask = split == "validation"

    test_mask = split == "test"

    if not train_mask.any():
        raise ValueError("Training split is empty.")

    if not val_mask.any():
        raise ValueError("Validation split is empty.")

    if not test_mask.any():
        raise ValueError("Test split is empty.")

    # -------------------------------------------------
    # Train-only normalization
    # -------------------------------------------------

    train_mean = float(
        X[train_mask].mean()
    )

    train_std = float(
        X[train_mask].std()
    )

    if train_std < 1e-8:

        raise ValueError(
            "Training standard deviation is too small."
        )

    print("\nNormalization:")
    print("Mean:", train_mean)
    print("Std:", train_std)

    X = (X - train_mean) / train_std

    # -------------------------------------------------
    # Create datasets
    # -------------------------------------------------

    train_dataset = ECGDataset(
        X[train_mask],
        y_encoded[train_mask]
    )

    val_dataset = ECGDataset(
        X[val_mask],
        y_encoded[val_mask]
    )

    test_dataset = ECGDataset(
        X[test_mask],
        y_encoded[test_mask]
    )

    normalization = {
        "mean": train_mean,
        "std": train_std,
    }

    return (
        train_dataset,
        val_dataset,
        test_dataset,
        normalization
    )


# =====================================================
# Create DataLoaders
# =====================================================

def create_dataloaders(
    batch_size=128,
    num_workers=0
):

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    (
        train_dataset,
        val_dataset,
        test_dataset,
        normalization
    ) = load_ecg_datasets()

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        normalization
    )
