
"""
PyTorch ECG Dataset and DataLoader

MIT-BIH Arrhythmia Database
AAMI 5-class classification
"""

import sys

import numpy as np
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader


# =====================================================
# Project Configuration
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from ai_engine.preprocessing.splits import (
    AAMI_EVAL_CLASSES,
    split_mask,
)

# Earlier patient split (CNN V1 to V4 results).
DATA_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "mitbih_beats.npz"
)

# De Chazal DS1 / DS2 inter-patient split.
# Built by ai_engine/preprocessing/build_inter_patient_split.py
INTER_PATIENT_DATA_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "mitbih_beats_ds1_ds2.npz"
)

DATA_FILES = {
    "legacy": DATA_FILE,
    "ds1_ds2": INTER_PATIENT_DATA_FILE,
}

CLASS_NAMES = ["N", "S", "V", "F", "Q"]

ALL_AAMI_LABELS = ["N", "S", "V", "F", "Q"]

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

def load_ecg_datasets(
    data_file=DATA_FILE,
    class_names=CLASS_NAMES
):

    data_file = Path(data_file)

    class_names = list(class_names)

    label_to_id = {
        name: index
        for index, name in enumerate(class_names)
    }

    if not data_file.exists():

        raise FileNotFoundError(
            f"Dataset not found: {data_file}"
        )

    print("Reading:", data_file)

    with np.load(data_file) as data:

        X = data["X"].astype(np.float32)

        y = data["y"].astype(str)

        split = data["split"].astype(str)

    if len(X) == 0:

        raise ValueError("ECG dataset is empty.")

    if not np.isfinite(X).all():

        raise ValueError(
            "ECG dataset contains NaN or infinite values."
        )

    unknown_labels = set(y) - set(ALL_AAMI_LABELS)

    if unknown_labels:

        raise ValueError(
            f"Unknown AAMI labels: {unknown_labels}"
        )

    # Beats outside class_names (for example Q in the
    # inter-patient split) are not used.
    y_encoded = np.array(
        [label_to_id.get(label, -1) for label in y],
        dtype=np.int64
    )

    # -------------------------------------------------
    # Split masks
    # -------------------------------------------------

    train_mask = split_mask(
        split, y, "train", class_names
    )

    val_mask = split_mask(
        split, y, "validation", class_names
    )

    test_mask = split_mask(
        split, y, "test", class_names
    )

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
    num_workers=0,
    data_file=DATA_FILE,
    class_names=CLASS_NAMES
):

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    (
        train_dataset,
        val_dataset,
        test_dataset,
        normalization
    ) = load_ecg_datasets(
        data_file=data_file,
        class_names=class_names
    )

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


# =====================================================
# Beat Details for One Split
# =====================================================

def load_split_details(
    split_name,
    data_file=INTER_PATIENT_DATA_FILE,
    class_names=AAMI_EVAL_CLASSES
):

    """
    Record id, R-peak sample and annotation symbol for
    every beat of one split, in the same order as the
    split's DataLoader (shuffle=False).
    """

    data_file = Path(data_file)

    with np.load(data_file) as data:

        missing = [
            key
            for key in ["records", "r_peak_samples"]
            if key not in data.files
        ]

        if missing:
            raise ValueError(
                f"{data_file.name} has no {missing}. "
                "Rebuild it with "
                "build_inter_patient_split.py."
            )

        y = data["y"].astype(str)
        split = data["split"].astype(str)

        mask = split_mask(
            split, y, split_name, class_names
        )

        details = {
            "record": data["records"].astype(str)[mask],
            "r_peak_sample": data["r_peak_samples"][mask],
            "true_label": y[mask],
        }

        if "annotation_symbols" in data.files:

            details["annotation_symbol"] = (
                data["annotation_symbols"].astype(str)[mask]
            )

    return details
