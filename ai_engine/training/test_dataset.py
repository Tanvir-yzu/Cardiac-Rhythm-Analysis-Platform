
"""
ECG PyTorch Dataset Testing Script

Project:
ECG Data Annotation and Abnormal Identification System

Purpose:
1. Load MIT-BIH ECG dataset.
2. Create Train, Validation and Test DataLoaders.
3. Check tensor shapes and data types.
4. Check normalization.
5. Check NaN and infinite values.
6. Check AAMI class distribution.
7. Detect CUDA GPU availability.
"""

import sys
from pathlib import Path

# =====================================================
# 1. Configure Python Project Path
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


# =====================================================
# 2. Import Dependencies
# =====================================================

import numpy as np
import torch

from ai_engine.training.dataset import (
    create_dataloaders,
    CLASS_NAMES,
    LABEL_TO_ID,
    ID_TO_LABEL,
)


# =====================================================
# 3. Device Configuration
# =====================================================

def get_device():

    if torch.cuda.is_available():

        device = torch.device("cuda")

        print("\nCUDA GPU detected!")

        print(
            "GPU Name:",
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

    else:

        device = torch.device("cpu")

        print("\nCUDA GPU not available.")
        print("Using CPU.")

    return device


# =====================================================
# 4. Dataset Information
# =====================================================

def inspect_dataset(
    train_loader,
    val_loader,
    test_loader
):

    print("\n========== DATASET INFORMATION ==========")

    print(
        "Training samples:",
        len(train_loader.dataset)
    )

    print(
        "Validation samples:",
        len(val_loader.dataset)
    )

    print(
        "Testing samples:",
        len(test_loader.dataset)
    )

    total = (
        len(train_loader.dataset)
        + len(val_loader.dataset)
        + len(test_loader.dataset)
    )

    print("Total samples:", total)


# =====================================================
# 5. AAMI Class Information
# =====================================================

def inspect_classes(train_loader):

    print("\n========== AAMI CLASS MAPPING ==========")

    for label_id, class_name in ID_TO_LABEL.items():

        print(
            f"{label_id} = {class_name}"
        )

    print("\n========== TRAIN CLASS DISTRIBUTION ==========")

    labels = train_loader.dataset.y.numpy()

    for class_name in CLASS_NAMES:

        class_id = LABEL_TO_ID[class_name]

        count = np.sum(labels == class_id)

        print(
            f"{class_name}: {count}"
        )


# =====================================================
# 6. Normalization Information
# =====================================================

def inspect_normalization(normalization):

    print("\n========== NORMALIZATION PARAMETERS ==========")

    print(
        "Training mean:",
        normalization["mean"]
    )

    print(
        "Training standard deviation:",
        normalization["std"]
    )

    if normalization["std"] > 0:

        print("Normalization parameters: VALID")

    else:

        print("Normalization parameters: INVALID")


# =====================================================
# 7. Batch Inspection
# =====================================================

def inspect_batch(train_loader):

    print("\n========== BATCH INFORMATION ==========")

    signals, labels = next(iter(train_loader))

    print(
        "Signal shape:",
        tuple(signals.shape)
    )

    print(
        "Label shape:",
        tuple(labels.shape)
    )

    print(
        "Signal dtype:",
        signals.dtype
    )

    print(
        "Label dtype:",
        labels.dtype
    )

    print(
        "Signal device:",
        signals.device
    )

    print(
        "Label device:",
        labels.device
    )

    print("\n========== SIGNAL STATISTICS ==========")

    print(
        "Minimum:",
        signals.min().item()
    )

    print(
        "Maximum:",
        signals.max().item()
    )

    print(
        "Mean:",
        signals.mean().item()
    )

    print(
        "Standard deviation:",
        signals.std().item()
    )

    print(
        "NaN values:",
        torch.isnan(signals).sum().item()
    )

    print(
        "Infinite values:",
        torch.isinf(signals).sum().item()
    )

    print("\n========== LABEL STATISTICS ==========")

    unique_labels, counts = torch.unique(
        labels,
        return_counts=True
    )

    for label_id, count in zip(
        unique_labels.tolist(),
        counts.tolist()
    ):

        class_name = ID_TO_LABEL[label_id]

        print(
            f"{class_name}: {count}"
        )


# =====================================================
# 8. GPU Batch Test
# =====================================================

def test_gpu(train_loader, device):

    print("\n========== GPU BATCH TEST ==========")

    signals, labels = next(iter(train_loader))

    signals = signals.to(device)

    labels = labels.to(device)

    print(
        "Signals transferred to:",
        signals.device
    )

    print(
        "Labels transferred to:",
        labels.device
    )

    # Simple GPU tensor operation.
    result = signals.mean()

    print(
        "GPU/Device calculation result:",
        result.item()
    )

    if device.type == "cuda":

        torch.cuda.synchronize()

        print("CUDA batch test: PASSED")

    else:

        print("CPU batch test: PASSED")


# =====================================================
# 9. Main Function
# =====================================================

def main():

    print("=" * 55)

    print("ECG PYTORCH DATASET TEST")

    print("=" * 55)

    print("\nProject directory:")
    print(BASE_DIR)

    # Device
    device = get_device()

    # Load DataLoaders
    print("\nLoading ECG DataLoaders...")

    (
        train_loader,
        val_loader,
        test_loader,
        normalization
    ) = create_dataloaders(
        batch_size=128
    )

    # Dataset information
    inspect_dataset(
        train_loader,
        val_loader,
        test_loader
    )

    # Class information
    inspect_classes(
        train_loader
    )

    # Normalization
    inspect_normalization(
        normalization
    )

    # Batch
    inspect_batch(
        train_loader
    )

    # GPU
    test_gpu(
        train_loader,
        device
    )

    print("\n" + "=" * 55)

    print("ECG DATASET TEST COMPLETED")

    print("=" * 55)


# =====================================================
# 10. Entry Point
# =====================================================

if __name__ == "__main__":

    main()
