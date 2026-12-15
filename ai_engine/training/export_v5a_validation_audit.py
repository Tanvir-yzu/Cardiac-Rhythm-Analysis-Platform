
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ai_engine.classification.fusion import V5aFusionModel


BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    BASE_DIR / "data" / "processed"
    / "mitbih_v5a_fusion_ready.npz"
)

MODEL_PATH = (
    BASE_DIR / "model_artifacts" / "v5a_fusion"
    / "v5a_fusion_best.pth"
)

OUTPUT_DIR = (
    BASE_DIR / "model_artifacts" / "v5a_fusion"
)

CLASS_NAMES = ["N", "S", "V", "F", "Q"]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}

BATCH_SIZE = 128


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    with np.load(DATASET_PATH, allow_pickle=True) as data:
        X = data["X"].astype(np.float32)
        X_rr = data["X_rr"].astype(np.float32)
        y = data["y"].astype(str)
        split = data["split"].astype(str)
        records = data["record"].astype(str)

        # Optional metadata, if present.
        original_symbol = (
            data["original_symbol"].astype(str)
            if "original_symbol" in data.files
            else None
        )

    val_idx = np.where(split == "validation")[0]

    if len(val_idx) == 0:
        raise ValueError("No validation samples found.")

    # 1. Validation record list
    record_df = pd.DataFrame({
        "record": records[val_idx],
        "actual_class": y[val_idx],
    })

    record_summary = (
        record_df.groupby("record")
        .agg(
            beat_count=("actual_class", "size"),
            N=("actual_class", lambda s: (s == "N").sum()),
            S=("actual_class", lambda s: (s == "S").sum()),
            V=("actual_class", lambda s: (s == "V").sum()),
            F=("actual_class", lambda s: (s == "F").sum()),
            Q=("actual_class", lambda s: (s == "Q").sum()),
        )
        .reset_index()
        .sort_values("record")
    )

    record_summary.to_csv(
        OUTPUT_DIR / "v5a_validation_record_list.csv",
        index=False
    )

    # 2. Load best checkpoint
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = V5aFusionModel(
        num_classes=5,
        rr_features=5
    ).to(device)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    X_val = torch.from_numpy(X[val_idx]).float().unsqueeze(1)
    RR_val = torch.from_numpy(X_rr[val_idx]).float()

    predictions = []

    with torch.no_grad():
        for start in range(0, len(val_idx), BATCH_SIZE):
            end = start + BATCH_SIZE

            ecg_batch = X_val[start:end].to(device)
            rr_batch = RR_val[start:end].to(device)

            logits = model(ecg_batch, rr_batch)
            pred = logits.argmax(dim=1).cpu().numpy()

            predictions.extend(pred)

    y_pred = np.array(
        [CLASS_NAMES[i] for i in predictions]
    )

    y_true = y[val_idx]

    # 3. Audit S -> V and S -> N
    audit_mask = (
        (y_true == "S")
        & np.isin(y_pred, ["V", "N"])
    )

    audit = pd.DataFrame({
        "dataset_index": val_idx[audit_mask],
        "record": records[val_idx][audit_mask],
        "actual_class": y_true[audit_mask],
        "predicted_class": y_pred[audit_mask],
        "log_pre_rr": X_rr[val_idx][audit_mask, 0],
        "log_post_rr": X_rr[val_idx][audit_mask, 1],
        "log_local_median_rr": X_rr[val_idx][audit_mask, 2],
        "pre_rr_ratio": X_rr[val_idx][audit_mask, 3],
        "post_rr_ratio": X_rr[val_idx][audit_mask, 4],
    })

    if original_symbol is not None:
        audit["original_symbol"] = (
            original_symbol[val_idx][audit_mask]
        )
    else:
        audit["original_symbol"] = "NOT_AVAILABLE"

    audit.to_csv(
        OUTPUT_DIR / "v5a_validation_S_misclassification_audit.csv",
        index=False
    )

    print("\nValidation records:")
    print(record_summary.to_string(index=False))

    print("\nS misclassification counts:")
    print(audit["predicted_class"].value_counts())

    print("\nSaved:")
    print(OUTPUT_DIR / "v5a_validation_record_list.csv")
    print(
        OUTPUT_DIR
        / "v5a_validation_S_misclassification_audit.csv"
    )

    if original_symbol is None:
        print(
            "\nWARNING: original_symbol is missing from NPZ. "
            "The symbol column cannot be audited yet."
        )


if __name__ == "__main__":
    main()
