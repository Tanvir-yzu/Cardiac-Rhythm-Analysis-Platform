"""
V5a-R1 training: 1D-CNN morphology branch + RR-feature branch (V5aFusionModel),
4 AAMI classes (N, S, V, F), de Chazal inter-patient protocol.

Model selection:   validation Macro F1 (DS1 validation records only).
Early stopping:    on validation Macro F1.
Test (DS2):        evaluated exactly once, after training, with the selected
                   checkpoint. Test data never influences training,
                   checkpointing, early stopping or the LR schedule.

Run from the project root:
    python -m ai_engine.training.train_v5a_r1 --variant clean
"""

import os

# Must be set before CUDA initialises (deterministic cuBLAS).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from pathlib import Path
import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from ai_engine.classification.fusion import V5aFusionModel


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "processed" / "v5a_r1"
ARTIFACT_ROOT = BASE_DIR / "model_artifacts" / "v5a_r1"

CLASS_NAMES = ["N", "S", "V", "F"]
CLASS_TO_INDEX = {c: i for i, c in enumerate(CLASS_NAMES)}

# Hyper-parameters carried over unchanged from V5a.
BATCH_SIZE = 128
EPOCHS = 80
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 5e-4
PATIENCE = 15
MIN_DELTA = 1e-4
GRAD_CLIP = 1.0
LR_FACTOR = 0.5
LR_PATIENCE = 5
MIN_LR = 1e-6


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # warn_only: a few CUDA kernels (e.g. adaptive pooling backward) have no
    # deterministic implementation; PyTorch warns instead of failing.
    torch.use_deterministic_algorithms(True, warn_only=True)


# ============================================================
# DATA
# ============================================================

def load_dataset(variant):

    path = DATA_DIR / f"mitbih_v5a_r1_{variant}.npz"

    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run build_v5a_r1_dataset first."
        )

    with np.load(path, allow_pickle=False) as d:
        data = {k: d[k] for k in d.files}

    n = len(data["X"])

    if data["X"].shape[1] != 360:
        raise ValueError(f"Unexpected window length {data['X'].shape}")

    if not np.isfinite(data["X"]).all() or not np.isfinite(data["X_rr"]).all():
        raise ValueError("Non-finite values in inputs.")

    if list(data["class_names"]) != CLASS_NAMES:
        raise ValueError(f"Class mismatch: {list(data['class_names'])}")

    for key in ["y", "split", "beat_uid", "record_id", "patient_id",
                "original_symbol"]:
        if len(data[key]) != n:
            raise ValueError(f"{key} length mismatch")

    # Patient leakage guard: validation must share no patient with train or
    # test (model selection must be clean in both variants).
    split = data["split"]
    pid = data["patient_id"]
    val_p = set(pid[split == "validation"])
    if val_p & set(pid[split == "train"]) or val_p & set(pid[split == "test"]):
        raise ValueError("Validation patient overlap detected.")

    if variant == "clean":
        if set(pid[split == "train"]) & set(pid[split == "test"]):
            raise ValueError("Train/test patient overlap in clean variant.")

    data["y_idx"] = np.array(
        [CLASS_TO_INDEX[c] for c in data["y"]], dtype=np.int64
    )

    return data


def make_loader(data, idx, shuffle, seed):

    ds = TensorDataset(
        torch.from_numpy(data["X"][idx]).unsqueeze(1),
        torch.from_numpy(data["X_rr"][idx]),
        torch.from_numpy(data["y_idx"][idx]),
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
        drop_last=False,
    )


def class_weights(y_train):

    counts = np.bincount(y_train, minlength=len(CLASS_NAMES)).astype(np.float64)

    if (counts == 0).any():
        raise ValueError(f"Empty training class: {counts}")

    w = 1.0 / np.sqrt(counts)
    w = w / w.mean()

    return torch.tensor(w, dtype=torch.float32), counts


# ============================================================
# TRAIN / EVALUATE
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp):

    model.train()
    total_loss, total = 0.0, 0

    for ecg, rr, labels in loader:

        ecg = ecg.to(device, non_blocking=True)
        rr = rr.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=amp):
            loss = criterion(model(ecg, rr), labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * labels.size(0)
        total += labels.size(0)

    return total_loss / total


@torch.no_grad()
def predict(model, loader, criterion, device, amp):

    model.eval()
    total_loss, total = 0.0, 0
    preds, targets, probs = [], [], []

    for ecg, rr, labels in loader:

        ecg = ecg.to(device, non_blocking=True)
        rr = rr.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=amp):
            logits = model(ecg, rr)
            loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        total += labels.size(0)

        p = torch.softmax(logits.float(), dim=1)
        probs.append(p.cpu().numpy())
        preds.append(p.argmax(1).cpu().numpy())
        targets.append(labels.cpu().numpy())

    return (
        total_loss / total,
        np.concatenate(targets),
        np.concatenate(preds),
        np.concatenate(probs),
    )


def metrics(y_true, y_pred):

    labels = list(range(len(CLASS_NAMES)))

    report = classification_report(
        y_true, y_pred, labels=labels, target_names=CLASS_NAMES,
        output_dict=True, zero_division=0,
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # Specificity per class (one-vs-rest), commonly reported for AAMI.
    spec = {}
    for k, c in enumerate(CLASS_NAMES):
        tn = cm.sum() - cm[k, :].sum() - cm[:, k].sum() + cm[k, k]
        fp = cm[:, k].sum() - cm[k, k]
        spec[c] = float(tn / (tn + fp)) if (tn + fp) else 0.0

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels,
                                   average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels,
                                      average="weighted", zero_division=0)),
        "per_class": {
            c: {
                "precision_ppv": float(report[c]["precision"]),
                "recall_sensitivity": float(report[c]["recall"]),
                "specificity": spec[c],
                "f1": float(report[c]["f1-score"]),
                "support": int(report[c]["support"]),
            }
            for c in CLASS_NAMES
        },
        "confusion_matrix": cm.tolist(),
    }


def save_split_outputs(out_dir, name, m, data, idx, y_true, y_pred, probs):

    pd.DataFrame(
        m["confusion_matrix"],
        index=[f"true_{c}" for c in CLASS_NAMES],
        columns=[f"pred_{c}" for c in CLASS_NAMES],
    ).to_csv(out_dir / f"{name}_confusion_matrix.csv")

    pd.DataFrame(m["per_class"]).T.to_csv(
        out_dir / f"{name}_classification_report.csv"
    )

    pred = pd.DataFrame({
        "beat_uid": data["beat_uid"][idx],
        "record_id": data["record_id"][idx],
        "patient_id": data["patient_id"][idx],
        "annotation_sample": data["annotation_sample"][idx],
        "original_symbol": data["original_symbol"][idx],
        "true_label": [CLASS_NAMES[i] for i in y_true],
        "pred_label": [CLASS_NAMES[i] for i in y_pred],
        "morphology_excluded": data["morphology_excluded"][idx],
    })

    for k, c in enumerate(CLASS_NAMES):
        pred[f"prob_{c}"] = probs[:, k]

    pred.to_csv(out_dir / f"{name}_predictions.csv", index=False)

    # Error breakdown by original MIT-BIH symbol.
    pd.crosstab(
        [pred["original_symbol"], pred["true_label"]], pred["pred_label"]
    ).reindex(columns=CLASS_NAMES, fill_value=0).to_csv(
        out_dir / f"{name}_symbol_confusion.csv"
    )


def print_metrics(title, m):

    print(f"\n{title}")
    print(f"  Accuracy    : {m['accuracy']:.4f}")
    print(f"  Macro F1    : {m['macro_f1']:.4f}")
    print(f"  Weighted F1 : {m['weighted_f1']:.4f}")
    print("  class  support  Se(recall)  +P(PPV)  Sp      F1")
    for c, v in m["per_class"].items():
        print(f"  {c:5s}  {v['support']:7d}  {v['recall_sensitivity']:.4f}"
              f"      {v['precision_ppv']:.4f}   {v['specificity']:.4f}"
              f"  {v['f1']:.4f}")
    print("  Confusion matrix (rows=true N,S,V,F):")
    for row in m["confusion_matrix"]:
        print("   ", " ".join(f"{v:6d}" for v in row))


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["clean", "standard"],
                        default="clean")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    set_seed(args.seed)

    out_dir = ARTIFACT_ROOT / f"{args.variant}_seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = out_dir / "v5a_r1_best.pth"

    if checkpoint_path.exists():
        raise FileExistsError(
            f"{checkpoint_path} exists. Move or rename it before re-training "
            f"(checkpoints are never overwritten)."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"

    print("=" * 70)
    print(f"V5a-R1 TRAINING  variant={args.variant}  seed={args.seed}")
    print("=" * 70)
    print("Device:", torch.cuda.get_device_name(0) if amp else "CPU")

    data = load_dataset(args.variant)
    split = data["split"]

    idx = {s: np.where(split == s)[0] for s in ["train", "validation", "test"]}

    for s, i in idx.items():
        counts = np.bincount(data["y_idx"][i], minlength=4)
        print(f"  {s:10s} {len(i):6d}  " +
              "  ".join(f"{c}={n}" for c, n in zip(CLASS_NAMES, counts)))

    train_loader = make_loader(data, idx["train"], True, args.seed)
    train_eval_loader = make_loader(data, idx["train"], False, args.seed)
    val_loader = make_loader(data, idx["validation"], False, args.seed)

    weights, _ = class_weights(data["y_idx"][idx["train"]])
    print("Class weights (sqrt inverse frequency):",
          dict(zip(CLASS_NAMES, np.round(weights.numpy(), 4))))

    model = V5aFusionModel(
        num_classes=len(CLASS_NAMES),
        rr_features=data["X_rr"].shape[1],
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=LR_FACTOR, patience=LR_PATIENCE,
        min_lr=MIN_LR,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    history = []
    best_f1, best_epoch, stale = -1.0, 0, 0
    start = time.time()

    for epoch in range(1, args.epochs + 1):

        train_loss = train_one_epoch(model, train_loader, criterion,
                                     optimizer, scaler, device, amp)

        val_loss, vt, vp, _ = predict(model, val_loader, criterion, device, amp)
        vm = metrics(vt, vp)

        scheduler.step(vm["macro_f1"])
        lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": vm["accuracy"],
            "val_macro_f1": vm["macro_f1"],
            "val_weighted_f1": vm["weighted_f1"],
            **{f"val_f1_{c}": vm["per_class"][c]["f1"] for c in CLASS_NAMES},
            "lr": lr,
        })

        improved = vm["macro_f1"] > best_f1 + MIN_DELTA

        if improved:
            best_f1, best_epoch, stale = vm["macro_f1"], epoch, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_macro_f1": best_f1,
                "class_names": CLASS_NAMES,
                "rr_feature_names": data["rr_feature_names"].tolist(),
                "variant": args.variant,
                "seed": args.seed,
            }, checkpoint_path)
        else:
            stale += 1

        print(f"Epoch {epoch:3d} | train_loss {train_loss:.4f} | "
              f"val_loss {val_loss:.4f} | val_macroF1 {vm['macro_f1']:.4f} | "
              f"S {vm['per_class']['S']['f1']:.3f} "
              f"V {vm['per_class']['V']['f1']:.3f} "
              f"F {vm['per_class']['F']['f1']:.3f} | lr {lr:.1e}"
              + ("  *best*" if improved else ""))

        if stale >= PATIENCE:
            print(f"Early stopping at epoch {epoch} "
                  f"(no improvement for {PATIENCE} epochs).")
            break

    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)

    # --------------------------------------------------------
    # Final evaluation with the selected checkpoint.
    # --------------------------------------------------------

    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])

    results = {
        "variant": args.variant,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "selection_metric": "validation macro F1",
        "training_time_minutes": round((time.time() - start) / 60, 2),
    }

    for name, loader in [("train", train_eval_loader),
                         ("validation", val_loader)]:
        _, t, p, pr = predict(model, loader, criterion, device, amp)
        m = metrics(t, p)
        results[name] = m
        save_split_outputs(out_dir, name, m, data, idx[name], t, p, pr)
        print_metrics(f"{name.upper()} (selected checkpoint, epoch {best_epoch})", m)

    # Test: evaluated once, after model selection is final.
    test_loader = make_loader(data, idx["test"], False, args.seed)
    _, t, p, pr = predict(model, test_loader, criterion, device, amp)
    m = metrics(t, p)
    results["test"] = m
    save_split_outputs(out_dir, "test", m, data, idx["test"], t, p, pr)
    print_metrics("TEST (DS2, evaluated once)", m)

    qc = data["morphology_excluded"][idx["test"]] == 0
    results["test_quality_controlled"] = metrics(t[qc], p[qc])
    results["test_quality_controlled"]["excluded_beats"] = int((~qc).sum())

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"\nArtifacts saved to: {out_dir}")


if __name__ == "__main__":
    main()
