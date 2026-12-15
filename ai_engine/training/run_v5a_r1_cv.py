"""
DS1 patient-grouped nested cross-validation for V5a-R1.

Arms
  baseline : original V5a-R1 RR features (X_rr_raw of the clean dataset)
  patnorm  : patient-normalised RR features (build_rr_patient_normalized)

For held-out fold k:
  fit folds        : all except k and (k+1) mod 5 (~60 % of DS1)
  inner validation : (k+1) mod 5 -> checkpoint selection (Macro F1),
                     early stopping, LR schedule
  held-out         : k -> cross-validation estimate only

RR median imputation and z-scaling are fitted on the fit folds of each run.
Architecture, optimiser and all hyper-parameters are imported unchanged
from train_v5a_r1.py.

DS2 protection: only data/processed/v5a_r1_cv/*.npz are read (DS1 rows only)
and the script stops if any DS2 record ID is present.

Resumable: a run is complete when its metrics.json exists; complete runs are
skipped. An incomplete run directory is renamed (never deleted/overwritten).

    python -m ai_engine.training.run_v5a_r1_cv --dry-run
    python -m ai_engine.training.run_v5a_r1_cv
    python -m ai_engine.training.run_v5a_r1_cv --arms baseline --seeds 0 --folds 0
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ai_engine.classification.fusion import V5aFusionModel
from ai_engine.training.build_v5a_r1_dataset import DS2
from ai_engine.training import train_v5a_r1 as base


BASE_DIR = Path(__file__).resolve().parents[2]
CV_DATA = BASE_DIR / "data" / "processed" / "v5a_r1_cv"
TABLE_DIR = BASE_DIR / "research" / "tables" / "v5a_r1_cv"
OUT_ROOT = BASE_DIR / "model_artifacts" / "v5a_r1_cv"

INPUT_NPZ = CV_DATA / "ds1_clean_inputs.npz"
PATNORM_NPZ = CV_DATA / "rr_patient_normalized_ds1.npz"
CONFIG_JSON = TABLE_DIR / "experiment_config.json"

ARMS = ["baseline", "patnorm"]
SEEDS = [0, 1, 2, 3, 4]
K = 5
CLASS_NAMES = base.CLASS_NAMES

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261204


def inner_fold(k):

    return (k + 1) % K


# ============================================================
# PRE-REGISTERED CONFIGURATION
# ============================================================

def experiment_config():

    return {
        "experiment": "V5a-R1 DS1 grouped nested CV: baseline vs patnorm RR",
        "dataset": "V5a-R1 clean, DS1 only (21 patients, record 201 excluded)",
        "ds2_policy": "protected; not read by any CV script",
        "arms": {
            "baseline": "log_pre_rr, log_post_rr, log_local_median_rr, "
                        "pre_rr_ratio, post_rr_ratio",
            "patnorm": "log(pre/B), log(post/B), log(local_median/B), "
                       "pre_rr_ratio, post_rr_ratio; B = causal median of "
                       "paired-average RR over previous 300 s, >= 3 pairs",
        },
        "seeds": SEEDS,
        "folds": K,
        "rotation": "held-out k; inner validation (k+1) mod 5; fit = other 3",
        "fit_fraction": "about 57-62% of DS1 per rotation (not 80/20 CV)",
        "rr_preprocessing": "median imputation + z-score fitted on fit folds",
        "model": "V5aFusionModel(num_classes=4, rr_features=5), unchanged",
        "hyperparameters": {
            "batch_size": base.BATCH_SIZE,
            "max_epochs": base.EPOCHS,
            "learning_rate": base.LEARNING_RATE,
            "weight_decay": base.WEIGHT_DECAY,
            "early_stopping_patience": base.PATIENCE,
            "min_delta": base.MIN_DELTA,
            "grad_clip": base.GRAD_CLIP,
            "lr_scheduler": f"ReduceLROnPlateau(max, factor={base.LR_FACTOR}, "
                            f"patience={base.LR_PATIENCE}, min_lr={base.MIN_LR})",
            "loss": "cross-entropy, sqrt inverse-frequency class weights "
                    "(fit folds)",
            "optimizer": "AdamW",
            "amp": "float16 autocast on CUDA",
        },
        "selection_metric": "inner-validation Macro F1 (4 classes)",
        "primary_endpoint": "pooled out-of-fold Macro F1 over DS1 "
                            "(5 held-out folds concatenated), per seed",
        "decision_rule": {
            "statement": "patnorm is declared better on DS1 only if (a) the "
                         "mean over seeds of delta = pooled Macro F1(patnorm) "
                         "- pooled Macro F1(baseline) is > 0 AND (b) the lower "
                         "bound of the paired patient-level bootstrap 95% "
                         "percentile CI of the seed-averaged delta is > 0. "
                         "Otherwise: no evidence of improvement.",
            "bootstrap": {
                "unit": "patient (21 DS1 patients), resampled with replacement",
                "pairing": "the same resampled patients are used for both "
                           "arms and all seeds in each replicate",
                "statistic": "mean over seeds of pooled Macro F1 delta",
                "resamples": BOOTSTRAP_RESAMPLES,
                "rng_seed": BOOTSTRAP_SEED,
            },
            "seed_variability": "reported separately as SD of per-seed delta",
            "secondary_descriptive": "S sensitivity and S positive "
                                     "predictivity (no significance testing)",
        },
    }


def write_or_check_config():

    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    cfg = experiment_config()
    text = json.dumps(cfg, indent=2, sort_keys=True)

    if CONFIG_JSON.exists():
        stored = CONFIG_JSON.read_text(encoding="utf-8")
        if stored != text:
            raise RuntimeError(
                "experiment_config.json differs from the current code. "
                "The pre-registered configuration must not change."
            )
        return

    CONFIG_JSON.write_text(text, encoding="utf-8")

    rows = []
    def flatten(prefix, obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                flatten(f"{prefix}.{key}" if prefix else key, value)
        else:
            rows.append({"parameter": prefix, "value": json.dumps(obj)})
    flatten("", cfg)
    pd.DataFrame(rows).to_csv(TABLE_DIR / "experiment_config.csv", index=False)

    print(f"Pre-registered configuration written: {CONFIG_JSON}")
    print("SHA-256:", hashlib.sha256(text.encode()).hexdigest())


# ============================================================
# DATA
# ============================================================

def load_inputs():

    with np.load(INPUT_NPZ, allow_pickle=False) as d:
        data = {k: d[k] for k in d.files}

    with np.load(PATNORM_NPZ, allow_pickle=False) as d:
        pn = {k: d[k] for k in d.files}

    if set(data["record_id"]) & set(DS2):
        raise RuntimeError("DS2 record present in CV inputs.")

    if not np.array_equal(data["beat_uid"], pn["beat_uid"]):
        raise RuntimeError("Patient-normalised features not aligned by beat_uid.")

    if list(data["class_names"]) != CLASS_NAMES:
        raise RuntimeError("Class mismatch.")

    data["y_idx"] = np.array(
        [CLASS_NAMES.index(c) for c in data["y"]], dtype=np.int64
    )

    data["rr_raw"] = {
        "baseline": data["X_rr_raw"].astype(np.float64),
        "patnorm": pn["X_rr_raw"].astype(np.float64),
    }
    data["rr_names"] = {
        "baseline": data["rr_feature_names"].tolist(),
        "patnorm": pn["rr_feature_names"].tolist(),
    }

    return data


def role_masks(fold, k):

    return {
        "fit": (fold != k) & (fold != inner_fold(k)),
        "inner_validation": fold == inner_fold(k),
        "held_out": fold == k,
    }


def check_roles(masks, patient_id):

    sets = {r: set(patient_id[m]) for r, m in masks.items()}

    for a in sets:
        for b in sets:
            if a < b and sets[a] & sets[b]:
                raise RuntimeError(f"Patient overlap between {a} and {b}")

    total = sum(int(m.sum()) for m in masks.values())
    if total != len(patient_id):
        raise RuntimeError("Roles do not cover DS1 exactly once.")


def fit_rr_preprocessor(raw, fit_mask):
    """Median imputation + z-score, both estimated on fit rows only."""

    raw = np.asarray(raw, dtype=np.float64)

    medians = np.nanmedian(raw[fit_mask], axis=0)
    if not np.isfinite(medians).all():
        raise ValueError("Feature with no valid fit values.")

    imputed = np.where(np.isnan(raw), medians, raw)

    means = imputed[fit_mask].mean(axis=0)
    stds = imputed[fit_mask].std(axis=0, ddof=0)
    stds[stds < 1e-8] = 1.0

    scaled = ((imputed - means) / stds).astype(np.float32)

    if not np.isfinite(scaled).all():
        raise ValueError("Non-finite scaled RR features.")

    return scaled, {
        "medians": medians.tolist(),
        "means": means.tolist(),
        "stds": stds.tolist(),
    }


# ============================================================
# ONE RUN
# ============================================================

def run_one(arm, seed, k, data, device, dry_run=False):

    out = OUT_ROOT / arm / f"seed{seed}" / f"fold{k}"

    if (out / "metrics.json").exists():
        print(f"[skip] {arm} seed{seed} fold{k}: already complete")
        return "skipped"

    masks = role_masks(data["fold"], k)
    check_roles(masks, data["patient_id"])

    X_rr, params = fit_rr_preprocessor(data["rr_raw"][arm], masks["fit"])

    counts = {
        role: np.bincount(data["y_idx"][m], minlength=4).tolist()
        for role, m in masks.items()
    }

    header = (f"{arm} seed{seed} fold{k} | inner fold {inner_fold(k)} | "
              + " | ".join(f"{r}: {c}" for r, c in counts.items()))

    if dry_run:
        print("[dry-run]", header)
        return "dry-run"

    if out.exists():
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out.rename(out.parent / f"fold{k}_incomplete_{stamp}")

    out.mkdir(parents=True)

    print("\n" + "=" * 70)
    print(header)
    print("=" * 70)

    base.set_seed(seed)

    run_data = {"X": data["X"], "X_rr": X_rr, "y_idx": data["y_idx"]}
    idx = {r: np.where(m)[0] for r, m in masks.items()}

    fit_loader = base.make_loader(run_data, idx["fit"], True, seed)
    eval_loaders = {
        r: base.make_loader(run_data, idx[r], False, seed) for r in idx
    }

    weights, _ = base.class_weights(data["y_idx"][idx["fit"]])

    amp = device.type == "cuda"

    model = V5aFusionModel(num_classes=4, rr_features=X_rr.shape[1]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LEARNING_RATE,
                                  weight_decay=base.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=base.LR_FACTOR,
        patience=base.LR_PATIENCE, min_lr=base.MIN_LR,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    ckpt = out / "best.pth"
    history = []
    best_f1, best_epoch, stale = -1.0, 0, 0
    start = time.time()

    for epoch in range(1, base.EPOCHS + 1):

        fit_loss = base.train_one_epoch(model, fit_loader, criterion,
                                        optimizer, scaler, device, amp)

        val_loss, vt, vp, _ = base.predict(
            model, eval_loaders["inner_validation"], criterion, device, amp)
        vm = base.metrics(vt, vp)

        scheduler.step(vm["macro_f1"])

        history.append({
            "epoch": epoch,
            "fit_loss": fit_loss,
            "inner_val_loss": val_loss,
            "inner_val_macro_f1": vm["macro_f1"],
            "inner_val_accuracy": vm["accuracy"],
            **{f"inner_val_f1_{c}": vm["per_class"][c]["f1"]
               for c in CLASS_NAMES},
            "lr": optimizer.param_groups[0]["lr"],
        })

        if vm["macro_f1"] > best_f1 + base.MIN_DELTA:
            best_f1, best_epoch, stale = vm["macro_f1"], epoch, 0
            torch.save({"model_state_dict": model.state_dict(),
                        "epoch": epoch, "arm": arm, "seed": seed,
                        "held_out_fold": k}, ckpt)
        else:
            stale += 1

        print(f"  epoch {epoch:3d} fit_loss {fit_loss:.4f} "
              f"val_loss {val_loss:.4f} val_macroF1 {vm['macro_f1']:.4f}")

        if stale >= base.PATIENCE:
            break

    pd.DataFrame(history).to_csv(out / "history.csv", index=False)

    state = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])

    result = {
        "arm": arm, "seed": seed, "held_out_fold": k,
        "inner_validation_fold": inner_fold(k),
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "minutes": round((time.time() - start) / 60, 2),
        "rr_feature_names": data["rr_names"][arm],
        "rr_preprocessor": params,
        "class_counts": counts,
        "patients": {r: sorted(set(data["patient_id"][m]))
                     for r, m in masks.items()},
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if amp else "cpu",
        },
    }

    for role, loader in eval_loaders.items():

        _, t, p, pr = base.predict(model, loader, criterion, device, amp)
        result[role] = base.metrics(t, p)

        if role != "fit":
            rows = idx[role]
            pred = pd.DataFrame({
                "beat_uid": data["beat_uid"][rows],
                "patient_id": data["patient_id"][rows],
                "record_id": data["record_id"][rows],
                "original_symbol": data["original_symbol"][rows],
                "true_label": [CLASS_NAMES[i] for i in t],
                "pred_label": [CLASS_NAMES[i] for i in p],
            })
            for c_i, c in enumerate(CLASS_NAMES):
                pred[f"prob_{c}"] = pr[:, c_i]
            pred.to_csv(out / f"{role}_predictions.csv", index=False)

    # metrics.json is written last: it marks the run as complete.
    with open(out / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    print(f"  best epoch {best_epoch} | fit macroF1 "
          f"{result['fit']['macro_f1']:.4f} | inner-val "
          f"{result['inner_validation']['macro_f1']:.4f} | held-out "
          f"{result['held_out']['macro_f1']:.4f} | {result['minutes']} min")

    return "done"


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(K)))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not set(args.seeds) <= set(SEEDS):
        raise SystemExit(f"Seeds must be from the pre-registered set {SEEDS}")

    write_or_check_config()

    data = load_inputs()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"DS1 beats: {len(data['y'])} | patients: "
          f"{len(set(data['patient_id']))} | device: {device}")

    status = []

    # Order: seed -> fold -> arm, so both arms progress together.
    for seed in args.seeds:
        for k in args.folds:
            for arm in args.arms:
                try:
                    status.append(
                        run_one(arm, seed, k, data, device, args.dry_run))
                except Exception as error:
                    import traceback
                    status.append("failed")
                    print(f"[FAILED] {arm} seed{seed} fold{k}: {error}")
                    traceback.print_exc()
                    failure_log = TABLE_DIR / "cv_failures.csv"
                    pd.DataFrame([{
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "arm": arm, "seed": seed, "fold": k,
                        "error": repr(error),
                    }]).to_csv(failure_log, mode="a", index=False,
                               header=not failure_log.exists())
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    print("\nRuns:", pd.Series(status).value_counts().to_dict())


if __name__ == "__main__":
    main()
