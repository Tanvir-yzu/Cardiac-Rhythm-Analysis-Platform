"""
Completion audit, aggregation, paired patient-level bootstrap and figures for
the V5a-R1 DS1 nested cross-validation (baseline vs patnorm RR features).

Reads only model_artifacts/v5a_r1_cv/ and data/processed/v5a_r1_cv/
(DS1 only). Writes new files to research/tables/v5a_r1_cv/ and
research/figures/v5a_r1_cv/.

Two separate sources of uncertainty are reported and never mixed:
  * seed variability   : mean +/- SD over the 5 pre-registered seeds of the
                         pooled out-of-fold metric (folds fixed).
  * patient sampling   : paired patient-level bootstrap (21 DS1 patients
                         resampled with replacement; the same resampled
                         patients for both arms and all seeds).

    python -m ai_engine.training.summarize_v5a_r1_cv
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.metrics import f1_score  # noqa: E402

from ai_engine.training.build_v5a_r1_dataset import DS2  # noqa: E402
from ai_engine.training import run_v5a_r1_cv as cv  # noqa: E402


TABLE_DIR = cv.TABLE_DIR
FIG_DIR = cv.BASE_DIR / "research" / "figures" / "v5a_r1_cv"
OUT_ROOT = cv.OUT_ROOT

ARMS = cv.ARMS
SEEDS = cv.SEEDS
FOLDS = list(range(cv.K))
CLASSES = cv.CLASS_NAMES
ROLES = ["fit", "inner_validation", "held_out"]

ARM_LABEL = {"baseline": "Baseline RR (V5a-R1)",
             "patnorm": "Patient-normalised RR"}
ARM_COLOR = {"baseline": "#2a78d6", "patnorm": "#eb6834"}  # validated pair

INK = "#1f1f1e"
INK_2 = "#5c5b57"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue_seq", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab",
                 "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": GRID,
    "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 2,
})


# ============================================================
# METRIC HELPERS (confusion-matrix based)
# ============================================================

def cm_from(true, pred):

    t = pd.Categorical(true, categories=CLASSES).codes
    p = pd.Categorical(pred, categories=CLASSES).codes
    cm = np.zeros((4, 4), dtype=np.int64)
    np.add.at(cm, (t, p), 1)
    return cm


def metrics_from_cm(cm):
    """Works on (..., 4, 4) arrays. Zero-division -> 0 (sklearn convention)."""

    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    row = cm.sum(axis=-1)
    col = cm.sum(axis=-2)
    total = cm.sum(axis=(-2, -1))

    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.where(row > 0, tp / row, 0.0)
        ppv = np.where(col > 0, tp / col, 0.0)
        f1 = np.where(row + col > 0, 2 * tp / (row + col), 0.0)
        tn = total[..., None] - row - col + tp
        fp = col - tp
        sp = np.where(tn + fp > 0, tn / (tn + fp), 0.0)
        acc = tp.sum(axis=-1) / total

    return {"accuracy": acc, "macro_f1": f1.mean(axis=-1),
            "se": se, "ppv": ppv, "f1": f1, "sp": sp}


def mean_sd(values):

    values = np.asarray(values, dtype=np.float64)
    return float(values.mean()), float(values.std(ddof=1))


# ============================================================
# 1. COMPLETION AUDIT
# ============================================================

def completion_audit(inputs):

    fold = inputs["fold"]
    uid = inputs["beat_uid"]
    pid = inputs["patient_id"]

    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            for k in FOLDS:
                d = OUT_ROOT / arm / f"seed{seed}" / f"fold{k}"
                r = {"arm": arm, "seed": seed, "fold": k, "dir": d.as_posix()}
                problems = []

                if not (d / "metrics.json").exists():
                    problems.append("metrics.json missing")
                else:
                    m = json.loads((d / "metrics.json").read_text())
                    if (m["arm"], m["seed"], m["held_out_fold"]) != (arm, seed, k):
                        problems.append("identity mismatch in metrics.json")
                    for f in ["best.pth", "history.csv",
                              "held_out_predictions.csv",
                              "inner_validation_predictions.csv"]:
                        if not (d / f).exists():
                            problems.append(f"{f} missing")
                    if not problems:
                        hist = pd.read_csv(d / "history.csv")
                        if len(hist) != m["epochs_run"]:
                            problems.append("history length != epochs_run")
                        if not 1 <= m["best_epoch"] <= m["epochs_run"]:
                            problems.append("best_epoch out of range")
                        if (d / "best.pth").stat().st_mtime > \
                                (d / "metrics.json").stat().st_mtime:
                            problems.append("checkpoint newer than metrics")
                        ho = pd.read_csv(d / "held_out_predictions.csv",
                                         dtype={"record_id": str})
                        expected = set(uid[fold == k])
                        if ho["beat_uid"].duplicated().any():
                            problems.append("duplicate held-out beats")
                        if set(ho["beat_uid"]) != expected:
                            problems.append("held-out beats != fold beats")
                        if set(ho["record_id"]) & set(DS2):
                            problems.append("DS2 record in predictions")
                        if sorted(set(pid[fold == k])) != m["patients"]["held_out"]:
                            problems.append("held-out patients mismatch")
                        r.update(best_epoch=m["best_epoch"],
                                 epochs_run=m["epochs_run"],
                                 minutes=m["minutes"])

                r["status"] = "complete" if not problems else "INVALID"
                r["problems"] = "; ".join(problems)
                rows.append(r)

    audit = pd.DataFrame(rows)

    # Cross-run checks: identical roles across arms, role disjointness,
    # and checkpoint uniqueness (detects copied / duplicated runs).
    import hashlib
    cross = []
    ckpt_hashes = {}
    for seed in SEEDS:
        for k in FOLDS:
            roles = {}
            for arm in ARMS:
                d = OUT_ROOT / arm / f"seed{seed}" / f"fold{k}"
                if not (d / "metrics.json").exists():
                    continue
                m = json.loads((d / "metrics.json").read_text())
                roles[arm] = m["patients"]
                sets = {r: set(v) for r, v in m["patients"].items()}
                if (sets["fit"] & sets["inner_validation"]
                        or sets["fit"] & sets["held_out"]
                        or sets["inner_validation"] & sets["held_out"]):
                    cross.append(f"{arm} seed{seed} fold{k}: role overlap")
                if len(sets["fit"] | sets["inner_validation"]
                       | sets["held_out"]) != len(set(pid)):
                    cross.append(f"{arm} seed{seed} fold{k}: roles != 21 patients")
                h = hashlib.sha256((d / "best.pth").read_bytes()).hexdigest()
                ckpt_hashes.setdefault(h, []).append(f"{arm}/seed{seed}/fold{k}")
            if len(roles) == 2 and roles["baseline"] != roles["patnorm"]:
                cross.append(f"seed{seed} fold{k}: arms use different patients")

    duplicates = {h: v for h, v in ckpt_hashes.items() if len(v) > 1}
    if duplicates:
        cross.append(f"identical checkpoints: {list(duplicates.values())}")

    audit.attrs["cross_checks"] = cross
    audit.attrs["unique_checkpoints"] = len(ckpt_hashes)

    incomplete_dirs = sorted(
        p.as_posix() for p in OUT_ROOT.rglob("*_incomplete_*") if p.is_dir()
    )
    failures_file = TABLE_DIR / "cv_failures.csv"
    failures = (pd.read_csv(failures_file) if failures_file.exists()
                else pd.DataFrame(columns=["time", "arm", "seed", "fold",
                                           "error"]))

    unexpected = sorted(
        p.as_posix() for p in OUT_ROOT.glob("*/seed*/fold*")
        if p.is_dir() and "_incomplete_" not in p.name
        and (p.parts[-3], p.parts[-2], p.parts[-1]) not in {
            (a, f"seed{s}", f"fold{k}")
            for a in ARMS for s in SEEDS for k in FOLDS}
    )

    audit.to_csv(TABLE_DIR / "cv_completion_audit.csv", index=False)

    return audit, incomplete_dirs, failures, unexpected


# ============================================================
# 2. LOAD RESULTS
# ============================================================

def load_results():

    run_rows, preds, histories = [], [], []

    for arm in ARMS:
        for seed in SEEDS:
            for k in FOLDS:
                d = OUT_ROOT / arm / f"seed{seed}" / f"fold{k}"
                m = json.loads((d / "metrics.json").read_text())

                for role in ROLES:
                    rm = m[role]
                    row = {"arm": arm, "seed": seed, "fold": k, "role": role,
                           "best_epoch": m["best_epoch"],
                           "epochs_run": m["epochs_run"],
                           "accuracy": rm["accuracy"],
                           "macro_f1": rm["macro_f1"],
                           "weighted_f1": rm["weighted_f1"]}
                    for c in CLASSES:
                        pc = rm["per_class"][c]
                        row[f"{c}_support"] = pc["support"]
                        row[f"{c}_se"] = pc["recall_sensitivity"]
                        row[f"{c}_ppv"] = pc["precision_ppv"]
                        row[f"{c}_sp"] = pc["specificity"]
                        row[f"{c}_f1"] = pc["f1"]
                    row["confusion_matrix"] = json.dumps(rm["confusion_matrix"])
                    run_rows.append(row)

                p = pd.read_csv(d / "held_out_predictions.csv",
                                dtype={"record_id": str})
                p["arm"], p["seed"], p["fold"] = arm, seed, k
                preds.append(p)

                h = pd.read_csv(d / "history.csv")
                h["arm"], h["seed"], h["fold"] = arm, seed, k
                h["best_epoch"] = m["best_epoch"]
                histories.append(h)

    return (pd.DataFrame(run_rows), pd.concat(preds, ignore_index=True),
            pd.concat(histories, ignore_index=True))


# ============================================================
# 3. POOLED OUT-OF-FOLD METRICS
# ============================================================

def pooled_tables(preds, n_ds1):

    rows, cms = [], {}

    for arm in ARMS:
        for seed in SEEDS:
            p = preds[(preds["arm"] == arm) & (preds["seed"] == seed)]
            assert len(p) == n_ds1 and p["beat_uid"].is_unique, \
                f"pooled OOF set incomplete for {arm} seed{seed}"

            cm = cm_from(p["true_label"], p["pred_label"])
            cms[(arm, seed)] = cm
            m = metrics_from_cm(cm)

            sk = f1_score(p["true_label"], p["pred_label"], labels=CLASSES,
                          average="macro", zero_division=0)
            assert abs(sk - m["macro_f1"]) < 1e-12

            row = {"arm": arm, "seed": seed, "n_beats": len(p),
                   "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}
            for i, c in enumerate(CLASSES):
                row[f"{c}_se"] = m["se"][i]
                row[f"{c}_ppv"] = m["ppv"][i]
                row[f"{c}_sp"] = m["sp"][i]
                row[f"{c}_f1"] = m["f1"][i]
            rows.append(row)

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(TABLE_DIR / "cv_pooled_per_seed.csv", index=False)

    summary_rows, class_rows = [], []
    for arm in ARMS:
        s = per_seed[per_seed["arm"] == arm]
        r = {"arm": arm, "n_seeds": len(s)}
        for col in ["macro_f1", "accuracy"]:
            r[f"{col}_mean"], r[f"{col}_sd"] = mean_sd(s[col])
        summary_rows.append(r)

        for c in CLASSES:
            for metric, name in [("se", "sensitivity"), ("ppv", "positive_predictivity"),
                                 ("sp", "specificity"), ("f1", "f1")]:
                v = s[f"{c}_{metric}"]
                mu, sd = mean_sd(v)
                class_rows.append({"arm": arm, "class": c, "metric": name,
                                   "mean": mu, "sd": sd, "min": v.min(),
                                   "max": v.max()})

    summary = pd.DataFrame(summary_rows)
    per_class = pd.DataFrame(class_rows)
    summary.to_csv(TABLE_DIR / "cv_summary_seed_variability.csv", index=False)
    per_class.to_csv(TABLE_DIR / "cv_per_class_metrics.csv", index=False)

    cm_rows = []
    for (arm, seed), cm in cms.items():
        for i, t in enumerate(CLASSES):
            cm_rows.append({"arm": arm, "seed": seed, "true": t,
                            **{f"pred_{c}": int(cm[i, j])
                               for j, c in enumerate(CLASSES)}})
    for arm in ARMS:
        total = sum(cms[(arm, s)] for s in SEEDS)
        for i, t in enumerate(CLASSES):
            cm_rows.append({"arm": arm, "seed": "sum_of_5_seeds", "true": t,
                            **{f"pred_{c}": int(total[i, j])
                               for j, c in enumerate(CLASSES)}})
    pd.DataFrame(cm_rows).to_csv(TABLE_DIR / "cv_confusion_matrices.csv",
                                 index=False)

    return per_seed, summary, per_class, cms


# ============================================================
# 4. FOLD-LEVEL AND OVERFITTING TABLES
# ============================================================

def fold_tables(runs):

    fold_level = (
        runs.groupby(["arm", "role", "fold"])[["macro_f1", "accuracy",
                                               "S_se", "S_ppv", "F_f1"]]
        .agg(["mean", "std"])
    )
    fold_level.columns = [f"{a}_{b}" for a, b in fold_level.columns]
    fold_level = fold_level.reset_index()
    fold_level.to_csv(TABLE_DIR / "cv_fold_level.csv", index=False)

    over = runs.pivot_table(index=["arm", "seed", "fold"], columns="role",
                            values="macro_f1").reset_index()
    over["gap_fit_minus_inner"] = over["fit"] - over["inner_validation"]
    over["gap_fit_minus_heldout"] = over["fit"] - over["held_out"]
    over["gap_inner_minus_heldout"] = over["inner_validation"] - over["held_out"]
    over = over.merge(
        runs[runs["role"] == "held_out"][["arm", "seed", "fold", "best_epoch",
                                          "epochs_run"]],
        on=["arm", "seed", "fold"])
    over.to_csv(TABLE_DIR / "cv_overfitting.csv", index=False)

    over_summary = over.groupby("arm")[[
        "fit", "inner_validation", "held_out", "gap_fit_minus_heldout",
        "gap_inner_minus_heldout", "best_epoch", "epochs_run"]].agg(
        ["mean", "std"])
    over_summary.columns = [f"{a}_{b}" for a, b in over_summary.columns]
    over_summary.reset_index().to_csv(
        TABLE_DIR / "cv_overfitting_summary.csv", index=False)

    runs.to_csv(TABLE_DIR / "cv_runs.csv", index=False)

    return fold_level, over, over_summary


# ============================================================
# 5. PATIENT-LEVEL TABLES AND PAIRED BOOTSTRAP
# ============================================================

def patient_cms(preds, patients):

    # cms[arm][seed] -> (n_patients, 4, 4)
    out = {}
    for arm in ARMS:
        out[arm] = {}
        for seed in SEEDS:
            p = preds[(preds["arm"] == arm) & (preds["seed"] == seed)]
            arr = np.zeros((len(patients), 4, 4), dtype=np.int64)
            for i, pt in enumerate(patients):
                q = p[p["patient_id"] == pt]
                arr[i] = cm_from(q["true_label"], q["pred_label"])
            out[arm][seed] = arr
    return out


def per_patient_table(pcms, patients):

    rows = []
    for arm in ARMS:
        for i, pt in enumerate(patients):
            cm = sum(pcms[arm][s][i] for s in SEEDS)
            support = cm.sum(axis=1) // len(SEEDS)
            m = metrics_from_cm(cm)
            row = {"arm": arm, "patient_id": pt,
                   "n_beats": int(support.sum())}
            for j, c in enumerate(CLASSES):
                row[f"{c}_support"] = int(support[j])
                row[f"{c}_se_over_seeds"] = (float(m["se"][j])
                                            if support[j] > 0 else np.nan)
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(TABLE_DIR / "cv_per_patient.csv", index=False)
    return table


def paired_analysis(per_seed, pcms, patients):

    # ---- seed variability (folds fixed, patients fixed)
    b = per_seed[per_seed["arm"] == "baseline"].set_index("seed")
    p = per_seed[per_seed["arm"] == "patnorm"].set_index("seed")

    seed_rows = []
    for seed in SEEDS:
        seed_rows.append({
            "seed": seed,
            "macro_f1_baseline": b.loc[seed, "macro_f1"],
            "macro_f1_patnorm": p.loc[seed, "macro_f1"],
            "delta_macro_f1": p.loc[seed, "macro_f1"] - b.loc[seed, "macro_f1"],
            "delta_accuracy": p.loc[seed, "accuracy"] - b.loc[seed, "accuracy"],
            "delta_S_se": p.loc[seed, "S_se"] - b.loc[seed, "S_se"],
            "delta_S_ppv": p.loc[seed, "S_ppv"] - b.loc[seed, "S_ppv"],
        })
    seed_table = pd.DataFrame(seed_rows)
    seed_table.to_csv(TABLE_DIR / "cv_paired_seed_deltas.csv", index=False)

    # ---- paired patient-level bootstrap
    rng = np.random.default_rng(cv.BOOTSTRAP_SEED)
    n = len(patients)
    B = cv.BOOTSTRAP_RESAMPLES

    draws = rng.integers(0, n, size=(B, n))
    weights = np.zeros((B, n), dtype=np.int64)
    for r in range(B):
        np.add.at(weights[r], draws[r], 1)

    def boot_f1(arm):
        # (B, seeds) macro F1 using identical patient weights for every seed
        res = np.zeros((B, len(SEEDS)))
        for si, seed in enumerate(SEEDS):
            flat = pcms[arm][seed].reshape(n, 16).astype(np.float64)
            cms = (weights @ flat).reshape(B, 4, 4)
            res[:, si] = metrics_from_cm(cms)["macro_f1"]
        return res

    fb = boot_f1("baseline")
    fp = boot_f1("patnorm")

    delta_rep = (fp - fb).mean(axis=1)          # seed-averaged delta
    base_rep = fb.mean(axis=1)
    pat_rep = fp.mean(axis=1)

    f_beats_per_patient = pcms["baseline"][SEEDS[0]][:, 3, :].sum(axis=1)

    point_delta = float(seed_table["delta_macro_f1"].mean())
    ci = np.percentile(delta_rep, [2.5, 97.5])

    boot = {
        "resamples": B,
        "rng_seed": cv.BOOTSTRAP_SEED,
        "unit": "patient",
        "n_patients": n,
        "observed_mean_delta_macro_f1": point_delta,
        "seed_sd_of_delta": float(seed_table["delta_macro_f1"].std(ddof=1)),
        "bootstrap_delta_ci95": [float(ci[0]), float(ci[1])],
        "bootstrap_delta_median": float(np.median(delta_rep)),
        "bootstrap_proportion_delta_gt_0": float((delta_rep > 0).mean()),
        "baseline_macro_f1_ci95": np.percentile(base_rep, [2.5, 97.5]).tolist(),
        "patnorm_macro_f1_ci95": np.percentile(pat_rep, [2.5, 97.5]).tolist(),
        "replicates_without_any_F_beats": int(
            ((weights * f_beats_per_patient).sum(axis=1) == 0).sum()),
        "replicates_without_patient_208": int(
            (weights[:, patients.index("patient_208")] == 0).sum()),
    }

    rule_a = point_delta > 0
    rule_b = ci[0] > 0
    boot["decision_rule"] = {
        "a_mean_delta_gt_0": bool(rule_a),
        "b_ci_lower_gt_0": bool(rule_b),
        "verdict": ("patnorm better on DS1 (pre-registered rule satisfied)"
                    if rule_a and rule_b else
                    "no evidence of improvement on DS1 (pre-registered rule "
                    "not satisfied)"),
    }

    # ---- exploratory (not pre-registered): leave-one-patient-out influence
    infl = []
    for i, pt in enumerate(patients):
        keep = np.ones(n, dtype=bool)
        keep[i] = False
        d = []
        for seed in SEEDS:
            cb = pcms["baseline"][seed][keep].sum(axis=0)
            cp = pcms["patnorm"][seed][keep].sum(axis=0)
            d.append(metrics_from_cm(cp)["macro_f1"]
                     - metrics_from_cm(cb)["macro_f1"])
        infl.append({"patient_removed": pt,
                     "mean_delta_macro_f1_without_patient": float(np.mean(d)),
                     "change_vs_all_patients": float(np.mean(d) - point_delta)})
    influence = pd.DataFrame(infl).sort_values("change_vs_all_patients")
    influence.to_csv(TABLE_DIR / "cv_exploratory_patient_influence.csv",
                     index=False)

    with open(TABLE_DIR / "cv_paired_bootstrap.json", "w", encoding="utf-8") as fh:
        json.dump(boot, fh, indent=2)

    pd.DataFrame({"replicate": np.arange(B), "delta_macro_f1": delta_rep,
                  "baseline_macro_f1": base_rep,
                  "patnorm_macro_f1": pat_rep}).to_csv(
        TABLE_DIR / "cv_bootstrap_replicates.csv", index=False)

    return seed_table, boot, delta_rep, influence


# ============================================================
# 6. FIGURES
# ============================================================

def legend_handles():

    return [matplotlib.lines.Line2D([], [], color=ARM_COLOR[a], marker="o",
                                    markersize=6, label=ARM_LABEL[a])
            for a in ARMS]


def fig_learning_curves(hist):

    for metric, ylabel, fname in [
        ("inner_val_macro_f1", "Inner-validation Macro F1",
         "learning_curves_inner_val_macro_f1.png"),
        ("fit_loss", "Training (fit-fold) loss", "learning_curves_fit_loss.png"),
        ("inner_val_loss", "Inner-validation loss",
         "learning_curves_inner_val_loss.png"),
    ]:
        fig, axes = plt.subplots(1, 5, figsize=(15, 3.2), sharey=True)
        for k, ax in enumerate(axes):
            for arm in ARMS:
                for seed in SEEDS:
                    h = hist[(hist["arm"] == arm) & (hist["seed"] == seed)
                             & (hist["fold"] == k)]
                    ax.plot(h["epoch"], h[metric], color=ARM_COLOR[arm],
                            alpha=0.55, linewidth=1.2)
                    be = h["best_epoch"].iloc[0]
                    ax.plot(be, h.loc[h["epoch"] == be, metric].iloc[0],
                            "o", color=ARM_COLOR[arm], markersize=5,
                            markeredgecolor=SURFACE, markeredgewidth=1)
            ax.set_title(f"Held-out fold {k} (inner val = fold {cv.inner_fold(k)})",
                         fontsize=9)
            ax.set_xlabel("Epoch")
        axes[0].set_ylabel(ylabel)
        fig.legend(handles=legend_handles(), loc="upper center", ncol=2,
                   bbox_to_anchor=(0.5, 1.06))
        fig.text(0.5, -0.04, "Thin lines: seeds 0-4. Dots: selected checkpoint "
                 "(best inner-validation Macro F1).", ha="center",
                 color=INK_2, fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG_DIR / fname, dpi=200, bbox_inches="tight")
        plt.close(fig)


def fig_confusion(cms):

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, arm in zip(axes, ARMS):
        cm = sum(cms[(arm, s)] for s in SEEDS) / len(SEEDS)
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap=SEQ_CMAP, vmin=0, vmax=1)
        ax.grid(False)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{norm[i, j] * 100:.1f}%\n({cm[i, j]:.0f})",
                        ha="center", va="center", fontsize=8,
                        color=SURFACE if norm[i, j] > 0.55 else INK)
        ax.set_xticks(range(4), CLASSES)
        ax.set_yticks(range(4), CLASSES)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(ARM_LABEL[arm])
    fig.text(0.5, -0.03, "Pooled out-of-fold predictions over DS1, averaged "
             "over 5 seeds. Cells: row percentage (mean beat count).",
             ha="center", color=INK_2, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrices_pooled_oof.png", dpi=200,
                bbox_inches="tight")
    plt.close(fig)


def fig_seed_pairs(per_seed):

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (col, title) in zip(axes, [("macro_f1", "Pooled OOF Macro F1"),
                                       ("S_se", "S sensitivity"),
                                       ("S_ppv", "S positive predictivity")]):
        for seed in SEEDS:
            v = [per_seed[(per_seed["arm"] == a) & (per_seed["seed"] == seed)][col].iloc[0]
                 for a in ARMS]
            ax.plot([0, 1], v, color=GRID, linewidth=1.5, zorder=1)
            for x, a, val in zip([0, 1], ARMS, v):
                ax.plot(x, val, "o", color=ARM_COLOR[a], markersize=8,
                        markeredgecolor=SURFACE, markeredgewidth=2, zorder=2)
        ax.set_xticks([0, 1], ["Baseline", "Patient-norm."])
        ax.set_xlim(-0.4, 1.4)
        ax.set_title(title)
    axes[0].set_ylabel("Value (one dot per seed)")
    fig.text(0.5, -0.03, "Grey lines pair the two arms for the same seed "
             "(same folds). Spread = seed variability only.", ha="center",
             color=INK_2, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "paired_seed_comparison.png", dpi=200,
                bbox_inches="tight")
    plt.close(fig)


def fig_per_fold(runs):

    ho = runs[runs["role"] == "held_out"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for ai, arm in enumerate(ARMS):
        for k in FOLDS:
            v = ho[(ho["arm"] == arm) & (ho["fold"] == k)]["macro_f1"]
            x = k + (ai - 0.5) * 0.25
            ax.plot(np.full(len(v), x), v, "o", color=ARM_COLOR[arm],
                    markersize=6, alpha=0.8, markeredgecolor=SURFACE)
            ax.plot([x - 0.08, x + 0.08], [v.mean()] * 2, color=ARM_COLOR[arm],
                    linewidth=2)
    ax.set_xticks(FOLDS, [f"Fold {k}" for k in FOLDS])
    ax.set_ylabel("Held-out Macro F1")
    ax.set_title("Held-out Macro F1 per fold (dots: seeds, bar: mean)")
    ax.legend(handles=legend_handles(), loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "per_fold_heldout_macro_f1.png", dpi=200,
                bbox_inches="tight")
    plt.close(fig)


def fig_per_class(per_class):

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, metric in zip(axes, ["sensitivity", "positive_predictivity", "f1"]):
        for ai, arm in enumerate(ARMS):
            s = per_class[(per_class["arm"] == arm)
                          & (per_class["metric"] == metric)].set_index("class")
            x = np.arange(4) + (ai - 0.5) * 0.25
            ax.errorbar(x, s.loc[CLASSES, "mean"], yerr=s.loc[CLASSES, "sd"],
                        fmt="o", color=ARM_COLOR[arm], markersize=7,
                        capsize=3, elinewidth=1.5,
                        markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.set_xticks(range(4), CLASSES)
        ax.set_ylim(0, 1.02)
        ax.set_title(metric.replace("_", " ").capitalize())
    axes[0].set_ylabel("Pooled OOF value (mean ± SD over seeds)")
    axes[2].legend(handles=legend_handles(), loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "per_class_metrics.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_overfitting(over):

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    roles = ["fit", "inner_validation", "held_out"]
    for ai, arm in enumerate(ARMS):
        s = over[over["arm"] == arm]
        x = np.arange(3) + (ai - 0.5) * 0.2
        means = [s[r].mean() for r in roles]
        sds = [s[r].std(ddof=1) for r in roles]
        ax.errorbar(x, means, yerr=sds, fmt="o-", color=ARM_COLOR[arm],
                    markersize=7, capsize=3, linewidth=1.5,
                    markeredgecolor=SURFACE, markeredgewidth=1.5,
                    label=ARM_LABEL[arm])
    ax.set_xticks(range(3), ["Fit folds\n(training)", "Inner validation\n(selection)",
                             "Held-out fold\n(CV estimate)"])
    ax.set_ylabel("Macro F1 (mean ± SD over 25 runs)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Generalisation gap")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "overfitting_gap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_bootstrap(delta_rep, boot):

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.hist(delta_rep, bins=50, color=ARM_COLOR["patnorm"], alpha=0.85,
            edgecolor=SURFACE, linewidth=0.6)
    lo, hi = boot["bootstrap_delta_ci95"]
    for v, ls in [(lo, "--"), (hi, "--"),
                  (boot["observed_mean_delta_macro_f1"], "-")]:
        ax.axvline(v, color=INK, linestyle=ls, linewidth=1.2)
    ax.axvline(0, color=INK_2, linewidth=1, linestyle=":")
    ax.set_xlabel("Δ Macro F1 (patient-normalised − baseline), mean over seeds")
    ax.set_ylabel("Bootstrap replicates")
    ax.set_title("Paired patient-level bootstrap (21 DS1 patients)")
    ax.text(0.02, 0.95,
            f"observed Δ = {boot['observed_mean_delta_macro_f1']:+.4f}\n"
            f"95% CI [{lo:+.4f}, {hi:+.4f}]",
            transform=ax.transAxes, va="top", fontsize=8, color=INK)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "bootstrap_delta_macro_f1.png", dpi=200,
                bbox_inches="tight")
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    # Windows consoles default to cp1252; the report uses ± and Δ.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    with np.load(cv.INPUT_NPZ, allow_pickle=False) as d:
        inputs = {k: d[k] for k in ["fold", "beat_uid", "patient_id",
                                    "record_id"]}

    if set(inputs["record_id"]) & set(DS2):
        raise RuntimeError("DS2 present in CV inputs.")

    audit, incomplete, failures, unexpected = completion_audit(inputs)

    n_complete = int((audit["status"] == "complete").sum())

    print("=" * 70)
    print("COMPLETION AUDIT")
    print("=" * 70)
    print(f"Expected runs           : {len(audit)}")
    print(f"Complete and valid      : {n_complete}")
    print(f"Invalid / missing       : {len(audit) - n_complete}")
    if n_complete < len(audit):
        print(audit[audit["status"] != "complete"][
            ["arm", "seed", "fold", "problems"]].to_string(index=False))
    print(f"Renamed incomplete dirs : {len(incomplete)} {incomplete}")
    print(f"Logged failures         : {len(failures)}")
    print(f"Unexpected run dirs     : {len(unexpected)} {unexpected}")
    print(f"Unique checkpoints      : {audit.attrs['unique_checkpoints']}")
    print(f"Cross-run problems      : {len(audit.attrs['cross_checks'])} "
          f"{audit.attrs['cross_checks']}")

    if audit.attrs["cross_checks"]:
        sys.exit("Cross-run audit failed; summary not generated.")

    if n_complete < len(audit):
        sys.exit("Not all runs complete; summary not generated.")

    runs, preds, hist = load_results()
    n_ds1 = len(inputs["beat_uid"])

    per_seed, summary, per_class, cms = pooled_tables(preds, n_ds1)
    fold_level, over, over_summary = fold_tables(runs)

    patients = sorted(set(inputs["patient_id"]))
    pcms = patient_cms(preds, patients)
    per_patient_table(pcms, patients)
    seed_table, boot, delta_rep, influence = paired_analysis(per_seed, pcms,
                                                             patients)

    fig_learning_curves(hist)
    fig_confusion(cms)
    fig_seed_pairs(per_seed)
    fig_per_fold(runs)
    fig_per_class(per_class)
    fig_overfitting(over)
    fig_bootstrap(delta_rep, boot)

    pd.set_option("display.width", 160)

    print("\n" + "=" * 70)
    print("POOLED OUT-OF-FOLD (DS1) - SEED VARIABILITY (mean ± SD, 5 seeds)")
    print("=" * 70)
    for _, r in summary.iterrows():
        print(f"{ARM_LABEL[r['arm']]:28s} Macro F1 {r['macro_f1_mean']:.4f} ± "
              f"{r['macro_f1_sd']:.4f} | Accuracy {r['accuracy_mean']:.4f} ± "
              f"{r['accuracy_sd']:.4f}")

    print("\nPer-class (pooled OOF, mean ± SD over seeds):")
    pc = per_class[per_class["metric"].isin(["sensitivity",
                                              "positive_predictivity", "f1"])]
    for arm in ARMS:
        print(f"  {ARM_LABEL[arm]}")
        for c in CLASSES:
            s = pc[(pc["arm"] == arm) & (pc["class"] == c)].set_index("metric")
            print(f"    {c}: Se {s.loc['sensitivity','mean']:.3f}±"
                  f"{s.loc['sensitivity','sd']:.3f}  +P "
                  f"{s.loc['positive_predictivity','mean']:.3f}±"
                  f"{s.loc['positive_predictivity','sd']:.3f}  F1 "
                  f"{s.loc['f1','mean']:.3f}±{s.loc['f1','sd']:.3f}")

    print("\nPaired per-seed deltas (patnorm - baseline):")
    print(seed_table.round(4).to_string(index=False))

    print("\nPaired patient-level bootstrap:")
    print(json.dumps(boot, indent=2))

    print("\nOverfitting (Macro F1, mean ± SD over 25 runs per arm):")
    print(over_summary.round(4).to_string(index=False))

    print("\nHeld-out Macro F1 by fold (mean over seeds):")
    print(fold_level[fold_level["role"] == "held_out"][
        ["arm", "fold", "macro_f1_mean", "macro_f1_std", "F_f1_mean",
         "S_se_mean"]].round(4).to_string(index=False))

    print("\nExploratory leave-one-patient-out influence on Δ (top/bottom 3):")
    print(pd.concat([influence.head(3), influence.tail(3)]).round(4)
          .to_string(index=False))

    print(f"\nTables : {TABLE_DIR}")
    print(f"Figures: {FIG_DIR}")


if __name__ == "__main__":
    main()
