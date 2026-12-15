"""
Independent read-only review of the V5a-R1 DS1 cross-validation outputs.

Recomputes every reported number from the raw per-run prediction files with
code that does NOT reuse summarize_v5a_r1_cv.py, and compares the results
with the generated tables, JSON files and documentation.

Reads : model_artifacts/v5a_r1_cv/**  (predictions, metrics, history)
        research/tables/v5a_r1_cv/*   data/processed/v5a_r1_cv/ds1_clean_inputs.npz
Writes: research/tables/v5a_r1_cv_review/*  (new directory only)

No DS2 file is opened. No model is loaded or trained.

    python -m ai_engine.evaluation.review_v5a_r1_cv
"""

from pathlib import Path
import json
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)


BASE = Path(__file__).resolve().parents[2]
RUNS = BASE / "model_artifacts" / "v5a_r1_cv"
TAB = BASE / "research" / "tables" / "v5a_r1_cv"
DOC = BASE / "research" / "documentation"
OUT = BASE / "research" / "tables" / "v5a_r1_cv_review"
INPUT_NPZ = BASE / "data" / "processed" / "v5a_r1_cv" / "ds1_clean_inputs.npz"

ARMS = ["baseline", "patnorm"]
SEEDS = [0, 1, 2, 3, 4]
FOLDS = [0, 1, 2, 3, 4]
C = ["N", "S", "V", "F"]
TOL = 1e-9

findings = []


def check(area, item, reported, recomputed, source, tol=TOL):

    ok = (abs(float(reported) - float(recomputed)) <= tol
          if isinstance(recomputed, (int, float, np.floating, np.integer))
          else reported == recomputed)
    findings.append({"area": area, "item": item, "reported": reported,
                     "recomputed": recomputed, "match": bool(ok),
                     "source": source})
    return ok


def sk_metrics(t, p):

    pr, rc, f1, sup = precision_recall_fscore_support(
        t, p, labels=C, zero_division=0)
    cm = confusion_matrix(t, p, labels=C)
    return {"macro_f1": f1_score(t, p, labels=C, average="macro",
                                 zero_division=0),
            "accuracy": accuracy_score(t, p),
            "ppv": pr, "se": rc, "f1": f1, "support": sup, "cm": cm}


def main():

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if OUT.exists() and any(OUT.iterdir()):
        sys.exit(f"{OUT} already contains files; not overwriting.")
    OUT.mkdir(parents=True, exist_ok=True)

    with np.load(INPUT_NPZ, allow_pickle=False) as d:
        inp = {k: d[k] for k in ["y", "patient_id", "fold", "beat_uid",
                                 "record_id"]}

    # ---------------------------------------------------------- 0. DS1 counts
    ds1_counts = pd.Series(inp["y"]).value_counts().reindex(C)
    check("dataset", "DS1 beats", 49025, int(len(inp["y"])), "ds1_clean_inputs.npz")
    for c, v in ds1_counts.items():
        findings.append({"area": "dataset", "item": f"DS1 {c} beats",
                         "reported": None, "recomputed": int(v), "match": True,
                         "source": "ds1_clean_inputs.npz"})

    # ---------------------------------------------------------- 1. load runs
    preds = {}
    for arm in ARMS:
        for s in SEEDS:
            for k in FOLDS:
                d = RUNS / arm / f"seed{s}" / f"fold{k}"
                p = pd.read_csv(d / "held_out_predictions.csv",
                                dtype={"record_id": str})
                m = json.loads((d / "metrics.json").read_text())
                r = sk_metrics(p["true_label"], p["pred_label"])
                check("per-run", f"{arm} s{s} f{k} held-out macroF1 (metrics.json)",
                      m["held_out"]["macro_f1"], r["macro_f1"],
                      f"{arm}/seed{s}/fold{k}/metrics.json", 1e-12)
                check("per-run", f"{arm} s{s} f{k} held-out CM",
                      m["held_out"]["confusion_matrix"], r["cm"].tolist(),
                      f"{arm}/seed{s}/fold{k}/metrics.json")
                preds[(arm, s, k)] = p

    runs = pd.read_csv(TAB / "cv_runs.csv")
    ho = runs[runs["role"] == "held_out"].set_index(["arm", "seed", "fold"])
    for (arm, s, k), p in preds.items():
        r = sk_metrics(p["true_label"], p["pred_label"])
        check("cv_runs.csv", f"{arm} s{s} f{k} macro_f1",
              ho.loc[(arm, s, k), "macro_f1"], r["macro_f1"], "cv_runs.csv", 1e-12)

    # ---------------------------------------------------------- 2. pooled
    pooled_rows = []
    pooled_preds = {}
    for arm in ARMS:
        for s in SEEDS:
            p = pd.concat([preds[(arm, s, k)] for k in FOLDS], ignore_index=True)
            assert p["beat_uid"].is_unique and len(p) == 49025
            assert set(p["beat_uid"]) == set(inp["beat_uid"])
            pooled_preds[(arm, s)] = p
            r = sk_metrics(p["true_label"], p["pred_label"])
            row = {"arm": arm, "seed": s, "macro_f1": r["macro_f1"],
                   "accuracy": r["accuracy"]}
            for i, c in enumerate(C):
                row[f"{c}_se"], row[f"{c}_ppv"], row[f"{c}_f1"] = (
                    r["se"][i], r["ppv"][i], r["f1"][i])
            pooled_rows.append(row)
    pooled = pd.DataFrame(pooled_rows)
    pooled.to_csv(OUT / "recomputed_pooled_per_seed.csv", index=False)

    rep = pd.read_csv(TAB / "cv_pooled_per_seed.csv").set_index(["arm", "seed"])
    for _, r in pooled.iterrows():
        for col in ["macro_f1", "accuracy"] + [f"{c}_{m}" for c in C
                                               for m in ["se", "ppv", "f1"]]:
            check("cv_pooled_per_seed.csv", f"{r['arm']} s{r['seed']} {col}",
                  rep.loc[(r["arm"], r["seed"]), col], r[col],
                  "cv_pooled_per_seed.csv", 1e-12)

    summ = pd.read_csv(TAB / "cv_summary_seed_variability.csv").set_index("arm")
    for arm in ARMS:
        s = pooled[pooled["arm"] == arm]
        for col in ["macro_f1", "accuracy"]:
            check("cv_summary_seed_variability.csv", f"{arm} {col} mean",
                  summ.loc[arm, f"{col}_mean"], s[col].mean(),
                  "cv_summary_seed_variability.csv", 1e-12)
            check("cv_summary_seed_variability.csv", f"{arm} {col} SD (ddof=1)",
                  summ.loc[arm, f"{col}_sd"], s[col].std(ddof=1),
                  "cv_summary_seed_variability.csv", 1e-12)

    pcm = pd.read_csv(TAB / "cv_per_class_metrics.csv")
    name = {"se": "sensitivity", "ppv": "positive_predictivity", "f1": "f1"}
    for arm in ARMS:
        s = pooled[pooled["arm"] == arm]
        for c in C:
            for m, n in name.items():
                row = pcm[(pcm["arm"] == arm) & (pcm["class"] == c)
                          & (pcm["metric"] == n)].iloc[0]
                check("cv_per_class_metrics.csv", f"{arm} {c} {n} mean",
                      row["mean"], s[f"{c}_{m}"].mean(),
                      "cv_per_class_metrics.csv", 1e-12)
                check("cv_per_class_metrics.csv", f"{arm} {c} {n} sd",
                      row["sd"], s[f"{c}_{m}"].std(ddof=1),
                      "cv_per_class_metrics.csv", 1e-12)

    cms = pd.read_csv(TAB / "cv_confusion_matrices.csv")
    for arm in ARMS:
        total = sum(confusion_matrix(pooled_preds[(arm, s)]["true_label"],
                                     pooled_preds[(arm, s)]["pred_label"],
                                     labels=C) for s in SEEDS)
        tab = cms[(cms["arm"] == arm) & (cms["seed"] == "sum_of_5_seeds")]
        tab = tab.set_index("true").loc[C, [f"pred_{c}" for c in C]].to_numpy()
        check("cv_confusion_matrices.csv", f"{arm} 5-seed summed CM",
              tab.tolist(), total.tolist(), "cv_confusion_matrices.csv")

    # ---------------------------------------------------------- 3. folds
    fl = pd.read_csv(TAB / "cv_fold_level.csv")
    fl = fl[fl["role"] == "held_out"].set_index(["arm", "fold"])
    fold_rows = []
    for arm in ARMS:
        for k in FOLDS:
            vals = [sk_metrics(preds[(arm, s, k)]["true_label"],
                               preds[(arm, s, k)]["pred_label"])["macro_f1"]
                    for s in SEEDS]
            check("cv_fold_level.csv", f"{arm} fold{k} held-out macroF1 mean",
                  fl.loc[(arm, k), "macro_f1_mean"], np.mean(vals),
                  "cv_fold_level.csv", 1e-12)
            fold_rows.append({"arm": arm, "fold": k,
                              **{f"seed{s}": v for s, v in zip(SEEDS, vals)},
                              "mean": np.mean(vals), "sd": np.std(vals, ddof=1)})
    pd.DataFrame(fold_rows).to_csv(OUT / "recomputed_fold_seed_matrix.csv",
                                   index=False)

    # Pooled vs fold-averaged estimator
    for arm in ARMS:
        fold_avg = runs[(runs["arm"] == arm) & (runs["role"] == "held_out")][
            "macro_f1"].mean()
        findings.append({"area": "estimators", "item": f"{arm} fold-averaged "
                         "held-out macroF1 (25 runs)", "reported": None,
                         "recomputed": fold_avg, "match": True,
                         "source": "cv_runs.csv"})

    # ---------------------------------------------------------- 4. bootstrap
    boot = json.loads((TAB / "cv_paired_bootstrap.json").read_text())
    reps = pd.read_csv(TAB / "cv_bootstrap_replicates.csv")
    cfg = json.loads((TAB / "experiment_config.json").read_text())
    bcfg = cfg["decision_rule"]["bootstrap"]

    patients = sorted(set(inp["patient_id"]))
    n = len(patients)
    rng = np.random.default_rng(bcfg["rng_seed"])
    draws = rng.integers(0, n, size=(bcfg["resamples"], n))

    # (a) exact re-implementation by row duplication for the first 25
    #     replicates (independent of the confusion-matrix shortcut)
    by_patient = {key: {pt: g for pt, g in p.groupby("patient_id")}
                  for key, p in pooled_preds.items()}
    for r in range(25):
        chosen = [patients[i] for i in draws[r]]
        deltas = []
        for s in SEEDS:
            f = {}
            for arm in ARMS:
                rows = pd.concat([by_patient[(arm, s)][pt] for pt in chosen])
                f[arm] = f1_score(rows["true_label"], rows["pred_label"],
                                  labels=C, average="macro", zero_division=0)
            deltas.append(f["patnorm"] - f["baseline"])
        check("bootstrap", f"replicate {r} delta (row-duplication)",
              reps.loc[r, "delta_macro_f1"], float(np.mean(deltas)),
              "cv_bootstrap_replicates.csv", 1e-10)

    d = reps["delta_macro_f1"].to_numpy()
    ci = np.percentile(d, [2.5, 97.5])
    check("bootstrap", "CI lower", boot["bootstrap_delta_ci95"][0], ci[0],
          "cv_paired_bootstrap.json", 1e-12)
    check("bootstrap", "CI upper", boot["bootstrap_delta_ci95"][1], ci[1],
          "cv_paired_bootstrap.json", 1e-12)
    check("bootstrap", "replicates", bcfg["resamples"], len(d),
          "cv_bootstrap_replicates.csv")
    obs = (pooled[pooled.arm == "patnorm"]["macro_f1"].to_numpy()
           - pooled[pooled.arm == "baseline"]["macro_f1"].to_numpy()).mean()
    check("bootstrap", "observed mean delta", boot["observed_mean_delta_macro_f1"],
          obs, "cv_paired_bootstrap.json", 1e-12)
    check("bootstrap", "proportion delta>0",
          boot["bootstrap_proportion_delta_gt_0"], float((d > 0).mean()),
          "cv_paired_bootstrap.json", 1e-12)
    check("bootstrap", "decision verdict (a and b)",
          boot["decision_rule"]["verdict"].startswith("no evidence"),
          not (obs > 0 and ci[0] > 0), "cv_paired_bootstrap.json")

    # bootstrap distribution diagnostics
    findings.append({"area": "bootstrap", "item": "bootstrap mean - observed "
                     "(bias)", "reported": None,
                     "recomputed": float(d.mean() - obs), "match": True,
                     "source": "cv_bootstrap_replicates.csv"})
    findings.append({"area": "bootstrap", "item": "bootstrap SD of delta",
                     "reported": None, "recomputed": float(d.std(ddof=1)),
                     "match": True, "source": "cv_bootstrap_replicates.csv"})

    # ---------------------------------------------------------- 5. patients
    pt_rows = []
    for arm in ARMS:
        for pt in patients:
            t, p = [], []
            for s in SEEDS:
                g = by_patient[(arm, s)][pt]
                t.append(g["true_label"]); p.append(g["pred_label"])
            t = pd.concat(t); p = pd.concat(p)
            cm = confusion_matrix(t, p, labels=C)
            sup = cm.sum(1)
            row = {"arm": arm, "patient_id": pt,
                   "fold": int(inp["fold"][inp["patient_id"] == pt][0]),
                   "beats": int(sup.sum() // 5),
                   "accuracy": float(np.trace(cm) / cm.sum()),
                   "N_beats": int(sup[0] // 5),
                   "N_misclassified_per_seed": float((sup[0] - cm[0, 0]) / 5),
                   "N_to_S": cm[0, 1] / 5, "N_to_V": cm[0, 2] / 5,
                   "N_to_F": cm[0, 3] / 5}
            for i, c in enumerate(C):
                row[f"{c}_beats"] = int(sup[i] // 5)
                row[f"{c}_se"] = cm[i, i] / sup[i] if sup[i] else np.nan
            pt_rows.append(row)
    pt = pd.DataFrame(pt_rows)
    pt.to_csv(OUT / "patient_review.csv", index=False)

    # ---------------------------------------------------------- 6. S / F errors
    err_rows = []
    for arm in ARMS:
        p = pd.concat([pooled_preds[(arm, s)] for s in SEEDS])
        sub = p[p["true_label"].isin(["S", "F"])]
        tab = (pd.crosstab([sub["true_label"], sub["original_symbol"],
                            sub["patient_id"]], sub["pred_label"])
               .reindex(columns=C, fill_value=0) / 5)
        tab["beats"] = tab.sum(axis=1)
        tab["arm"] = arm
        err_rows.append(tab.reset_index())
    err = pd.concat(err_rows)
    err.to_csv(OUT / "s_f_error_breakdown.csv", index=False)

    sym_rows = []
    for arm in ARMS:
        p = pd.concat([pooled_preds[(arm, s)] for s in SEEDS])
        sub = p[p["true_label"].isin(["S", "F"])]
        tab = (pd.crosstab(sub["original_symbol"], sub["pred_label"])
               .reindex(columns=C, fill_value=0) / 5)
        tab["arm"] = arm
        sym_rows.append(tab.reset_index())
    pd.concat(sym_rows).to_csv(OUT / "s_f_error_by_symbol.csv", index=False)

    # ---------------------------------------------------------- 7. curves
    cur_rows = []
    for arm in ARMS:
        for s in SEEDS:
            for k in FOLDS:
                dd = RUNS / arm / f"seed{s}" / f"fold{k}"
                h = pd.read_csv(dd / "history.csv")
                m = json.loads((dd / "metrics.json").read_text())
                be = m["best_epoch"]
                cur_rows.append({
                    "arm": arm, "seed": s, "fold": k, "best_epoch": be,
                    "epochs_run": len(h),
                    "epoch_min_inner_val_loss":
                        int(h.loc[h["inner_val_loss"].idxmin(), "epoch"]),
                    "inner_val_loss_epoch1": h["inner_val_loss"].iloc[0],
                    "inner_val_loss_min": h["inner_val_loss"].min(),
                    "inner_val_loss_last": h["inner_val_loss"].iloc[-1],
                    "fit_loss_epoch1": h["fit_loss"].iloc[0],
                    "fit_loss_last": h["fit_loss"].iloc[-1],
                    "inner_f1_mean_abs_epoch_change":
                        h["inner_val_macro_f1"].diff().abs().mean(),
                    "inner_f1_best": h["inner_val_macro_f1"].max(),
                    "inner_f1_median": h["inner_val_macro_f1"].median(),
                    "fit_macro_f1": m["fit"]["macro_f1"],
                    "inner_macro_f1": m["inner_validation"]["macro_f1"],
                    "held_out_macro_f1": m["held_out"]["macro_f1"],
                })
    cur = pd.DataFrame(cur_rows)
    cur.to_csv(OUT / "learning_curve_review.csv", index=False)

    # Selection optimism: same fold as inner-val vs held-out
    sel_rows = []
    for arm in ARMS:
        for f in FOLDS:
            as_inner = cur[(cur.arm == arm) &
                           (cur.fold == (f - 1) % 5)]["inner_macro_f1"].mean()
            as_held = cur[(cur.arm == arm) & (cur.fold == f)][
                "held_out_macro_f1"].mean()
            sel_rows.append({"arm": arm, "fold": f,
                             "macro_f1_when_inner_validation": as_inner,
                             "macro_f1_when_held_out": as_held,
                             "difference": as_inner - as_held})
    pd.DataFrame(sel_rows).to_csv(OUT / "selection_optimism_by_fold.csv",
                                  index=False)

    # ---------------------------------------------------------- 8. documents
    doc_rows = []
    for fname in ["v5a_r1_cv_methodology.md", "v5a_r1_cv_results_discussion.md"]:
        text = (DOC / fname).read_text(encoding="utf-8")
        for pat in [r"N 45,666", r"S 815", r"F 414", r"of the 414", r"of the 815",
                    r"significan"]:
            for mt in re.finditer(pat, text):
                line = text[:mt.start()].count("\n") + 1
                doc_rows.append({"file": fname, "line": line, "pattern": pat,
                                 "context": text[max(0, mt.start() - 60):
                                                 mt.end() + 60].replace("\n", " ")})
    pd.DataFrame(doc_rows).to_csv(OUT / "document_pattern_hits.csv", index=False)

    # ---------------------------------------------------------- output
    fd = pd.DataFrame(findings)
    fd.to_csv(OUT / "verification_checks.csv", index=False)

    checked = fd[fd["reported"].notna()]
    print(f"Numeric/structural checks: {len(checked)}   "
          f"mismatches: {int((~checked['match']).sum())}")
    if (~checked["match"]).any():
        print(checked[~checked["match"]].to_string(index=False))
    print("\nDS1 class counts:", ds1_counts.to_dict())
    print("\nFold-averaged vs pooled:")
    print(fd[fd.area == "estimators"][["item", "recomputed"]].to_string(index=False))
    print("\nBootstrap diagnostics:")
    print(fd[(fd.area == "bootstrap") & fd.reported.isna()][
        ["item", "recomputed"]].to_string(index=False))
    print("\nDocument pattern hits:")
    print(pd.DataFrame(doc_rows).to_string(index=False))
    print(f"\nOutputs: {OUT}")


if __name__ == "__main__":
    main()
