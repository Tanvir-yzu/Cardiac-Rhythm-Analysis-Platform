# V5a-R1 DS1 Cross-Validation: Final Results Review

*Review date: 2026-12-04. Scope: the 50 completed DS1 nested cross-validation runs (2 RR feature arms × 5 seeds × 5 patient-grouped folds). All numbers below are **DS1 cross-validation results on development data**. They are not independent test-set performance. No DS2 file was opened, no model was trained or loaded, and no existing prediction, checkpoint, metric or protected V5a-R1 file was modified (protection check: 54 of 54 checksums unchanged).*

The review was carried out with an independent script, `ai_engine/evaluation/review_v5a_r1_cv.py`. It recomputes every reported quantity from the raw per-run files `held_out_predictions.csv`, `metrics.json` and `history.csv`, using scikit-learn and none of the code in `summarize_v5a_r1_cv.py`. Its outputs are in `research/tables/v5a_r1_cv_review/`.

---

## 1. Verdict in brief

| Item | Result |
|---|---|
| Reported Macro F1, accuracy, per-class Se / +P / F1, confusion matrices, seed SDs | **All verified**: 390 of 390 numeric and structural checks match (`verification_checks.csv`) |
| Paired patient-level bootstrap | **Verified**: 25 replicates reproduced exactly by an independent row-duplication method; CI, observed Δ and decision rule recomputed |
| Pre-registered decision | **Correctly reported**: Δ Macro F1 = +0.011, 95% CI [−0.019, +0.041], so "no evidence of improvement on DS1" |
| Seeds and folds | All 5 × 5 × 2 runs present and consistent |
| Documentation discrepancies | **2 factual errors** (methodology, DS1 class counts), **3 wording or explanation issues**, **1 figure presentation issue**, **5 missing limitations** (Section 8) |

No reported result is changed by this review. The factual errors affect descriptive dataset counts in the methodology text only. They do not affect any computed metric.

---

## 2. Verification of reported metrics

Sources compared against recomputation from the 50 `held_out_predictions.csv` files:

| Output file | What was checked | Result |
|---|---|---|
| `*/metrics.json` (50 runs) | held-out Macro F1 and confusion matrix | 100 of 100 match (tolerance 1e-12) |
| `cv_runs.csv` | held-out Macro F1 per run | 50 of 50 match |
| `cv_pooled_per_seed.csv` | pooled out-of-fold Macro F1, accuracy, per-class Se / +P / F1 (10 arm-seed rows × 14 columns) | 140 of 140 match |
| `cv_summary_seed_variability.csv` | mean and SD (ddof = 1) of Macro F1 and accuracy | 8 of 8 match |
| `cv_per_class_metrics.csv` | mean and SD of Se, +P, F1 for 4 classes × 2 arms | 48 of 48 match |
| `cv_confusion_matrices.csv` | 5-seed summed confusion matrices | 2 of 2 match |
| `cv_fold_level.csv` | held-out Macro F1 mean per arm and fold | 10 of 10 match |
| `cv_paired_bootstrap.json`, `cv_bootstrap_replicates.csv` | see Section 3 | all match |

Every pooled prediction set contains exactly the 49,025 DS1 `beat_uid` values, with no duplicates.

**Verified headline values** (pooled out-of-fold, mean ± SD over 5 seeds):

| | Baseline RR | Patient-normalised RR |
|---|---|---|
| Macro F1 | 0.4838 ± 0.0387 | 0.4948 ± 0.0266 |
| Accuracy | 0.8741 ± 0.0135 | 0.8645 ± 0.0168 |
| S Se / +P / F1 | 0.399 / 0.208 / 0.255 | 0.496 / 0.319 / 0.384 |
| F Se / +P / F1 | 0.138 / 0.069 / 0.091 | 0.065 / 0.013 / 0.020 |
| V Se / +P / F1 | 0.924 / 0.512 / 0.657 | 0.909 / 0.506 / 0.649 |
| N Se / +P / F1 | 0.886 / 0.986 / 0.933 | 0.875 / 0.985 / 0.927 |

**Two estimators of held-out performance appear in the documents and must not be confused** (see D3):

- *Pooled out-of-fold Macro F1*, the pre-registered primary endpoint: 0.484 (baseline) and 0.495 (patient-normalised).
- *Mean of the 25 per-run held-out Macro F1 values*, used in the overfitting table: 0.514 and 0.522.

The fold-averaged value is higher because per-fold Macro F1 treats a fold's 2–22 F beats with the same weight as a fold with 372.

---

## 3. Paired patient-level bootstrap

**Calculation: verified.**

- The random draws were regenerated with the pre-registered settings (`numpy.random.default_rng(20261204)`, 2,000 × 21 patient indices).
- For replicates 0–24, every resampled patient's prediction rows were physically duplicated for each arm and seed, and Macro F1 was recomputed with `sklearn.metrics.f1_score`. All 25 replicate Δ values match `cv_bootstrap_replicates.csv` to within 1e-10. This confirms that the confusion-matrix shortcut used in `summarize_v5a_r1_cv.py` is equivalent to resampling patients.
- The same resampled patients were applied to both arms and all five seeds in each replicate, so the comparison is paired as required.
- Recomputed from the 2,000 replicates:
  - 95% percentile CI [−0.01943, +0.04060]
  - observed mean Δ +0.01099
  - proportion of replicates with Δ > 0: 0.787

  All three are identical to `cv_paired_bootstrap.json`.
- Bootstrap bias (mean of replicates minus observed) is +0.0005, which is negligible. The bootstrap SD of Δ is 0.015.

**Interpretation: correct, with the clarifications below.**

1. The decision rule was applied as pre-registered. Criterion (a), Δ > 0, is met. Criterion (b), CI lower bound > 0, is **not** met. The verdict "no evidence of improvement on DS1" is the only conclusion the analysis supports. **No statistical significance may be claimed.**
2. The figure 0.787 is the share of bootstrap replicates with Δ > 0. It is **not** a p-value or a posterior probability, and should not be reported as "79% probability of improvement".
3. The two uncertainty sources are kept separate, as specified. The seed SD of Δ (0.045) is three times the patient-bootstrap SD of the seed-averaged Δ (0.015). These measure different things: run-to-run training variability versus patient-sampling variability for a fixed set of trained models. They must not be added together or compared as if they were the same quantity.
4. **Missing limitation (M1).** The bootstrap resamples *evaluation* patients while keeping the 50 trained models fixed. It does not capture the uncertainty that comes from which patients were in each training set. The interval therefore probably understates the total uncertainty of Δ. This is in addition to the known under-coverage of percentile intervals with only 21 clusters, which the methodology already mentions.
5. **Decomposition of Δ.** Macro F1 is the mean of four per-class F1 values. The +0.011 is the net of +0.129 (S F1) − 0.071 (F F1) − 0.006 (N) − 0.008 (V), divided by four. The overall difference is thus a balance between a gain on S and a loss on F, and the F loss rests on very few F beats (Section 6.2). This decomposition is not stated in the results document.

---

## 4. Seeds and folds

Held-out Macro F1 per run, recomputed (`recomputed_fold_seed_matrix.csv`):

| Arm | Fold | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean ± SD |
|---|---|---|---|---|---|---|---|
| Baseline | 0 | 0.813 | 0.593 | 0.684 | 0.634 | 0.647 | 0.674 ± 0.084 |
| | 1 | 0.661 | 0.446 | 0.616 | 0.644 | 0.668 | 0.607 ± 0.092 |
| | 2 | 0.466 | 0.527 | 0.472 | 0.488 | 0.420 | 0.475 ± 0.039 |
| | 3 | 0.308 | 0.287 | 0.265 | 0.263 | 0.268 | 0.278 ± 0.019 |
| | 4 | 0.506 | 0.510 | 0.473 | 0.648 | 0.538 | 0.535 ± 0.067 |
| Patient-norm. | 0 | 0.561 | 0.646 | 0.739 | 0.654 | 0.647 | 0.649 ± 0.063 |
| | 1 | 0.699 | 0.500 | 0.581 | 0.684 | 0.700 | 0.633 ± 0.089 |
| | 2 | 0.505 | 0.489 | 0.432 | 0.554 | 0.491 | 0.494 ± 0.043 |
| | 3 | 0.289 | 0.269 | 0.293 | 0.247 | 0.237 | 0.267 ± 0.025 |
| | 4 | 0.497 | 0.614 | 0.654 | 0.593 | 0.485 | 0.569 ± 0.074 |

The largest single-run differences between arms are in seed 0. For fold 0, baseline scored 0.813 and patient-normalised 0.561. This one run largely explains why seed 0 is the only seed with a negative pooled Δ (−0.062).

---

## 5. Worst-performing folds and patients

**Folds.** Fold 3 (records 114, 122, 203, 207) is the worst for both arms: held-out Macro F1 0.278 and 0.267, S sensitivity 0.07 and 0.10. Fold 2 (108, 124, 215, 223) is second worst (0.475 and 0.494).

**Patients**, per-beat accuracy over all 5 seeds (`patient_review.csv`):

| Patient (fold) | Accuracy, baseline / patient-norm. | Main error, mean beats per seed |
|---|---|---|
| 207 (3) | 0.205 / 0.230 | 1,178 / 1,122 of 1,457 left-bundle-branch-block (L) beats predicted as V; 106 of 107 A beats predicted as V |
| 203 (3) | 0.534 / 0.477 | 1,115 / 1,302 of 2,528 normal beats predicted as V |
| 114 (3) | 0.598 / 0.431 | baseline: 693 normal beats predicted as S; patient-normalised: 512 predicted as F and 497 as S |
| 215 (2) | 0.801 / 0.917 | — |
| 208 (0) | 0.877 / 0.868 | F beats predicted as N or V (Section 6.2) |

These patterns are **morphology-driven** errors:
- In patient 207, left-bundle-branch-block beats are mapped to AAMI class N but have a wide QRS like a V beat.
- In patient 203, normal beats in a noisy, irregular rhythm are called V.

The RR features cannot correct either pattern, which is consistent with both arms performing poorly on fold 3.

---

## 6. S-class and F-class error analysis

### 6.1 S class (816 DS1 beats; `s_f_error_by_symbol.csv`, `s_f_error_breakdown.csv`)

Errors are dominated by symbol **A** (atrial premature beats, 780 beats). Mean per seed, baseline → patient-normalised:

- A beats predicted as S: 323 → 402
- A beats predicted as N: 237 → 194
- A beats predicted as V: 200 → 179

| Patient | S beats | Main S error, baseline → patient-norm. |
|---|---|---|
| 209 | 383 | S → N: 172 → 119 (S sensitivity 0.55 → 0.69) |
| 207 | 107 | S → V: 106 → 102 (sensitivity ≈ 0 in both arms) |
| 118 | 96 | S → V: 52 → 48, S → N: 32 → 27 (patient 118 has right-bundle-branch-block morphology) |
| 223 | 72 | S → V: 33 → 15 (sensitivity 0.39 → 0.59) |
| 220 | 94 | S → N: 20 → 33 (sensitivity 0.60 → 0.57) |

The S gain in the patient-normalised arm comes mainly from fewer S → N errors in patient 209, plus patient 223. In patients 207 and 118, S beats are called V because of abnormal conduction morphology, and patient-normalised RR does not help them. Removing patient 209 turns the pooled Δ Macro F1 negative (−0.004; exploratory analysis, `cv_exploratory_patient_influence.csv`).

### 6.2 F class (412 DS1 beats)

- Patient 208 contains 372 of the 412 F beats (90.3%). Its F beats were predicted as N 149 / 200 times and as V 172 / 151 times per seed (baseline / patient-normalised). Only 50 / 20 were correct.
- When fold 0 (containing 208) is held out, the fitting folds contain only 38 F beats. F sensitivity on 208 therefore measures generalisation from about 40 F beats of other patients.
- F positive predictivity collapses in the patient-normalised arm because **N beats predicted as F** doubled (mean 898 → 1,786 per seed). The extra errors come from patients 114 (512 per seed), 223 (399) and 124 (316); with baseline features, patient 124 had only about 1 such error.
- F-class conclusions for either arm are not reliable: one patient dominates the class, and some inner-validation folds contain only 2–5 F beats.

---

## 7. Overfitting, explained from the learning curves

From the 50 `history.csv` files (`learning_curve_review.csv`; figures `learning_curves_*.png`):

| Mean over 25 runs | Baseline | Patient-norm. |
|---|---|---|
| Fitting-fold loss, epoch 1 → last epoch | 0.287 → 0.004 | 0.285 → 0.005 |
| Epoch of minimum inner-validation loss | 8.6 | 5.8 |
| Inner-validation loss, minimum → last epoch | 0.388 → 0.946 | 0.428 → 1.217 |
| Runs whose final inner-validation loss is more than twice the minimum | 19 of 25 | 22 of 25 |
| Selected epoch (best inner-validation Macro F1) | 11.4 (range 2–31) | 9.4 (range 1–27) |
| Runs that selected epoch ≤ 5 | 4 | 5 |
| Mean absolute change in inner-validation Macro F1 per epoch | 0.061 | 0.060 |
| Best minus median inner-validation Macro F1 per run | 0.124 (both arms pooled) | |
| Macro F1: fitting / inner validation / held-out | 0.940 / 0.603 / 0.514 | 0.936 / 0.599 / 0.522 |

The curves show what drives the gap:

1. **Memorisation.** Training loss falls almost to zero (≈0.005), while inner-validation loss reaches its minimum within 6–9 epochs and then rises two- to three-fold. The model fits the training patients almost perfectly and stops generalising early. The Macro F1 gap between fitting and held-out folds is 0.41–0.43.
2. **Noisy selection.** Inner-validation Macro F1 changes by about 0.06 per epoch, and the selected epoch is the maximum of a noisy curve: 0.12 above that run's median epoch. Selecting the maximum produces optimism. For the *same fold*, Macro F1 when that fold served as inner validation (the selection set) exceeded its Macro F1 when held out, for **all 10 arm–fold combinations**, by 0.03–0.11 (`selection_optimism_by_fold.csv`). The models in the two roles have different training sets, so this is supporting evidence rather than an exact measure of selection bias.
3. **Arm-specific instability.** With patient-normalised features, inner-validation loss on fold 3 (held-out fold 2) spikes to as high as 4.5 (`learning_curves_inner_val_loss.png`). This indicates more unstable probability calibration for those patients. It is descriptive only.
4. The correlation between selected epoch and held-out Macro F1 is weak (r = 0.24, 50 runs), so later selected epochs do not reliably give better held-out results.

---

## 8. Documentation consistency: discrepancies

| ID | Severity | File, location | Statement | Evidence | Correction |
|---|---|---|---|---|---|
| **D1** | Factual error | `v5a_r1_cv_methodology.md`, line 7 | "49,025 beats: N 45,666; S 815; V 3,590; F 414" | `ds1_clean_inputs.npz` / `fold_audit.csv`: N 44,207; S 816; V 3,590; F 412. The stated counts sum to 50,485, not 49,025 | Replace with N 44,207; S 816; V 3,590; F 412 |
| **D2** | Factual error | `v5a_r1_cv_methodology.md`, line 30 | "372 of the 414 F beats … 383 of the 815 S beats" | `fold_audit.csv`, `ds1_folds.csv`: 208 has 372 of 412 F (90.3%); 209 has 383 of 816 S (46.9%) | Replace 414 → 412 and 815 → 816 |
| **D3** | Missing explanation | `v5a_r1_cv_results_discussion.md`, §2.1 vs §2.5 (line 93) | Held-out Macro F1 reported as 0.484 (§2.1) and 0.514 (§2.5) | `cv_summary_seed_variability.csv` gives pooled out-of-fold values; `cv_overfitting_summary.csv` gives means of per-run values (Section 2) | State in §2.5 that it uses the per-run mean and that the primary endpoint is the pooled value |
| **D4** | Ambiguous wording | `v5a_r1_cv_results_discussion.md`, line 61 | "patients 114 (512 beats), 223 (399) and 124 (316)" | `patient_review.csv`: these are mean N → F errors **per seed** | Write "mean per seed" |
| **D5** | Mild overstatement | `v5a_r1_cv_results_discussion.md`, line 40 | "This shows that the choice of patients matters far more than the difference between the RR feature sets." | The per-arm intervals are marginal, not paired. The stronger evidence is the 0.27–0.67 spread between folds | Use "indicates", and cite the spread between folds |
| **D6** | Figure presentation | `research/figures/v5a_r1_cv/per_class_metrics.png` | Symmetric ± SD error bars | F sensitivity, baseline 0.138 ± 0.171, implies values below 0 and is clipped at the axis. The legend in the F1 panel overlaps the baseline S error bar | Show individual seed points or min–max ranges; move the legend outside the plot area |

**Checked and found consistent:**
- 57–62% fitting share (`rotation_audit.csv`: 0.571–0.622)
- 92 beats with undefined baseline and 8,103 beats (16.5%) within the first 300 s (`patnorm_feature_summary.json`)
- 38 and 29 F beats in fitting rotations 0 and 4
- per-seed Δ values and "4 of 5 seeds" statements (`cv_paired_seed_deltas.csv`)
- S sensitivity higher in 4 of 5 seeds and S positive predictivity in 5 of 5
- epochs run, 26.4 ± 7.2 and 24.4 ± 6.2
- gap between inner validation and held-out, 0.09 / 0.08 with SD ≈ 0.2
- removing patient 209 / 208 gives −0.004 / +0.026
- all per-patient S sensitivities in §2.4
- confusion-matrix percentages in §2.3

Neither document claims statistical significance or describes cross-validation results as test performance. Every use of "significance" in either document is a negation ("not tested for significance").

---

## 9. Unsupported claims, misleading interpretations and missing limitations

**Claims that are supported as written:**
- "No evidence of improvement on DS1"
- the per-class directions (S up, F down) labelled as descriptive
- "severe overfitting persists in both arms"
- "patient heterogeneity dominates" (with D5 wording)

**Interpretations that need care:**
- §3.1 item 5 ("checkpoints … over-estimate held-out performance by about 0.08–0.09") compares *different* folds. The same-fold comparison in Section 7 supports the claim and should be cited, with the caveat that training sets differ.
- §3.2 attributes the overfitting to the morphology branch. This is labelled a hypothesis and should stay one. The morphology-driven errors in patients 207 and 203 (Section 5) are consistent with it but do not test it.
- The 0.787 proportion of positive bootstrap replicates should not be added to the thesis text. If included, it must be described as a share of bootstrap replicates, not a probability.

**Missing limitations to add to the results document:**

- **M1.** The patient bootstrap is conditional on the trained models and does not include training-set variability (Section 3).
- **M2.** Macro F1 Δ is a net of a large S gain and an F loss that rests on one patient. Reporting Macro F1 alone hides this (Section 3, item 5).
- **M3.** AAMI class N includes bundle-branch-block beats (L, R). Patient 207's L beats are mostly predicted as V in both arms. The class definition therefore contributes to the errors, independent of the RR features.
- **M4.** Reproducibility was not empirically verified by repeating any run. The statement that "a few CUDA kernels have no deterministic implementation" is based on PyTorch documentation, not on an observed difference between repeated runs.
- **M5.** The analyses in this review (per-symbol errors, same-fold selection comparison, learning-curve statistics, patient-influence analysis) were **not pre-registered**. They are exploratory and should be labelled as such in the thesis.

---

## 10. What the thesis can state

> On DS1 patient-grouped nested cross-validation (21 patients, 5 seeds), patient-normalised RR features gave a pooled out-of-fold Macro F1 of 0.495 ± 0.027, against 0.484 ± 0.039 for the original V5a-R1 RR features. The paired difference was +0.011 (patient-level bootstrap 95% CI −0.019 to +0.041). The pre-registered criterion for improvement was therefore not met, and no improvement is claimed. Descriptively, S-class detection was higher and F-class performance lower with patient-normalised features. Both arms showed severe overfitting (fitting-fold Macro F1 ≈ 0.94 against held-out ≈ 0.51) and strong variation between patients (held-out fold Macro F1 0.27–0.67). These are cross-validation estimates on development data, not independent test performance.

---

## 11. Files produced by this review

| File | Content |
|---|---|
| `ai_engine/evaluation/review_v5a_r1_cv.py` | Independent, read-only verification script |
| `research/tables/v5a_r1_cv_review/verification_checks.csv` | All 390 checks: reported value, recomputed value, match flag, source |
| `research/tables/v5a_r1_cv_review/recomputed_pooled_per_seed.csv` | Independently recomputed pooled metrics |
| `research/tables/v5a_r1_cv_review/recomputed_fold_seed_matrix.csv` | 5 × 5 held-out Macro F1 matrix per arm |
| `research/tables/v5a_r1_cv_review/patient_review.csv` | Per-patient accuracy, per-class sensitivity and N-error breakdown |
| `research/tables/v5a_r1_cv_review/s_f_error_breakdown.csv` | S and F errors by symbol and patient |
| `research/tables/v5a_r1_cv_review/s_f_error_by_symbol.csv` | S and F errors by original MIT-BIH symbol |
| `research/tables/v5a_r1_cv_review/learning_curve_review.csv` | Per-run learning-curve statistics |
| `research/tables/v5a_r1_cv_review/selection_optimism_by_fold.csv` | Same-fold inner-validation vs held-out Macro F1 |
| `research/tables/v5a_r1_cv_review/document_pattern_hits.csv` | Document locations of the D1/D2 numbers and every use of "significance" |
| `research/documentation/v5a_r1_cv_final_review.md` | This report |

---

## 12. Resolution record (2026-12-04)

*Sections 1–11 above are the original review findings and are kept unchanged as the record of the review. This section records how each finding was addressed. Only documentation, one figure and the figure code in the summary script were changed. No experimental result, metric, prediction, checkpoint, bootstrap replicate or raw-data file was modified, and no model was trained or loaded.*

### 12.1 Discrepancies D1–D6: all resolved

| ID | Resolution | Where |
|---|---|---|
| D1 | DS1 class counts corrected to N 44,207; S 816; V 3,590; F 412. Before editing, confirmed to sum to exactly 49,025 in both `ds1_clean_inputs.npz` and `fold_audit.csv` | `v5a_r1_cv_methodology.md` §1 |
| D2 | Corrected to "372 of the 412 F beats (90.3%)" and "383 of the 816 S beats (46.9%)" | `v5a_r1_cv_methodology.md` §2 |
| D3 | The two aggregations are defined and distinguished: pooled out-of-fold Macro F1 (0.484 / 0.495; every beat counted once; primary endpoint) and mean per-run held-out Macro F1 (0.514 / 0.522; every fold weighted equally; overfitting analysis only). The §2.5 table column is relabelled | `v5a_r1_cv_methodology.md` §5; `v5a_r1_cv_results_discussion.md` §2.1, §2.5 |
| D4 | N→F counts labelled "mean per seed"; the causal phrase "This is why…" replaced by the arithmetic explanation of positive predictivity | `v5a_r1_cv_results_discussion.md` §2.3 |
| D5 | "shows" changed to "indicates"; per-arm intervals labelled unpaired; the 0.27–0.67 spread between folds cited | `v5a_r1_cv_results_discussion.md` §2.2, §3.1 |
| D6 | Figure redrawn: five seed values, mean and min–max range; no implied negative values; y-axis 0–1; legend above the panels. The summary script now delegates to the corrected implementation, so re-running the summary reproduces the corrected figure (byte-identical, SHA-256 `78d48970…`) instead of the old ±SD plot | `research/figures/v5a_r1_cv/per_class_metrics.png`; `ai_engine/evaluation/plot_v5a_r1_cv_per_class.py`; `ai_engine/training/summarize_v5a_r1_cv.py` |

### 12.2 Limitations M1–M5: all added

| ID | Limitation | Where added |
|---|---|---|
| M1 | The patient-level bootstrap holds the trained models fixed and does not include training-set variability, so it probably understates total uncertainty | methodology §5; results §2.2, §3.3 |
| M2 | Δ Macro F1 (+0.011) is the net of an S gain (+0.129 F1) and an F loss (−0.071 F1) that rests mainly on one patient | results §2.2, §3.3 |
| M3 | AAMI class N includes bundle-branch-block beats (L, R); most left-bundle-branch-block beats of patient 207 were predicted as V in both arms | methodology §3; results §2.6, §3.3 |
| M4 | Reproducibility was not tested empirically; no run was repeated | methodology §4; results §3.3 |
| M5 | The analyses that were not pre-registered are labelled exploratory | methodology §5; results §2.4–§2.6, §3.3 |

Wording that was causal or too strong was also made more cautious (for example, "did not demonstrably improve" became "no evidence that…"; "would explain" became "could contribute to…, not tested"). The design rationale for the paired-average baseline is now marked as not validated separately.

### 12.3 Verification after the corrections

| Check | Result |
|---|---|
| Summary workflow re-run (`summarize_v5a_r1_cv`) | Completed; completion audit 50 of 50 runs valid, 0 failures, 50 unique checkpoints, 0 cross-run problems |
| Summary outputs compared with the pre-run SHA-256 checksums | All 24 tables, including the bootstrap replicates and all metric tables, and all 9 figures are **byte-identical** to before |
| Independent review re-run (`review_v5a_r1_cv`) | **390 of 390 checks passed, 0 mismatches**; the incorrect D1/D2 counts no longer appear in either document |
| V5a-R1 protection manifest (`protect_v5a_r1 --verify`) | **54 of 54 checksums unchanged** |
| DS2 access | **None.** All scripts run read only the DS1-only CV inputs and CV outputs; none references a file containing DS2 |

### 12.4 Conclusion unchanged

The pre-registered result stands: Δ Macro F1 = +0.011, paired patient-level bootstrap 95% CI [−0.019, +0.041]. **No evidence of improvement on DS1.** No statistical significance is claimed. All values remain DS1 cross-validation estimates, not independent test performance. DS2 evaluation has not been performed and needs separate approval.

### 12.5 Backups made during the resolution

| Backup | Content |
|---|---|
| `research/documentation/backup_20261204_162148/` | Methodology and results documents before correction |
| `research/figures/v5a_r1_cv/backup_20261204_162148/` | Original ±SD `per_class_metrics.png` |
| `research/documentation/backup_20261204_163438/` | This review report before Section 12 was added |
| `ai_engine/training/backup_20261204_163438/` | `summarize_v5a_r1_cv.py` before the figure change |
| `research/tables/backup_cv_tables_20261204_163438/`, `research/figures/backup_cv_figures_20261204_163438/` | Copies of all CV tables and figures before the summary re-run |
| `research/tables/v5a_r1_cv_review_run1_20261204_162148/`, `…_run2_20261204_163438/` | Outputs of the earlier review runs (renamed, not deleted) |
