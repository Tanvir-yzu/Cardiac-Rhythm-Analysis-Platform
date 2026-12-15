# V5a-R1 Cross-Validation Experiment: Results and Discussion

*All numbers are DS1 pooled out-of-fold results from the 50 completed runs. They come from `research/tables/v5a_r1_cv/` and `research/figures/v5a_r1_cv/`. No DS2 data were used. These are cross-validation results on development data, **not** final test-set performance.*

## 1. Experiment completion

All 50 pre-registered runs (2 arms × 5 seeds × 5 folds) completed:

- no failures were logged;
- no run was interrupted, renamed or duplicated;
- all 50 checkpoints are byte-distinct;
- every integrity check passed (`cv_completion_audit.csv`);
- the V5a-R1 reference files are unchanged (54 of 54 checksums verified).

On average a run stopped after 26.4 ± 7.2 epochs (baseline) or 24.4 ± 6.2 epochs (patient-normalised).

## 2. Results

### 2.1 Overall performance (seed variability)

Pooled out-of-fold metrics, mean ± SD over five seeds (`cv_summary_seed_variability.csv`):

| Arm | Macro F1 | Accuracy |
|---|---|---|
| Baseline RR (V5a-R1) | 0.484 ± 0.039 | 0.874 ± 0.013 |
| Patient-normalised RR | 0.495 ± 0.027 | 0.864 ± 0.017 |

These are **pooled out-of-fold (OOF)** values, the pre-registered primary endpoint. For each seed, the predictions of the five held-out folds are concatenated (49,025 beats), and one Macro F1 is computed from the resulting confusion matrix. The SD describes variation across the five seeds. Section 2.5 uses a different aggregation, the mean of per-run Macro F1 values, which gives higher numbers (methodology, Section 5).

Paired by seed, the difference in Macro F1 (patient-normalised − baseline) was −0.062, +0.016, +0.019, +0.064 and +0.018 for seeds 0–4. The mean was +0.011 with SD 0.045 (`cv_paired_seed_deltas.csv`). The patient-normalised arm scored higher for four of the five seeds. The between-seed SD of the difference is about four times its mean.

### 2.2 Paired patient-level bootstrap and pre-registered decision

The paired patient-level bootstrap (2,000 replicates, 21 patients) gave a seed-averaged Δ Macro F1 of **+0.011, 95% CI [−0.019, +0.041]** (`cv_paired_bootstrap.json`, Figure `bootstrap_delta_macro_f1.png`).

| Criterion | Result |
|---|---|
| (a) mean Δ > 0 | satisfied (+0.011) |
| (b) lower bound of 95% CI > 0 | **not satisfied** (−0.019) |
| **Verdict** | **No evidence of improvement on DS1** |

The patient-level intervals for each arm's Macro F1 were wide: baseline [0.382, 0.594] and patient-normalised [0.388, 0.607]. These are separate (unpaired) intervals for each arm. Together with the spread of held-out Macro F1 between folds (0.27–0.67, Section 2.4), they indicate that which patients are evaluated has a much larger influence on the result than the choice of RR feature set.

**Composition of Δ.** Macro F1 is the unweighted mean of the four per-class F1 values. The observed Δ of +0.011 is therefore the net of:

- S: +0.129
- F: −0.071
- N: −0.006
- V: −0.008

divided by four, using the per-class F1 means in Section 2.3. The overall difference is a balance between a gain on the S class and a loss on the F class, and the F loss rests mainly on one patient (Section 2.6).

**Scope of the bootstrap interval.** The bootstrap resamples the evaluated patients while keeping the 50 trained models fixed. It therefore does not include the variability from different patients being in the training sets, and probably understates the total uncertainty of Δ. The share of bootstrap replicates with Δ > 0 (0.787, `cv_paired_bootstrap.json`) is not a p-value or a probability of improvement, and is not used for inference.

### 2.3 Per-class performance

Pooled out-of-fold metrics, mean ± SD over seeds (`cv_per_class_metrics.csv`). Figure `per_class_metrics.png` shows the five individual seed values, their mean and their min–max range, because symmetric ± SD bars would extend below zero for the F class:

| Class | Arm | Sensitivity | Positive predictivity | F1 |
|---|---|---|---|---|
| N | Baseline | 0.886 ± 0.015 | 0.986 ± 0.003 | 0.933 ± 0.008 |
| | Patient-norm. | 0.875 ± 0.018 | 0.985 ± 0.002 | 0.927 ± 0.011 |
| S | Baseline | 0.399 ± 0.192 | 0.208 ± 0.083 | 0.255 ± 0.116 |
| | Patient-norm. | 0.496 ± 0.114 | 0.319 ± 0.114 | 0.384 ± 0.113 |
| V | Baseline | 0.924 ± 0.015 | 0.512 ± 0.077 | 0.657 ± 0.064 |
| | Patient-norm. | 0.909 ± 0.024 | 0.506 ± 0.064 | 0.649 ± 0.058 |
| F | Baseline | 0.138 ± 0.171 | 0.069 ± 0.098 | 0.091 ± 0.125 |
| | Patient-norm. | 0.065 ± 0.073 | 0.013 ± 0.008 | 0.020 ± 0.013 |

The pooled confusion matrices, averaged over seeds (`cv_confusion_matrices.csv`, Figure `confusion_matrices_pooled_oof.png`), show three things:

- **S beats.** The share of S beats predicted as S rose from 39.9% to 49.6%, and S beats predicted as N fell from 32.8% to 26.6%. The S results are descriptive and were not tested for significance. S sensitivity rose for four of five seeds and S positive predictivity for all five.
- **F beats.** In both arms, most F beats were classified as N (41.3% and 54.4%) or V (44.3% and 38.7%).
- **N beats wrongly predicted as F** roughly doubled with patient-normalised features: from a mean of 898 to 1,786 beats per seed. The largest sources were patients 114, 223 and 124, with mean N→F errors per seed of 512, 399 and 316 respectively. Because F positive predictivity is the share of correct F predictions among all F predictions, this increase in N→F errors is the main arithmetic contributor to the lower F positive predictivity (0.013 versus 0.069).

### 2.4 Per-fold and per-patient variation

Held-out Macro F1 by fold, mean over seeds (`cv_fold_level.csv`, Figure `per_fold_heldout_macro_f1.png`):

| Held-out fold | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Baseline | 0.674 | 0.607 | 0.475 | 0.278 | 0.535 |
| Patient-norm. | 0.650 | 0.633 | 0.494 | 0.267 | 0.569 |

Differences between folds (0.27 to 0.67) are an order of magnitude larger than the differences between arms. Fold 3 (records 114, 122, 203, 207) is poorly classified by both arms: its S sensitivity was 0.07 for the baseline and 0.10 for the patient-normalised arm.

Per-patient S sensitivity, averaged over seeds, for patients with at least 30 S beats (`cv_per_patient.csv`):

| Patient | S beats | Baseline | Patient-norm. |
|---|---|---|---|
| 209 | 383 | 0.548 | 0.688 |
| 118 | 96 | 0.110 | 0.208 |
| 220 | 94 | 0.602 | 0.568 |
| 223 | 73 | 0.395 | 0.592 |
| 207 | 107 | 0.000 | 0.043 |
| 124 | 31 | 0.019 | 0.026 |

*Exploratory, not pre-registered* (`cv_exploratory_patient_influence.csv`): removing patient 209 from the pooled analysis changes the mean Δ Macro F1 from +0.011 to −0.004. Removing patient 208 changes it to +0.026. The direction of the overall difference therefore depends on individual patients.

### 2.5 Training versus validation: overfitting

Mean ± SD over the 25 runs per arm of the **per-run** Macro F1 (`cv_overfitting_summary.csv`, Figure `overfitting_gap.png`). Here each run's Macro F1 is computed on that run's own fitting folds, inner-validation fold and held-out fold, and the 25 values are averaged. This per-run aggregation is used because it allows a like-for-like comparison of the three roles within the same runs.

| Arm | Fitting folds | Inner validation | Held-out (mean of 25 per-run values) | Gap: fitting − held-out |
|---|---|---|---|---|
| Baseline | 0.940 ± 0.049 | 0.603 ± 0.146 | 0.514 ± 0.151 | 0.427 ± 0.158 |
| Patient-norm. | 0.936 ± 0.062 | 0.599 ± 0.149 | 0.522 ± 0.153 | 0.414 ± 0.169 |

The held-out values in this table (0.514 and 0.522) are **not** the primary endpoint. They are higher than the pooled OOF Macro F1 values of Section 2.1 (0.484 and 0.495). In the per-run average every fold has equal weight, including folds that contain only 2–22 F beats. In the pooled estimate, each of the 412 F beats counts once. Comparisons between arms and the decision rule use only the pooled OOF values.

The selected checkpoint came early: epoch 11.4 on average (range 2–31) for the baseline and 9.4 (range 1–27) for the patient-normalised arm. The inner-validation Macro F1 curves fluctuate strongly between consecutive epochs (Figure `learning_curves_inner_val_macro_f1.png`). Inner-validation Macro F1 was on average 0.09 (baseline) and 0.08 (patient-normalised) higher than held-out Macro F1, with SD about 0.2.

*Exploratory learning-curve statistics* (not pre-registered; `research/tables/v5a_r1_cv_review/learning_curve_review.csv`, `selection_optimism_by_fold.csv`):

- **Loss on fitting folds vs inner validation.** Fitting-fold loss fell from about 0.29 at epoch 1 to about 0.005 at the last epoch. Inner-validation loss reached its minimum at epoch 8.6 (baseline) and 5.8 (patient-normalised) on average, then rose. Its final value was more than twice the minimum in 19 of 25 baseline and 22 of 25 patient-normalised runs.
- **Volatility of the selection metric.** Inner-validation Macro F1 changed by 0.06 per epoch on average. The selected (maximum) value was on average 0.12 above the same run's median epoch value.
- **Same-fold comparison.** For each fold, Macro F1 when that fold served as inner validation (selection set) was higher than when it was the held-out fold. This held in all 10 arm–fold combinations, by 0.03–0.11. The models in the two roles were trained on different patients, so this comparison is consistent with optimism from selection on a noisy metric but does not measure it exactly.

### 2.6 Exploratory error analysis (not pre-registered)

*The following analysis was performed after the results were available (`research/tables/v5a_r1_cv_review/patient_review.csv`, `s_f_error_by_symbol.csv`, `s_f_error_breakdown.csv`). Counts are mean beats per seed. It describes where errors occur and generates hypotheses only.*

- **Worst patients (all in fold 3).**
  - Patient 207 (accuracy 0.21 baseline / 0.23 patient-normalised): 1,178 / 1,122 of its 1,457 left-bundle-branch-block beats (symbol L, AAMI class N) were predicted as V, and 106 / 102 of its 107 S beats were predicted as V.
  - Patient 203 (0.53 / 0.48): 1,115 / 1,302 of 2,528 normal beats were predicted as V.
  - Patient 114 (0.60 / 0.43): 693 normal beats were predicted as S with baseline features. With patient-normalised features, 497 were predicted as S and 512 as F.
- **S class.** Symbol A accounts for 780 of the 816 S beats. The higher S sensitivity of the patient-normalised arm comes mainly from patient 209 (S→N errors 172 → 119; S sensitivity 0.55 → 0.69) and patient 223 (S→V errors 33 → 15). In patients 207 and 118, S beats were mostly predicted as V in both arms.
- **F class.** Of patient 208's 372 F beats, 149 / 200 were predicted as N and 172 / 151 as V; 50 / 20 were correct. The additional N→F errors with patient-normalised features came mainly from patients 114, 223 and 124. Patient 124 had about 1 such error per seed with baseline features and 316 with patient-normalised features.

## 3. Discussion

*Section 3.1 states what the results support. Sections 3.2 and 3.3 contain interpretations and hypotheses that these experiments did not test.*

### 3.1 What the evidence supports

1. **The pre-registered criterion for improvement was not met.** The seed-averaged difference in Macro F1 favoured patient-normalised RR features by 0.011. However, the patient-level 95% interval included zero, and the seed-to-seed SD of the difference (0.045) exceeded the difference itself. On DS1, therefore, there is no evidence that patient-normalised RR features improve overall beat classification. This is a null result, not evidence that the two feature sets are equivalent: the interval (−0.019 to +0.041) is compatible with a small disadvantage as well as an advantage of several points of Macro F1.
2. **The S and F classes moved in opposite directions.** S sensitivity, positive predictivity and F1 were higher with patient-normalised features in most seeds. F-class F1 and positive predictivity were lower, and more N beats were predicted as F (F specificity 0.962 versus 0.980). These class-level differences are descriptive and were not tested for significance. The S gain is concentrated in patients 209 and 223 (exploratory, Section 2.6).
3. **Large variation between patients.** Held-out Macro F1 ranged from 0.27 to 0.67 between folds, and the separate patient-level intervals for each arm are about 0.2 wide. This indicates that results depend more on which patients are held out than on the RR feature set. It is consistent with the known difficulty of inter-patient ECG classification on MIT-BIH.
4. **Severe overfitting in both arms.** Per-run Macro F1 above 0.93 on the fitting folds against about 0.51–0.52 on held-out folds, together with near-zero training loss and rising inner-validation loss (Section 2.5), is consistent with the model fitting patient-specific patterns that do not transfer to new patients. The gap was of similar size with both RR feature definitions.
5. **Noisy model selection.** Inner-validation Macro F1 was on average 0.08–0.09 higher than held-out Macro F1. In the exploratory same-fold comparison it was higher for all 10 arm–fold combinations (0.03–0.11). This is consistent with optimism from selecting the maximum of a noisy metric on 4–5 patients. Inner-validation folds with 2–5 F beats make the F component of the selection metric very unstable. The single 4-record validation set used in the earlier V5a-R1 experiment may be affected in the same way.

### 3.2 Interpretations (hypotheses, not tested here)

- *S beats.* The S class is defined largely by prematurity relative to the patient's own rhythm. Expressing RR intervals relative to a patient baseline may make this cue more comparable between patients. The higher S sensitivity is consistent with this, but the experiment does not isolate the mechanism.
- *F beats.* Fusion beats have only modest RR prematurity. After normalisation, N beats in patients with long or irregular RR baselines (114, 124 and 223 in this data) may fall into the RR region that the model associates with F. This could contribute to the extra N→F errors, but it was not tested. With only 29–38 F beats in two of the fitting sets, and one patient contributing 90.3% of all F beats, F-class conclusions are unreliable for either arm.
- *Overfitting.* The gap between fitting and held-out folds was of similar size with both RR feature definitions. One possible explanation is that much of the patient-specific fitting happens in the morphology branch. The exploratory finding that the worst errors are morphology-related (left-bundle-branch-block beats predicted as V in patient 207, normal beats predicted as V in patient 203) is compatible with this. Neither the explanation nor the relative contribution of the two branches was tested.

### 3.3 Limitations

- Each model is fitted on 57–62% of DS1 (nested rotation), not ~80% as in conventional five-fold cross-validation. Absolute performance may therefore be lower than that of a model trained on all of DS1. This was not measured.
- There are 21 patients, the F class is dominated by patient 208 (90.3% of F beats) and the S class by patient 209 (46.9% of S beats), and the 300 s window and the architecture were not tuned. The bootstrap with 21 clusters gives approximate, probably too-narrow intervals.
- **Scope of the bootstrap.** The patient-level bootstrap resamples the evaluated patients while the 50 trained models stay fixed. It does not include the variability from different training-set compositions, and probably understates the total uncertainty of Δ.
- **Macro F1 hides opposing class effects.** The Δ Macro F1 of +0.011 is the net of a gain in S F1 (+0.129) and a loss in F F1 (−0.071) that rests mainly on one patient. Macro F1 alone should not be read as a uniform change across classes.
- **AAMI class definition.** Class N includes bundle-branch-block beats (MIT-BIH symbols L and R). In patient 207, most left-bundle-branch-block beats were predicted as V in both arms (exploratory, Section 2.6). Errors in such patients reflect the heterogeneity of the AAMI N class as well as the features.
- Both arms use reference annotation positions, and rhythm annotations for episode masking (11 beats). In deployment, R-peak detection errors would affect both feature sets.
- The decision latency includes waiting for the next R peak, typically 0.5–1.2 s at DS1 heart rates, for both arms.
- The patient-normalisation idea was proposed after DS2 results had been observed. Its evaluation here uses DS1 only.
- **Reproducibility not tested empirically.** No run was repeated. Some CUDA operations are non-deterministic according to the PyTorch documentation, so the size of run-to-run differences with identical seeds is unknown. Five seeds capture seed variability only approximately.
- **Exploratory analyses.** The patient-influence analysis (Section 2.4), the learning-curve statistics and same-fold comparison (Section 2.5) and the error analysis (Section 2.6) were not pre-registered. They were performed after the results were known and do not support confirmatory conclusions.

### 3.4 Implications for the next phase

According to the pre-registered rule, DS1 cross-validation does not justify replacing the V5a-R1 RR features with patient-normalised features. Any final DS2 evaluation, which needs separate approval, should be planned with this outcome stated in advance. All evaluated variants should be reported, not only the one with the better DS1 score.
