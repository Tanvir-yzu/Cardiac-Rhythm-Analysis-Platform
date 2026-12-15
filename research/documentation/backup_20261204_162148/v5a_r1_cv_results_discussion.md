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

Paired by seed, the difference in Macro F1 (patient-normalised − baseline) was −0.062, +0.016, +0.019, +0.064 and +0.018 for seeds 0–4. The mean was +0.011 with SD 0.045 (`cv_paired_seed_deltas.csv`). The patient-normalised arm scored higher for four of the five seeds. The between-seed SD of the difference is about four times its mean.

### 2.2 Paired patient-level bootstrap and pre-registered decision

The paired patient-level bootstrap (2,000 replicates, 21 patients) gave a seed-averaged Δ Macro F1 of **+0.011, 95% CI [−0.019, +0.041]** (`cv_paired_bootstrap.json`, Figure `bootstrap_delta_macro_f1.png`).

| Criterion | Result |
|---|---|
| (a) mean Δ > 0 | satisfied (+0.011) |
| (b) lower bound of 95% CI > 0 | **not satisfied** (−0.019) |
| **Verdict** | **No evidence of improvement on DS1** |

The patient-level intervals for each arm's Macro F1 were wide: baseline [0.382, 0.594] and patient-normalised [0.388, 0.607]. This shows that the choice of patients matters far more than the difference between the RR feature sets.

### 2.3 Per-class performance

Pooled out-of-fold metrics, mean ± SD over seeds (`cv_per_class_metrics.csv`, Figure `per_class_metrics.png`):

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
- **N beats wrongly predicted as F** roughly doubled with patient-normalised features: from a mean of 898 to 1,786 beats per seed. The largest sources were patients 114 (512 beats), 223 (399) and 124 (316). This is why F positive predictivity fell to 0.013.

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

Macro F1, mean ± SD over 25 runs per arm (`cv_overfitting_summary.csv`, Figure `overfitting_gap.png`):

| Arm | Fitting folds | Inner validation | Held-out | Gap: fitting − held-out |
|---|---|---|---|---|
| Baseline | 0.940 ± 0.049 | 0.603 ± 0.146 | 0.514 ± 0.151 | 0.427 ± 0.158 |
| Patient-norm. | 0.936 ± 0.062 | 0.599 ± 0.149 | 0.522 ± 0.153 | 0.414 ± 0.169 |

The selected checkpoint came early: epoch 11.4 on average (range 2–31) for the baseline and 9.4 (range 1–27) for the patient-normalised arm. The inner-validation Macro F1 curves fluctuate strongly between consecutive epochs (Figure `learning_curves_inner_val_macro_f1.png`). Inner-validation Macro F1 was on average 0.09 (baseline) and 0.08 (patient-normalised) higher than held-out Macro F1, with SD about 0.2.

## 3. Discussion

*Section 3.1 states what the results support. Sections 3.2 and 3.3 contain interpretations and hypotheses that these experiments did not test.*

### 3.1 What the evidence supports

1. **The pre-registered criterion for improvement was not met.** The seed-averaged difference in Macro F1 favoured patient-normalised RR features by 0.011. However, the patient-level 95% interval included zero, and the seed-to-seed SD of the difference (0.045) exceeded the difference itself. On DS1, therefore, patient-normalised RR features did not demonstrably improve overall beat classification. This is a null result, not evidence that the two feature sets are equivalent: the 21-patient design cannot rule out differences of a few points of Macro F1 in either direction.
2. **The S and F classes moved in opposite directions.** S sensitivity, positive predictivity and F1 were higher with patient-normalised features in most seeds. F-class performance and N specificity towards F were lower. These class-level differences are descriptive and were not tested for significance.
3. **Patient heterogeneity dominates.** The gap between folds (0.27–0.67) and the wide patient-level intervals for each arm show that results depend mainly on which patients are held out. This is consistent with the known difficulty of inter-patient ECG classification on MIT-BIH.
4. **Severe overfitting persists in both arms.** Macro F1 above 0.93 on the fitting folds against about 0.52 on held-out folds indicates that the model learns patient-specific patterns that do not transfer. Changing the RR feature definition did not reduce this gap.
5. **Model selection is noisy.** Checkpoints selected on one inner-validation fold of 4–5 patients over-estimate held-out performance by about 0.08–0.09 Macro F1, with large variance. Inner-validation folds with 2–5 F beats make the F component of the selection metric close to random. The single 4-record validation set used in the earlier V5a-R1 experiment is subject to the same weakness.

### 3.2 Interpretations (hypotheses, not tested here)

- *S beats.* The S class is defined largely by prematurity relative to the patient's own rhythm. Expressing RR intervals relative to a patient baseline may make this cue more comparable between patients. The higher S sensitivity is consistent with this, but the experiment does not isolate the mechanism.
- *F beats.* Fusion beats have only modest RR prematurity. After normalisation, N beats in patients with long or irregular RR baselines (114, 124 and 223 in this data) may fall into the RR region that the model associates with F. This would explain the extra N→F errors. With only 29–38 F beats in two of the fitting sets, and one patient contributing 90% of all F beats, F-class conclusions are unreliable for either arm.
- *Overfitting.* The fitting–held-out gap points to the morphology branch as the main source of patient-specific fitting, since both RR variants show it equally. This was not tested.

### 3.3 Limitations

- Each model is fitted on 57–62% of DS1 (nested rotation), not ~80% as in conventional five-fold cross-validation. Absolute performance is therefore likely to be pessimistic relative to a model trained on all of DS1.
- There are 21 patients, the F class is dominated by patient 208 and the S class by patient 209, and the 300 s window and the architecture were not tuned. The bootstrap with 21 clusters gives approximate, probably too-narrow intervals.
- Both arms use reference annotation positions, and rhythm annotations for episode masking (11 beats). In deployment, R-peak detection errors would affect both feature sets.
- The decision latency includes waiting for the next R peak, typically 0.5–1.2 s at DS1 heart rates, for both arms.
- The patient-normalisation idea was proposed after DS2 results had been observed. Its evaluation here uses DS1 only.
- Five seeds with non-deterministic CUDA kernels capture seed variability only approximately.

### 3.4 Implications for the next phase

According to the pre-registered rule, DS1 cross-validation does not justify replacing the V5a-R1 RR features with patient-normalised features. Any final DS2 evaluation, which needs separate approval, should be planned with this outcome stated in advance. All evaluated variants should be reported, not only the one with the better DS1 score.
