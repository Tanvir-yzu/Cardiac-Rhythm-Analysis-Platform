# V5a-R1 Cross-Validation Experiment: Methodology

*Experiment: patient-grouped nested cross-validation on DS1, comparing the original V5a-R1 RR features with patient-normalised RR features. Configuration pre-registered in `research/tables/v5a_r1_cv/experiment_config.json` (SHA-256 `45aa9f6b…`) before any training run.*

## 1. Data and protected test set

The experiment used the V5a-R1 *clean* dataset derived from the MIT-BIH Arrhythmia Database under the inter-patient protocol of de Chazal et al. (2004). The four paced records (102, 104, 107, 217) were excluded at record level, and the AAMI EC57 classes N, S, V and F were modelled. Record 201 was excluded because it comes from the same subject as DS2 record 202. The development data therefore comprise 21 DS1 patients (49,025 beats: N 44,207; S 816; V 3,590; F 412).

DS2 had been evaluated once with the V5a-R1 model before this experiment was designed, and is treated as a protected test set. No script in this experiment reads DS2. The cross-validation input file was created by selecting rows by DS1 record identifier before any label array was indexed, and every script asserts that no DS2 record is present. The idea of patient-normalised RR features was first raised after the DS2 results had been seen. Its justification and its evaluation, however, rely only on DS1 evidence and on prior literature. This sequence is disclosed here for transparency.

## 2. Patient-grouped nested cross-validation

The 21 DS1 patients were partitioned into five folds by a deterministic procedure that used DS1 labels only:

1. A greedy initial assignment placed patients in order of their share of the rare classes.
2. A local search of single-patient moves and pairwise swaps then minimised the summed absolute deviation of each fold's class share from 20%, with at least four patients per fold.

Every beat of a patient belongs to exactly one fold.

For each held-out fold *k*, fold (*k*+1) mod 5 served as the inner-validation fold, and the remaining three folds were used for model fitting. The inner-validation fold was used exclusively for:

- checkpoint selection (highest inner-validation Macro F1),
- early stopping (patience 15 epochs),
- the learning-rate schedule.

The held-out fold was used only to estimate performance. This rotation keeps model selection separate from performance estimation.

**Limitation of the design.** Each model is fitted on only 57–62% of DS1, not the roughly 80% of conventional five-fold cross-validation. The estimates therefore describe models trained on less data than a final model would use, and they are not equivalent to conventional 80/20 five-fold cross-validation.

**Class concentration.** Rare classes are concentrated in very few patients. Record 208 contains 372 of the 412 F beats (90.3%) and record 209 contains 383 of the 816 S beats (46.9%). As a result, the fitting folds of rotations 0 and 4 contain only 38 and 29 F beats respectively. Some inner-validation and held-out folds contain only 2–5 F beats. No F beats were removed, no folds were altered and no class definitions were changed to compensate.

## 3. RR feature sets

Both arms use five RR features computed from the annotated beat positions with identical validity rules:

- intervals outside 200–6000 ms are treated as missing;
- intervals overlapping annotated flutter episodes are treated as missing (11 DS1 beats, all in record 207).

| # | Baseline (V5a-R1) | Patient-normalised |
|---|---|---|
| 1 | log(pre-RR) | log(pre-RR / *B*) |
| 2 | log(post-RR) | log(post-RR / *B*) |
| 3 | log(local median RR) | log(local median RR / *B*) |
| 4 | pre-RR / local median RR | identical |
| 5 | post-RR / pre-RR | identical |

The local median RR feature is calculated as the median of valid RR intervals among the ten most recent interval positions ending at or before the current heartbeat. This includes the current heartbeat's preceding RR interval when valid. Consequently, fewer than ten intervals may contribute when some intervals are invalid or insufficient historical observations are available.

**Patient-specific baseline *B*.** For beat *i*, let RR*j* be the interval between annotated beats *j* and *j*+1. Let *p*j = (RR*j*−1 + RR*j*)/2 be the average of two consecutive valid intervals, which becomes available at the time of beat *j*+1. *B*i is the median of all *p*j that became available strictly before beat *i* and no more than 300 s before it. The current beat's own pre-RR is therefore never part of its baseline.

The design rationale is as follows. Averaging adjacent intervals is expected to largely offset the short coupling interval and the compensatory pause that follow an ectopic beat. The median of these averages should therefore remain close to the underlying cycle length even with frequent ectopy, without using any class label. This rationale was not validated separately: no experiment compared *B* with an independent estimate of the normal cycle length. *B* is undefined when fewer than three averages are available (92 DS1 beats at the start of records), and these values are imputed. The 300 s window was fixed in advance and was not tuned.

**Properties verified by automated tests** (13 tests, all passing):

- *Causality.* Features of beat *t* are identical when every beat after *t*+1 is removed. Features 1, 3 and 4 and *B* are identical even when beat *t*+1 is removed. A deliberately non-causal mutant (whole-record median) was detected by the test.
- *Label independence.* Permuting the class symbols, or replacing them all with "N", leaves every feature unchanged.
- *Alignment.* Rows are matched by a unique beat identifier (`record:sample`). Features 4 and 5 equal the V5a-R1 values exactly.

**Unseen patients.** *B* is computed online from the new patient's own unlabelled beat stream. No labels, calibration or retraining are needed. During the first minutes of a recording *B* rests on a shorter history: 8,103 of 49,025 DS1 beats (16.5%) occur within the first 300 s of their record.

**Decision latency.** Features 2 and 5 require the next R peak. A beat can therefore be classified only once the next R peak has been detected, one RR interval after the beat, or after the 500 ms post-R morphology window if that is later. With the DS1 baseline cycle lengths of 535–1,135 ms the decision delay is typically 0.5–1.2 s, and it is longer after pauses. Because the 500 ms window does not guarantee that the next R peak has occurred, the binding constraint is usually the next R peak. This latency is identical in both arms. Neither arm uses any other future information.

**Common limitations.**

- Both arms use the reference annotation positions rather than detector output. They also use expert rhythm annotations for episode masking, which affects 11 DS1 beats. In deployment, R-peak detection errors would propagate into both feature sets.
- The AAMI class N includes left and right bundle-branch-block beats (MIT-BIH symbols L and R), whose QRS complexes are wide and can resemble ventricular beats. This class definition is part of the AAMI standard and was not changed. It applies equally to both arms.

## 4. Pre-processing, model and training

RR median imputation and z-score scaling were estimated separately for every run on its fitting folds only. A test confirms that the fitted parameters do not change when every non-fitting row is altered. Signal pre-processing (MLII lead, 200 ms and 600 ms median-filter baseline removal, 40 Hz zero-phase low-pass filter) contains no fitted parameters.

The V5a-R1 architecture and hyper-parameters were kept unchanged:

- a 1-D CNN morphology branch, an RR multilayer-perceptron branch and a fusion classifier;
- AdamW (learning rate 5×10⁻⁴, weight decay 5×10⁻⁴), batch size 128, at most 80 epochs, gradient clipping at 1.0;
- ReduceLROnPlateau on inner-validation Macro F1;
- cross-entropy with square-root inverse-frequency class weights computed on the fitting folds;
- float16 mixed precision on an NVIDIA RTX 4050 Laptop GPU.

Seeds 0–4 were pre-declared. Both arms used identical folds, seeds and settings: 2 arms × 5 seeds × 5 folds = 50 runs. Training used fixed seeds, deterministic cuDNN settings and `torch.use_deterministic_algorithms(True, warn_only=True)`. According to the PyTorch documentation, some CUDA operations used by the model have no deterministic implementation. Bit-exact reproducibility is therefore not guaranteed. It was also **not tested empirically**: no run was repeated, so the size of any run-to-run difference with identical seeds is unknown.

## 5. Evaluation and statistical analysis

**Primary endpoint.** For each arm and seed, the held-out predictions of the five folds were concatenated, giving pooled out-of-fold predictions for all 49,025 DS1 beats. From these pooled predictions we computed:

- Macro F1 over N, S, V and F;
- accuracy;
- per-class sensitivity (Se), positive predictivity (+P), specificity and F1.

**Two ways of aggregating held-out performance.** The results report two estimates, which answer different questions and must not be interchanged:

- **Pooled out-of-fold (OOF) Macro F1** is the pre-registered primary endpoint. The five held-out folds of one seed are concatenated into a single set of 49,025 predictions, and one confusion matrix and one Macro F1 are computed. Each beat counts once, so a class's F1 reflects all its beats in DS1. For example, the 412 F beats contribute to one F1 value, of which 372 come from patient 208.
- **Mean per-run held-out Macro F1** is used only in the overfitting analysis, where it is compared with the fitting-fold and inner-validation values of the same runs. Macro F1 is computed separately for each of the 25 runs of an arm (5 folds × 5 seeds), and the 25 values are averaged. Each fold has equal weight regardless of class composition. A fold with 2 F beats influences the F component as much as the fold with 372 F beats.

Because Macro F1 is not additive across folds, the two estimates differ (0.484 versus 0.514 for the baseline). Only the pooled OOF estimate is used for the comparison between arms and for the decision rule.

Two separate sources of uncertainty are reported and never combined:

1. **Seed variability.** Mean ± SD over the five seeds, with the patients and folds held fixed.
2. **Patient-sampling uncertainty.** A paired patient-level bootstrap:
   - the 21 DS1 patients are resampled with replacement (2,000 replicates, random seed 20261204);
   - in each replicate, the *same* resampled patients are used for both arms and all seeds, and pooled confusion matrices are rebuilt from per-patient confusion matrices;
   - the statistic is the seed-averaged difference Δ = Macro F1(patient-normalised) − Macro F1(baseline), summarised with a 95% percentile interval.

**Pre-registered decision rule.** The patient-normalised arm is declared better on DS1 only if:

- (a) the mean over seeds of Δ is greater than 0, **and**
- (b) the lower bound of the bootstrap 95% CI of Δ is greater than 0.

Otherwise the result is reported as "no evidence of improvement". S-class sensitivity and positive predictivity are reported descriptively, without significance tests.

**Limits of inference.** With 21 patients, and with the F and S classes each dominated by one patient, the bootstrap distribution is coarse. Percentile intervals from few clusters tend to be too narrow. The intervals should therefore be read as approximate indications of patient-level uncertainty, not exact coverage guarantees.

In addition, the bootstrap resamples the *evaluated* patients while the 50 trained models stay fixed. It does not capture the variability that would come from different patients being in the training sets. For both reasons, the bootstrap interval probably understates the total uncertainty of Δ.

**Exploratory analyses.** The following were not part of the pre-registered plan, were added after the results were available, and are labelled *exploratory* wherever they appear:

- the leave-one-patient-out influence analysis;
- the per-symbol and per-patient error analysis;
- the same-fold comparison of inner-validation and held-out performance;
- the learning-curve statistics.

They describe the data and generate hypotheses. They do not support confirmatory conclusions.

**Overfitting analysis.** For every run, Macro F1 is reported on the fitting folds, the inner-validation fold and the held-out fold, together with the selected epoch and the training curves.

## 6. Reproducibility and integrity controls

- SHA-256 checksums of the 54 V5a-R1 datasets, checkpoints, results and scripts were recorded before the experiment and verified unchanged afterwards. A full backup copy is stored in `backup_20261204_pre_cv`.
- The runner writes `metrics.json` last as the completion marker, skips completed runs, and renames rather than overwrites incomplete runs.
- The completion audit verified, for all 50 runs:
  - all files are present;
  - each run's identity matches its directory;
  - each held-out prediction set equals its fold's beats, with no duplicate `beat_uid`;
  - the three roles share no patients and together cover all 21 patients;
  - both arms use identical patients in every role;
  - all 50 checkpoints are byte-distinct.
