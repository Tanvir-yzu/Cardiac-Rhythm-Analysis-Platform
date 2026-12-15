# Final Thesis Writing Blueprint

**Thesis title:** *Design and Implementation of an ECG Data Annotation and Abnormal Identification System for Cardiac Rhythm Analysis*

*Prepared 2026-12-04 from an inspection of the project at `D:\ECG_Thesis`. This is a plan, not thesis text. Every statement about the implementation below refers to a file that was opened during the inspection. Anything that could not be verified is listed as **missing**. No DS2 data or DS2 metric was read, no model was trained or loaded, and no protected file was changed.*

---

## Part A — Evidence inventory

### A.1 What is implemented and can be described as implemented

| Component | Evidence (file) | Status |
|---|---|---|
| Django project, SQLite database, 6 apps registered | `config/settings.py` (INSTALLED_APPS, DATABASES), `config/urls.py` | Implemented |
| Data model: `ECGDataset`, `ECGRecord`, `ECGSegment`, `Annotation`, `ModelVersion`, `Prediction`, `Experiment` | `apps/datasets/models.py`, `apps/recordings/models.py`, `apps/annotations/models.py`, `apps/detection/models.py`, `apps/reports/models.py`; migrations `0001_initial.py` in 5 apps | Implemented. Includes constraints (unique record per dataset, positive sampling rate and channel count, segment end > start, segment within recording length), annotation provenance (`label_source`: original / manual / reviewed), review status (pending / approved / rejected) and model versioning |
| Django admin for all 7 models (list displays, filters, search, segment inline) | `apps/*/admin.py` | Implemented |
| Landing page | `templates/home.html` (static HTML, served at `/`) | Implemented as static page only (see A.3) |
| MIT-BIH loading, XQRS R-peak detection and evaluation on 48 records | `ai_engine/evaluation/compare_xqrs.py`, `compare_rpeaks.py`, `evaluate_all_records.py`; `research/tables/mitbih_xqrs_record_results.csv`, `mitbih_rpeak_summary.csv` | Implemented; results verified (A.4) |
| V5a-R1 dataset builder: paced-record exclusion, DS1/DS2, annotation-centred 360-sample MLII windows, median-filter baseline removal, 40 Hz low-pass filter, original symbol / record / patient / `beat_uid` metadata, RR features, training-only scaling | `ai_engine/training/build_v5a_r1_dataset.py`, `verify_v5a_r1_dataset.py`; `research/tables/v5a_r1/*` | Implemented and verified |
| 1D-CNN + RR fusion model | `ai_engine/classification/fusion.py` (`V5aFusionModel`) | Implemented |
| Training pipeline (seeds, AMP, early stopping, Macro F1 selection, per-class metrics) | `ai_engine/training/train_v5a_r1.py` | Implemented |
| DS1 nested CV, patient-normalised RR, multi-seed, bootstrap, review | `make_ds1_folds.py`, `build_rr_patient_normalized.py`, `run_v5a_r1_cv.py`, `summarize_v5a_r1_cv.py`, `ai_engine/evaluation/review_v5a_r1_cv.py`, `plot_v5a_r1_cv_per_class.py`, `protect_v5a_r1.py` | Implemented and verified (390 of 390 checks, 54 of 54 checksums) |
| Automated tests for the CV feature pipeline | `tests/test_rr_patient_normalized.py` (13 tests) | Implemented, passing |
| Verified research documents | `research/documentation/v5a_r1_cv_methodology.md`, `v5a_r1_cv_results_discussion.md`, `v5a_r1_cv_final_review.md` | Final (corrected 2026-12-04) |

### A.2 Partially implemented or earlier development work

| Component | Evidence | Note for the thesis |
|---|---|---|
| Earlier single-record preprocessing (Butterworth 0.5–40 Hz, `find_peaks`) | `ai_engine/preprocessing/process_record.py`; `research/figures/ecg_processing_100.png`, `rpeak_comparison_100.png` | Basis of the "custom detector" compared with XQRS |
| Earlier beat segmentation (XQRS-centred windows, 5 classes, label-driven split) | `ai_engine/preprocessing/segment_beats.py`; `research/tables/mitbih_beat_metadata.csv` | Superseded by V5a-R1. Its weaknesses were found in the V5a audit (see B.3) |
| Earlier models CNN v1–v4, V5a fusion | `train_cnn.py`, `train_cnn_v3.py`, `train_cnn_v4.py`, `train_v5a_fusion.py`; `research/tables/cnn_*`; `research/figures/cnn_*` | Evaluated on the earlier, flawed split. They can only be reported as development history (see B.3) |
| RR-interval and long-RR audits | `audit_long_rr.py`, `visualize_long_rr.py`, `audit_annotation_rr.py`, `audit_vfl_annotations.py`, `audit_record_207_waveforms.py`; `research/figures/long_rr_audit/` (92 images), `record_207_gap_*.png` | Supporting evidence for the RR validity rules (200–6000 ms, episode masking) |
| Draft text | `research/documentation/Thesis.text` (R-peak comparison; CNN v4 results) | R-peak paragraph verified. The CNN v4 paragraph needs reframing (B.3) |

### A.3 Not implemented — must not be described as working features

| Claimed or implied feature | Evidence that it is absent |
|---|---|
| Upload of ECG recordings through the web interface | All `apps/*/views.py` are empty stubs (3 lines); only `/` and `/admin/` are routed (`config/urls.py`) |
| ECG waveform viewer and manual annotation interface | `static/js/ecg-viewer.js` and `static/js/annotation.js` are **0 bytes**; template subfolders `templates/annotations/`, `detection/`, `recordings/`, `reports/`, `datasets/`, `dashboard/` contain no files |
| Automatic inference service (model → `Prediction` records) | `ai_engine/classification/inference.py`, `predictor.py` are **0 bytes**; table `detection_prediction` has 0 rows |
| LSTM / "CNN + LSTM ensemble" | `ai_engine/classification/lstm.py`, `ai_engine/training/train_lstm.py` are **0 bytes**. The landing page nevertheless advertises "CNN + LSTM ensemble" |
| Rhythm / HRV analysis (heart rate, rhythm detection, HRV) | `ai_engine/rhythm/*.py` all **0 bytes** |
| Diagnostic / exportable reports | No views or templates; `reports_experiment` has 0 rows |
| Generic modules `filters.py`, `loader.py`, `normalization.py`, `peaks.py`, `segmentation.py`, `metrics.py`, `evaluate.py`, `trainer.py` | All **0 bytes** (the working logic lives in the larger scripts listed in A.1 and A.2) |
| Django tests for apps, API, detection, preprocessing, annotations | `apps/*/tests.py` are stubs; `tests/test_annotations.py`, `test_api.py`, `test_detection.py`, `test_preprocessing.py` are **0 bytes** |
| Populated database | Read-only count: 1 user, and 0 rows in every ECG table |

The landing page (`templates/home.html`) shows a mock "Live Preview" with "Confidence 98.2%", "72 BPM", PR/QT intervals and "Sinus Rhythm". These are illustrative placeholders, not outputs of the system. The page also states: *"Research prototype … No trained-model results are reported yet."* Screenshots of this page must not be presented as system output (decision D2).

### A.4 Verified numerical evidence available for the thesis

| Result | Value | Source | Type |
|---|---|---|---|
| XQRS R-peak detection, 48 records, 100 ms tolerance | micro Se 99.17%, +P 99.28%, F1 99.22% (recomputed from per-record table during inspection) | `research/tables/mitbih_xqrs_record_results.csv` | R-peak detection metric |
| Custom detector, same protocol | micro Se 97.26%, +P 66.24%, F1 78.81% | `research/tables/mitbih_rpeak_summary.csv` | R-peak detection metric |
| V5a-R1 DS1 class counts | N 44,207; S 816; V 3,590; F 412 (sum 49,025) | `research/tables/v5a_r1_cv/fold_audit.csv` | Dataset description |
| DS1 nested CV, pooled out-of-fold Macro F1 (mean ± SD, 5 seeds) | baseline 0.484 ± 0.039; patient-normalised 0.495 ± 0.027 | `cv_summary_seed_variability.csv` | **Cross-validation** estimate |
| Paired patient bootstrap Δ Macro F1 | +0.011, 95% CI [−0.019, +0.041]; **no evidence of improvement on DS1** | `cv_paired_bootstrap.json` | Cross-validation inference |
| Per-class, per-fold, per-patient, overfitting, learning curves | see the verified documents | `research/tables/v5a_r1_cv/`, `research/tables/v5a_r1_cv_review/`, `research/figures/v5a_r1_cv/` | Cross-validation |

---

## Part B — Decisions required before writing

These change what the thesis can truthfully claim. Each needs the student's (and possibly the supervisor's) decision.

**D1. Scope of the "system".** The title promises an annotation system and an abnormal-identification system. Currently only the data model, the admin and the offline AI research pipeline exist. Options:

- (a) Implement a minimal working workflow before writing Chapter 4: record import, waveform view, annotation create/review, batch inference that writes `Prediction` rows. Then document and test it.
- (b) Keep the code as is and describe the system honestly as a *designed* platform with an implemented data layer and admin-based annotation management, plus a verified offline identification pipeline. The web workflow, LSTM, rhythm/HRV analysis and reports go under future work.
- (c) Ask the supervisor whether the title or scope should be adjusted.

The current code supports only (b). Under no option may a feature be described as working unless the code exists and has been demonstrated.

**D2. Landing page.** `home.html` advertises features that do not exist (CNN + LSTM ensemble, upload, reports, HRV) and shows mock values. Before any screenshot is used, either revise the page or label the screenshot "conceptual interface mock-up (not functional)".

**D3. DS2 final evaluation.** V5a-R1 (seed 42, clean and standard variants) was evaluated once on DS2 before the CV phase. Those results exist in `model_artifacts/v5a_r1/*/metrics.json`; they were **not** read for this blueprint. Chapter 5 needs a separately approved, pre-specified DS2 phase that states:
- which model(s) are evaluated and how many seeds;
- that both RR variants are reported regardless of score;
- that the earlier single DS2 look is disclosed.

Until then, Chapter 5 contains only DS1 cross-validation results and R-peak results.

**D4. Earlier experiments (CNN v1–v4, V5a).** Their test-set results came from a split that included the paced records (102, 104, 107, 217). It also used XQRS-centred windows that dropped 956 beats (599 V), a manually adjusted split, and a 5-class Q evaluation dominated by one paced record. The draft `Thesis.text` also chooses "CNN Version 2 … best-performing … based on the current test results", which is model selection on a test set. Recommendation: present these runs only as *development history* that motivated the V5a-R1 audit, in a short section or appendix, explicitly marked as not comparable and not valid performance estimates. Do not rank models by them.

**D5. R-peak evaluation scope.** The XQRS-versus-custom comparison used all 48 records, including DS2 records and paced records. This is a separate task (detection, not classification), and V5a-R1 classification uses reference annotation positions rather than XQRS. It should still be stated that XQRS was chosen after looking at results on all 48 records.

---

## Part C — Chapter blueprints

Notation: **Evidence** = existing files; **Produce** = figures, tables or screenshots still to make; **Missing** = information to collect.

### Chapter 1 — Introduction

| Section | Content and required explanations | Evidence | Produce | Missing |
|---|---|---|---|---|
| 1.1 Background | Cardiac arrhythmias; ECG as the primary diagnostic signal; the workload of manual beat annotation in long recordings; the motivation for computer-assisted annotation and abnormal-beat identification | — | Optional: labelled ECG beat figure (`research/figures/aami_ecg_waveforms.png` exists) | Epidemiological statistics with citations (to be sourced) |
| 1.2 Problem statement | (i) Annotation needs structured storage, provenance and review; (ii) automatic beat classification must generalise to *unseen patients* (inter-patient), which is much harder than intra-patient evaluation; (iii) class imbalance (S, F rare) | V5a audit findings (B.3 / D4); verified CV documents | — | — |
| 1.3 Objectives | Must match what is delivered (decision D1). Candidate objectives: (1) design a relational data model for ECG datasets, records, segments, annotations, model versions and predictions; (2) build a reproducible, leakage-controlled MIT-BIH beat-classification pipeline following AAMI EC57 and the inter-patient protocol; (3) evaluate a CNN + RR fusion model and a patient-normalised RR variant with patient-grouped CV | `apps/*/models.py`; `build_v5a_r1_dataset.py`; CV scripts | — | Final objective list after D1 |
| 1.4 Research questions / hypothesis | RQ: does normalising RR features to a causal, patient-specific baseline improve inter-patient classification on DS1? Pre-registered decision rule. Answer: no evidence of improvement on DS1 | `experiment_config.json` | — | — |
| 1.5 Contributions | Only verified contributions (Part E list) | Part A | — | — |
| 1.6 Scope and limitations | Research prototype; MIT-BIH only; 4 AAMI classes; DS2 pending; no clinical validation | — | — | — |
| 1.7 Thesis organisation | One paragraph per chapter | — | — | — |

### Chapter 2 — Literature Review

| Section | Content and required explanations | Suggested references (Part F) | Missing |
|---|---|---|---|
| 2.1 ECG physiology and beat types | P-QRS-T, conduction, beat categories (normal, bundle-branch block, atrial/ventricular premature, fusion, paced) | [Clifford 2006] | Physiology textbook reference |
| 2.2 ECG databases and annotation standards | MIT-BIH (48 records, 47 subjects, 360 Hz, two leads, expert annotations); PhysioNet; WFDB format; AAMI EC57 class mapping | [Moody 2001], [Goldberger 2000], [AAMI EC57] | Exact EC57 edition used |
| 2.3 ECG annotation tools and data management | Role of annotation provenance and review; existing annotation software | — | **No verified references yet**; must be searched (Part F gap) |
| 2.4 Preprocessing and QRS detection | Filtering, baseline wander, Pan–Tompkins, XQRS (WFDB) | [Pan 1985], [WFDB] | XQRS algorithm reference as documented by the WFDB package |
| 2.5 Feature-based heartbeat classification | Morphology + RR features; linear discriminants; inter-patient protocol DS1/DS2; normalised RR intervals | [de Chazal 2004], [Llamedo 2011], [Lin 2014], [Mondéjar-Guerra 2019] | — |
| 2.6 Deep learning for ECG | 1D CNNs, patient-specific vs inter-patient evaluation, large-scale DL | [Kiranyaz 2016], [Acharya 2017], [Hannun 2019] | — |
| 2.7 Evaluation pitfalls | Intra- vs inter-patient leakage; accuracy under imbalance; Macro F1; selection bias; small-sample CV error bars; cluster bootstrap | [Luz 2016], [Sokolova 2009], [Cawley 2010], [Varoquaux 2018], [Efron 1993], [Field 2007] | — |
| 2.8 Research gap | Reproducible, leakage-audited inter-patient evaluation integrated with an annotation data model; honest reporting of null results | — | — |

### Chapter 3 — System Analysis and Methodology

| Section | Content and required explanations | Evidence | Produce | Missing |
|---|---|---|---|---|
| 3.1 Requirements analysis | Functional requirements (dataset, record and segment management; annotation with provenance and review; model versioning; prediction storage; experiment tracking). Non-functional requirements (reproducibility, patient-level leakage prevention, pseudonymisation via `patient_code`) | `apps/*/models.py` comments and fields | Requirements table; use-case diagram (only for implemented or explicitly planned use cases) | Stakeholder or user requirements, if any were gathered |
| 3.2 Dataset | MIT-BIH; record and patient structure; 201/202 same subject; lead MLII (114 stored in the second channel); AAMI mapping table | `build_v5a_r1_dataset.py` (constants), `research/tables/v5a_r1/*_symbol_distribution.csv`, `*_class_distribution.csv` | Table: symbol → AAMI class with counts | — |
| 3.3 Data audit of the earlier pipeline | Why V5a-R1 was needed: missing `original_symbol` in NPZ; XQRS-centred loss of 956 beats (599 V); Q class from one paced record per split; manual 102↔203 split change | `research/tables/mitbih_beat_metadata.csv`, `mitbih_beat_metadata_before_q_fix.csv`, `ai_engine/evaluation/fix_patient_split.py` | Table of audit findings | **A written audit document does not exist**; findings are spread across files and must be written up from these sources |
| 3.4 Evaluation protocol | Paced-record exclusion before splitting; DS1/DS2 (de Chazal); clean vs standard variant; DS2 protection | `build_v5a_r1_dataset.py`; `research/tables/v5a_r1/clean_dataset_audit.json` | Diagram: 48 → 44 → DS1 (22 → 21 clean) / DS2 (22) | — |
| 3.5 Preprocessing and beat extraction | MLII; 200/600 ms median baseline; 40 Hz zero-phase low-pass; ±180-sample windows at the annotation; boundary exclusion | `build_v5a_r1_dataset.py`, `verify_v5a_r1_dataset.py` | Figure: raw vs filtered beat, generated from a DS1 record (record 100 belongs to DS2, so the existing `ecg_processing_100.png` should not be reused for this purpose) | — |
| 3.6 RR features | 5 baseline features; validity rules (200–6000 ms, episode masking); training-only imputation and scaling | `build_annotation_rr_features_v2.py`; methodology doc §3 | Table of feature definitions | — |
| 3.7 Patient-normalised RR | Causal 300 s paired-average median baseline; latency (next R peak); unseen-patient behaviour; causality and label-independence tests | `build_rr_patient_normalized.py`; `tests/test_rr_patient_normalized.py`; methodology doc §3 | Timeline diagram of baseline window and decision latency | Reference for the 300 s short-term window [Task Force 1996] |
| 3.8 Model | `V5aFusionModel`: 4 conv blocks (kernel 7 then 3, BatchNorm, ReLU, max-pool), adaptive average pooling, 128-d embedding; RR MLP 5→64→32; fusion 160→128→4 | `ai_engine/classification/fusion.py` | Architecture diagram; parameter count (computable by instantiating the class without weights, at writing time) | Parameter count |
| 3.9 Training | AdamW, LR 5e-4, WD 5e-4, batch 128, ≤ 80 epochs, patience 15, sqrt inverse-frequency weights, ReduceLROnPlateau, AMP, gradient clipping | `train_v5a_r1.py`; `experiment_config.json` | Hyperparameter table | — |
| 3.10 Experimental design | Nested patient-grouped 5-fold CV; ~60% of DS1 used for fitting; seeds 0–4; pre-registered decision rule; two aggregation methods; seed variability vs patient bootstrap; exploratory analyses labelled | methodology doc §2, §5; `experiment_config.json`; `rotation_audit.csv` | Fold and rotation diagram; fold composition table | — |
| 3.11 Metrics | Se, +P, Sp, F1 per class; Macro F1; accuracy; R-peak Se / +P with 100 ms tolerance — **kept strictly separate** from classification metrics | `train_v5a_r1.py` (`metrics`), `compare_xqrs.py` | Metric definition table | — |
| 3.12 Integrity controls | Checksums, backups, `beat_uid` alignment, completion audit, independent review | `protect_v5a_r1.py`, `review_v5a_r1_cv.py`, final review doc §12 | — | — |

### Chapter 4 — System Design and Implementation

**Content depends on decision D1.** Rows marked † can be written from existing code; rows marked ‡ require implementation first or must move to future work.

| Section | Content and required explanations | Evidence | Produce | Missing |
|---|---|---|---|---|
| 4.1 Architecture overview † | Django web layer + SQLite + offline `ai_engine` pipeline + file artefacts (`data/`, `model_artifacts/`, `research/`) | `config/`, `apps/`, `ai_engine/` | Layered architecture diagram distinguishing implemented from planned components | — |
| 4.2 Technology stack † | Python 3.12.7, Django 6.1.4, PyTorch 2.14.1 (CUDA 13.2 build), NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.9.1, WFDB 5.16.0, Matplotlib 3.11.2; RTX 4050 Laptop GPU (6 GB) | Versions read from the virtual environment during inspection | Stack table | **No `requirements.txt` / lock file** (create one); CPU / RAM / OS build details |
| 4.3 Database design † | 7 models, relationships (Dataset 1–N Record 1–N Segment 1–N Annotation / Prediction; ModelVersion 1–N Prediction / Experiment); constraints; `patient_code` pseudonymisation; annotation provenance and review states | `apps/*/models.py`, migrations | **ER diagram**; table of fields and constraints | — |
| 4.4 Administration interface † | Django admin configuration per model (list display, filters, search, segment inline) | `apps/*/admin.py` | Screenshots of the admin list and edit pages (need sample data entered first) | Sample data (database is currently empty) |
| 4.5 Data pipeline implementation † | Module walk-through: dataset builder, verifier, folds, feature builder, CV runner, summariser, review; `beat_uid` design; refusal to overwrite | `ai_engine/training/*.py`, `ai_engine/evaluation/*.py` | Pipeline flow diagram; table of scripts with inputs and outputs | — |
| 4.6 Model implementation † | `fusion.py`, training loop, checkpointing | `fusion.py`, `train_v5a_r1.py`, `run_v5a_r1_cv.py` | Code excerpts (short) | — |
| 4.7 Annotation workflow ‡ | Upload/import, waveform view, beat labelling, review/approval | **Not implemented** (A.3) | — | Implementation (if D1-a) or move to future work |
| 4.8 Abnormal-beat identification service ‡ | Loading a `ModelVersion`, segmenting a record, writing `Prediction` rows with confidence and inference time | **Not implemented** (`inference.py`, `predictor.py` empty) | — | Implementation, or describe only the offline pipeline |
| 4.9 Reports / rhythm analysis ‡ | Report generation, HRV | **Not implemented** | — | Future work |
| 4.10 Testing † | 13 unit tests (causality, label independence, alignment, folds, fold-wise fitting); dataset verifier; 390-check review; checksum protection | `tests/test_rr_patient_normalized.py`, `verify_v5a_r1_dataset.py`, `review_v5a_r1_cv.py` | Test summary table | **No tests for the Django apps** |

### Chapter 5 — Experimental Setup and Results

Results must be presented in **separate, labelled sections**. Cross-validation numbers must never be called test performance.

| Section | Content | Evidence | Produce | Missing |
|---|---|---|---|---|
| 5.1 Experimental environment | Hardware, software, seeds, run time per CV run (~1.5–2.5 min) | `model_artifacts/v5a_r1_cv/*/metrics.json` (`minutes`, `environment`) | Environment table | CPU, RAM, OS build |
| 5.2 R-peak detection results (**detection metric**) | XQRS vs custom detector, 48 records, 100 ms tolerance; per-record outliers | `mitbih_xqrs_record_results.csv`, `mitbih_rpeak_summary.csv`, `research/figures/rpeak_comparison_100.png`, `Thesis.text` | Comparison table; per-record bar or dot chart | Statement on scope (D5) |
| 5.3 Development history (optional, D4) | Brief, caveated account of CNN v1–v4 / V5a and why the V5a-R1 audit replaced them | `research/tables/cnn_*`, `Thesis.text` | — | Decision D4 |
| 5.4 Dataset statistics | V5a-R1 clean DS1 composition; fold and rotation composition; rare-class concentration (208: 90.3% of F; 209: 46.9% of S) | `fold_audit.csv`, `rotation_audit.csv`, `ds1_folds.csv` | Tables | — |
| 5.5 DS1 CV — primary result (**cross-validation**) | Pooled OOF Macro F1 and accuracy, mean ± SD over seeds; per-seed paired deltas; bootstrap CI; decision rule outcome = **no evidence of improvement on DS1** | `cv_summary_seed_variability.csv`, `cv_paired_seed_deltas.csv`, `cv_paired_bootstrap.json`; figures `paired_seed_comparison.png`, `bootstrap_delta_macro_f1.png` | — | — |
| 5.6 Per-class results (**cross-validation**) | Se / +P / F1 per class; confusion matrices; Δ composition (S +0.129, F −0.071, N −0.006, V −0.008) | `cv_per_class_metrics.csv`, `cv_confusion_matrices.csv`; figures `per_class_metrics.png`, `confusion_matrices_pooled_oof.png` | — | — |
| 5.7 Per-fold and per-patient variation (**cross-validation**) | Folds 0.27–0.67; fold 3 worst | `cv_fold_level.csv`, `cv_per_patient.csv`, `per_fold_heldout_macro_f1.png` | — | — |
| 5.8 Training vs validation / overfitting | Fitting 0.94 → inner validation 0.60 → held-out 0.51–0.52 (per-run means, labelled as such); learning curves | `cv_overfitting_summary.csv`; figures `overfitting_gap.png`, `learning_curves_*.png` | — | — |
| 5.9 Exploratory analyses (labelled exploratory) | Patient influence; error analysis by symbol (207 L→V, 203 N→V, 114); same-fold selection comparison | `cv_exploratory_patient_influence.csv`, `research/tables/v5a_r1_cv_review/*` | — | — |
| 5.10 Final DS2 test results (**independent test**) | **Placeholder: only after the approved DS2 phase (D3).** Must include disclosure of the earlier single DS2 look | — | — | DS2 phase |

### Chapter 6 — Discussion, Limitations and Conclusion

| Section | Content | Evidence |
|---|---|---|
| 6.1 Interpretation of the main result | Null result; seed SD (0.045) larger than Δ; CI compatible with small harm or a modest gain; not evidence of equivalence | results doc §3.1 |
| 6.2 Class-level findings | S gain concentrated in patients 209 and 223; F loss tied to one patient; descriptive only | results doc §2.3, §2.6 |
| 6.3 Generalisation and overfitting | Patient heterogeneity; morphology-related errors; selection optimism; hypotheses kept as hypotheses | results doc §2.5, §3.2 |
| 6.4 Comparison with literature | Qualitative only. DS1 CV numbers are not comparable with published DS2 test results; any comparison must state this | — |
| 6.5 System-level discussion | What the data model supports (provenance, review, versioning); what is missing (D1) | Part A |
| 6.6 Limitations | All limitations from the verified documents: 60% fitting share; 21 patients; bootstrap conditional on fixed models; Macro F1 hides opposing class effects; AAMI N heterogeneity; reference annotations used; next-R-peak latency; idea proposed after a DS2 look; reproducibility not empirically tested; exploratory analyses. Plus system limitations: unimplemented UI/inference/reports, no Django tests, SQLite, no clinical validation | methodology doc; results doc §3.3; final review §9, §12 |
| 6.7 Future work | DS2 final evaluation (pre-specified); grouped CV for model selection; morphology-branch regularisation or augmentation (hypothesis); implementing the annotation UI and inference service; LSTM / rhythm analysis if pursued; other databases (e.g. INCART) | — |
| 6.8 Conclusion | Contributions restated without overstatement; the pre-registered conclusion verbatim in substance: **no evidence of improvement on DS1** | — |

---

## Part D — Figures, tables and screenshots

### D.1 Already available (verified)

`research/figures/v5a_r1_cv/`:
- `confusion_matrices_pooled_oof.png`
- `per_class_metrics.png` (corrected version)
- `paired_seed_comparison.png`
- `per_fold_heldout_macro_f1.png`
- `overfitting_gap.png`
- `bootstrap_delta_macro_f1.png`
- `learning_curves_inner_val_macro_f1.png`, `learning_curves_fit_loss.png`, `learning_curves_inner_val_loss.png`

`research/figures/`:
- `aami_ecg_waveforms.png`, `mitbih_record_100.png`, `ecg_processing_100.png`, `rpeak_comparison_100.png`, `record_207_gap_*.png`, `long_rr_audit/`
- earlier `cnn_*` figures: development history only (D4)

### D.2 To produce

| Item | Chapter | Source |
|---|---|---|
| System architecture diagram (implemented vs planned clearly marked) | 4.1 | Part A |
| ER diagram of the 7 Django models | 4.3 | `apps/*/models.py` |
| Use-case diagram | 3.1 | Requirements after D1 |
| Data-pipeline flow (48 → 44 records → DS1/DS2 → folds) | 3.4, 4.5 | builder and fold scripts |
| Nested CV rotation diagram | 3.10 | `rotation_audit.csv` |
| Model architecture diagram + parameter count | 3.8 | `fusion.py` |
| Patient-baseline timeline / latency diagram | 3.7 | methodology doc §3 |
| Filtering example on a DS1 record | 3.5 | builder functions, DS1 record only |
| Admin screenshots (after sample data is entered) | 4.4 | Django admin |
| AAMI mapping table, feature table, hyperparameter table, metric definition table, environment table | 3, 4, 5 | existing code and config |

---

## Part E — Contributions that the evidence supports

1. A relational data model for ECG datasets, records, segments, annotations (with provenance and review status), model versions, predictions and experiments, with integrity constraints and an admin interface.
2. An audit of an earlier MIT-BIH pipeline that identified concrete validity problems, and a rebuilt dataset (V5a-R1) that follows the AAMI / inter-patient protocol, with full per-beat provenance (`original_symbol`, `beat_uid`) and independent verification.
3. A causal, label-free, patient-normalised RR feature with automated causality and label-independence tests.
4. A pre-registered, patient-grouped, nested, multi-seed CV comparison with a paired patient-level bootstrap, honestly reported as a null result, plus an independent 390-check verification and checksum-based protection of reference artefacts.

The following are **not** supported as contributions at present: a working annotation interface, an automatic identification service, a CNN+LSTM model, rhythm/HRV analysis, report generation, and any DS2 test performance.

---

## Part F — Suggested references

*All entries are well-known publications, but every bibliographic detail (volume, pages, year, edition) must be checked against the original before citing. No reference has been added for a claim that it does not support.*

| Key | Reference | Used for |
|---|---|---|
| Moody 2001 | Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Eng Med Biol Mag*. 2001;20(3):45–50. | Dataset |
| Goldberger 2000 | Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*. 2000;101(23):e215–e220. | Data source |
| AAMI EC57 | ANSI/AAMI EC57: Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms (edition to confirm). | Class mapping, reporting |
| de Chazal 2004 | de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Trans Biomed Eng*. 2004;51(7):1196–1206. | DS1/DS2 protocol, paced exclusion, median-filter baseline |
| Pan 1985 | Pan J, Tompkins WJ. A real-time QRS detection algorithm. *IEEE Trans Biomed Eng*. 1985;32(3):230–236. | QRS detection background |
| WFDB | WFDB Software Package for Python (PhysioNet; cite version 5.16.0 per PhysioNet citation guidance). | Data loading, XQRS |
| Llamedo 2011 | Llamedo M, Martínez JP. Heartbeat classification using feature selection driven by database generalization criteria. *IEEE Trans Biomed Eng*. 2011;58(3):616–625. | Inter-patient generalisation |
| Lin 2014 | Lin CC, Yang CM. Heartbeat classification using normalized RR intervals and morphological features. *Math Probl Eng*. 2014. | Normalised RR (related work) |
| Mondéjar-Guerra 2019 | Mondéjar-Guerra V, et al. Heartbeat classification fusing temporal and morphological information of ECGs via ensemble of classifiers. *Biomed Signal Process Control*. 2019;47:41–48. | RR + morphology fusion |
| Kiranyaz 2016 | Kiranyaz S, Ince T, Gabbouj M. Real-time patient-specific ECG classification by 1-D convolutional neural networks. *IEEE Trans Biomed Eng*. 2016;63(3):664–675. | 1D CNN |
| Acharya 2017 | Acharya UR, et al. A deep convolutional neural network model to classify heartbeats. *Comput Biol Med*. 2017;89:389–396. | DL example (contrast: evaluation protocol) |
| Hannun 2019 | Hannun AY, et al. Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network. *Nat Med*. 2019;25:65–69. | Large-scale DL |
| Luz 2016 | Luz EJS, Schwartz WR, Cámara-Chávez G, Menotti D. ECG-based heartbeat classification for arrhythmia detection: a survey. *Comput Methods Programs Biomed*. 2016;127:144–164. | Survey; inter- vs intra-patient |
| Clifford 2006 | Clifford GD, Azuaje F, McSharry PE (eds). *Advanced Methods and Tools for ECG Data Analysis*. Artech House; 2006. | ECG background, preprocessing |
| Task Force 1996 | Task Force of the ESC and NASPE. Heart rate variability: standards of measurement, physiological interpretation and clinical use. *Circulation*. 1996;93(5):1043–1065. | 5-minute short-term window |
| Sokolova 2009 | Sokolova M, Lapalme G. A systematic analysis of performance measures for classification tasks. *Inf Process Manag*. 2009;45(4):427–437. | Macro F1, metrics |
| Cawley 2010 | Cawley GC, Talbot NLC. On over-fitting in model selection and subsequent selection bias in performance evaluation. *J Mach Learn Res*. 2010;11:2079–2107. | Selection optimism, nested CV |
| Varoquaux 2018 | Varoquaux G. Cross-validation failure: small sample sizes lead to large error bars. *NeuroImage*. 2018;180:68–77. | Small-sample CV uncertainty |
| Efron 1993 | Efron B, Tibshirani RJ. *An Introduction to the Bootstrap*. Chapman & Hall; 1993. | Bootstrap |
| Field 2007 | Field CA, Welsh AH. Bootstrapping clustered data. *J R Stat Soc B*. 2007;69(3):369–390. | Cluster (patient) bootstrap |
| Paszke 2019 | Paszke A, et al. PyTorch: an imperative style, high-performance deep learning library. *NeurIPS*. 2019. | Software |
| Pedregosa 2011 | Pedregosa F, et al. Scikit-learn: machine learning in Python. *J Mach Learn Res*. 2011;12:2825–2830. | Software |
| Loshchilov 2019 | Loshchilov I, Hutter F. Decoupled weight decay regularization. *ICLR*. 2019. | AdamW |
| Ioffe 2015 | Ioffe S, Szegedy C. Batch normalization. *ICML*. 2015. | BatchNorm |

**Reference gaps:**
- ECG annotation tools and annotation-provenance literature (Chapter 2.3);
- epidemiology of arrhythmias (Chapter 1.1);
- the Django documentation citation format required by the university;
- the PhysioNet licence terms for MIT-BIH (ethics statement).

---

## Part G — Missing information checklist

| # | Item | Needed for | Who / how |
|---|---|---|---|
| 1 | Decision D1 (system scope / title) | Ch. 1, 3, 4, 6 | Student + supervisor |
| 2 | Decision D2 (landing page) | Ch. 4 screenshots | Student |
| 3 | Decision D3 (DS2 phase) | Ch. 5.10, 6 | Student approval |
| 4 | Decision D4 (earlier experiments) | Ch. 5.3 | Student + supervisor |
| 5 | `requirements.txt` / environment lock file | Ch. 4.2, reproducibility | Generate from `myenv` |
| 6 | CPU, RAM, OS build | Ch. 4.2, 5.1 | Student |
| 7 | Written V5a audit report (consolidated) | Ch. 3.3 | Can be compiled from existing tables |
| 8 | Model parameter count | Ch. 3.8 | Compute from `fusion.py` (untrained instantiation) |
| 9 | Sample data in the database for admin screenshots | Ch. 4.4 | Student (or an import script) |
| 10 | Django app tests | Ch. 4.10 | Not present; write or declare as limitation |
| 11 | University thesis template, citation style, word limits, language requirements | All | Student |
| 12 | Ethics / data-use statement (public de-identified data, PhysioNet licence) | Ch. 3.2 | Student, verify licence |
| 13 | Abstract and keywords | Front matter | After results are final |
| 14 | Supervisor's expectations on DS2 reporting and on null results | Ch. 5–6 | Supervisor |

---

## Part H — Suggested writing order

1. Resolve D1–D4 with the supervisor.
2. Chapter 3 (methodology), mostly from the verified methodology document.
3. Chapter 5 sections 5.1–5.9 (DS1 CV and R-peak results), from the verified tables and figures.
4. Chapter 4, limited to what exists (or after implementing D1-a).
5. Chapter 2.
6. Chapter 6, then Chapter 1.
7. Abstract last.
8. Section 5.10 and the final conclusion wording only after an approved DS2 phase (if one takes place).
