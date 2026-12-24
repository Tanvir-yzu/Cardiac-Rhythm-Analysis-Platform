**Goal:** Deliver a complete, runnable ECG annotation and abnormal rhythm identification research prototype that satisfies the graduation thesis requirements. Continue from the existing Django repository and MIT-BIH dataset; do not restart the AI research.

**Starting point (repository reviewed 24 December 2026):** Django data models and admin, preprocessing, XQRS detection, CNN and CNN–RR experiments are implemented. The homepage runs, but recording, annotation, inference and reporting routes are missing. [Repository](https://github.com/Tanvir-yzu/Cardiac-Rhythm-Analysis-Platform) · [MIT-BIH dataset](https://physionet.org/content/mitdb/1.0.0/)

> [!CALLOUT] 🎯
>
> **First milestone:** Import one real MIT-BIH recording, display its waveform, select a segment, save an annotation, and reload the saved annotation. Build this before improving the model.

# Implementation roadmap

## Phase 0 — Reproducible project setup (1–2 days)

- Restore MIT-BIH WFDB files in `data/raw/mitdb/` and verify that a sample recording loads with its sampling frequency, channels and reference annotations.

- Locate the existing trained model checkpoint on the development PC. Keep raw data, secrets and large weights out of Git; document download/setup locations and checksums.

- Add a pinned dependency file, safe example local settings, and reproducible installation/migration instructions. Use a separate development branch.

- **Done when:** A fresh checkout can be set up, migrations apply, and a real ECG record loads without manual code edits.

## Phase 1 — ECG recording management and waveform viewer (3–4 days)

- Build dataset and recording import/list/detail pages in `apps/datasets/` and `apps/recordings/`. Reuse existing `ECGDataset`, `ECGRecord`, and `ECGSegment` models.

- Implement a WFDB loader in `ai_engine/preprocessing/loader.py`; validate formats, lead names, sampling rate, sample count and file paths.

- Implement server endpoints for bounded ECG windows and an interactive Plotly.js or equivalent waveform viewer in `static/js/ecg-viewer.js`.

- Add zoom, pan, lead selection, time axis and reference beat markers. Differentiate reference annotations from user annotations visually.

- **Done when:** The user can import two MIT-BIH records, browse them, change the time window and see the correct waveform and reference markers.

## Phase 2 — Interactive annotation (3–4 days)

- Complete `apps/annotations/views.py`, URL routes, templates and `static/js/annotation.js`.

- Allow the user to select a start and end sample, label a segment or beat, save it, edit it, review it and delete it where authorized.

- Store record/segment IDs, sample indices, category, annotator, source (manual or reference), review status and timestamps using the existing data models.

- Check boundaries and invalid labels on the server. Preserve original MIT-BIH annotations rather than overwriting them.

- **Done when:** A labeled segment persists after a browser refresh; invalid boundaries are rejected; annotations can be exported as a sample CSV with record ID, sample/time range, label and provenance.

## Phase 3 — Basic abnormal rhythm identification (2–3 days)

- Implement shared R-peak and signal processing functions from the existing research scripts, including clear handling of missing/noisy data.

- Calculate RR intervals and estimated heart rate for selected windows in `ai_engine/rhythm/heart_rate.py` and `rr_analysis.py`.

- Add configurable, documented heart-rate threshold rules for tachycardia and bradycardia in `rhythm_detection.py`. Flag uncertain/insufficient-quality windows; do not interpret the output as clinical diagnosis.

- Validate the rule-based function on appropriately labeled ECG windows and compare R peaks and heart rate with expert/reference annotations. Document threshold choice, window length and exclusions.

- **Done when:** Selecting a recording segment returns an estimated heart rate, a rule-based rhythm label, and the reason or uncertainty for the label.

## Phase 4 — Integrate the existing CNN (3–4 days)

- Implement `ai_engine/classification/inference.py` and `predictor.py` using one frozen, documented trained checkpoint and its exact preprocessing, window size, label mapping and normalization.

- Connect `apps/detection/views.py` to the inference and rule-based rhythm modules. Store `ModelVersion`, `Prediction`, source record/segment, confidence and inference status.

- Display predicted beat labels separately from rhythm-level rules and manual/reference labels. Allow review and correction without replacing original predictions.

- Handle unavailable weights, invalid signals and low confidence gracefully; load only trusted checkpoints.

- **Done when:** A real imported ECG segment can run through the classifier, save a versioned prediction and display it alongside manual annotations.

## Phase 5 — Dashboard, outputs and final user flow (2–3 days)

- Add a dashboard linking recordings, annotations and detection results. Keep the current homepage only after removing misleading mock diagnostic claims and unfinished features.

- Display waveform markers, segment labels, estimated heart rate, detected abnormality, model version and research-use disclaimer.

- Export annotations and detection results to CSV; PDF reporting is optional. Include source recording, parameters and timestamps.

- **Done when:** A demonstrator can complete Import → Waveform → Select → Label → Save → Detect → Review → Export without using the terminal or admin interface.

## Phase 6 — Validation and thesis submission (3–5 days)

- Write unit tests for loaders, segment boundaries, class labels, R-peak/heart-rate calculation and prediction persistence. Add Django integration tests for the complete user workflow and invalid inputs.

- Validate with MIT-BIH. Report R-peak precision/recall/F1 separately from heartbeat-classification and rhythm-rule metrics. For rhythm rules, use independently labeled suitable windows or explain limits if reference labels do not support the rule.

- Preserve patient-grouped DS1/DS2 separation. Use DS1 for development and model selection, disclose existing DS2 evaluations, and do not repeatedly tune against DS2. Report class-specific precision/recall/F1 and confusion matrices rather than accuracy alone.

- Prepare a reproducible demo, sample manual annotation export, abnormal identification result export, screenshots of working features, and a clear README. Update thesis methodology, implementation, results and limitations accordingly.

- **Done when:** A fresh demonstration runs successfully and each project requirement has evidence (screen, sample file or test result).

# Suggested schedule

| Time | Main deliverable |
| - | - |
| Week 1 | Reproducible setup, real ECG import and waveform viewer |
| Week 2 | Annotation workflow and basic rhythm rules |
| Week 3 | CNN integration and end-to-end dashboard |
| Week 4 | Validation, bug fixes, thesis figures and final demo |

Timing is an estimate for one developer with the existing dataset and checkpoint available. Work may overlap, and the schedule should be adjusted to the actual thesis deadline.

# Minimum submission checklist

- Runnable Django prototype with a documented setup process.

- ECG waveform viewer and segment/category annotation with persistent storage.

- Rule-based abnormal rhythm identification and integrated classification output.

- Sample annotated ECG data export and detection test results.

- MIT-BIH validation, test suite, reproducibility instructions and known limitations.

- End-to-end demo showing actual outputs; no fabricated or mock diagnostic results.

# What to postpone

Do not add LSTM, PTB-XL, multilingual dashboards, cloud deployment or extra AI experiments until the core workflow is working. These are optional enhancements, not minimum deliverables. The existing research is sufficient as a starting point, but rare-class performance and clinical generalization remain limitations; label the prototype as research-only.

# Next action

Begin Phase 0 and Phase 1. Use the real MIT-BIH files from the development PC (or download from PhysioNet), confirm the environment and implement one complete recording detail page with a waveform. Then build manual annotations on top of that page.
