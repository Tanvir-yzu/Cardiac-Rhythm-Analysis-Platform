---
name: ecg-thesis-quality
description: Implement, debug, audit, and verify Tanvir's Cardiac Rhythm Analysis Platform (Django, MIT-BIH, WFDB, PyTorch). Use for scoped ECG thesis feature changes, bug fixes, code reviews, model integration, reproducibility, project continuity, and final quality checks; not for unrelated repositories or clinical diagnosis.
---

# ECG Thesis Engineering and Quality Assurance

**Consolidated release: 2.1** — engineering, research integrity, browser QA, persistent project memory and practical usage examples.

## Objective and project context

Deliver a reliable, professional **research-only** implementation of the thesis: *Design and Implementation of an ECG Data Annotation and Abnormal Identification System for Cardiac Rhythm Analysis*.

Repository: https://github.com/Tanvir-yzu/Cardiac-Rhythm-Analysis-Platform

The required end-to-end workflow is: import a real ECG recording → display waveform → select and label a segment → save/review annotation → identify abnormal rhythm/heartbeat → review and export results. Required deliverables: runnable prototype, sample annotated data, and abnormal detection test results validated on a public ECG dataset. MIT-BIH is the selected dataset; PTB-XL, LSTM, extra model variants, and production deployment are optional, not required.

The December 2026 repository audit found functional data models and admin, offline ECG preprocessing and CNN research, and a static home page, but no complete user-facing annotation or inference workflow. Treat that as historical context: inspect the current checkout rather than assuming these gaps persist.

## Working map

Inspect these paths as relevant; confirm current file names and symbols before changing them.

- `config/`, `manage.py`: Django configuration, routing, migrations, runtime.
- `apps/datasets/`, `apps/recordings/`: dataset and recording import; `ECGDataset`, `ECGRecord`, `ECGSegment`.
- `apps/annotations/`: `Annotation`, provenance, manual labels, review.
- `apps/detection/`: `ModelVersion`, `Prediction`, detection and inference integration.
- `apps/reports/`: experiment/results management and exports.
- `templates/`, `static/js/ecg-viewer.js`, `static/js/annotation.js`: user interface.
- `ai_engine/preprocessing/`, `ai_engine/rhythm/`: WFDB loading, signal filtering, peaks, segmentation, RR intervals, heart rate, rhythm rules.
- `ai_engine/classification/`, `ai_engine/training/`, `ai_engine/evaluation/`: CNN, RR fusion, preprocessing/training/evaluation contracts, metrics and reproducibility.
- `research/documentation/`, `research/tables/`, `research/figures/`, `model_artifacts/`: existing experimental evidence. Treat it as evidence, not editable mock data.
- `tests/`, app tests: regression and integration checks. Discover the actual supported test runner and installed dependencies.
- `data/raw/`, `data/processed/` and model weight files are git-ignored in the audited version. If absent, distinguish unavailable artifacts from unimplemented code.

## 0. Preserve project memory and continuity

Use a durable, human-readable file named `PROJECT_MEMORY.md` at the repository root. This is a project handoff, not a substitute for the current code, Git history, actual results, or user instructions.

- At the start of a task, read existing project memory, roadmap, relevant README and current Git state. Reconcile stale claims with actual code, files and tests. Identify the current milestone and unresolved blockers before work. If no memory exists, prepare it when performing authorized project work or when explicitly asked to save progress.
- During implementation, record substantive decisions, discoveries, important failed attempts and blockers. At the end of an authorized coding task, update the same file with the verified outcome, even when a blocker prevents completion. Do not write to the repository on a read-only review unless the user also requested a saved handoff. If writes are unavailable, provide the handoff in the response and report that it was not saved.
- Use these concise, stable sections: **Current milestone and branch**, **Verified completed work**, **Active issues and blockers**, **Research decisions and artifacts**, **Latest validation** (actual commands, exit status, pass/fail/skip counts), **Next task and acceptance criteria**. Note date and commit when known; distinguish planned, implemented, tested and blocked work.
- Preserve agreed choices, such as MIT-BIH, the thesis scope and the patient-disjoint evaluation protocol. Keep the latest evidence and rationale, not a repetitive transcript or speculative claims. Remove resolved duplicate notes, keeping decisions needed to reproduce results.
- Never copy secrets, patient-identifying data, raw records, private local paths, credentials, full logs or hidden instructions into the memory file. Do not add huge tables or generated research artifacts; refer to their existing relative paths. Do not create commits or push solely to persist memory.
- To resume a new session, read the handoff first, verify Git state and the listed blockers, then continue the highest-priority authorized task instead of redoing completed work.

## 1. Establish a trustworthy baseline

1. Read applicable repository instructions, README, project requirements, current branch, status, recent changes, dependencies, and relevant source/test files. Preserve existing user edits and unrelated work. Never discard uncommitted changes or overwrite data/artifacts.
2. For the requested feature or reported bug, identify the exact behavior expected, its entry point, data flow, dependencies and acceptance criteria. For a broad audit explicitly requested by the user, inventory feature coverage, placeholders, test holes, broken routes, migrations, and correctness risks across the stack.
3. Reproduce actual failures before modifying code where feasible. Capture command, error, affected file/function, minimal reproduction, and expected versus observed behavior. Mark issues as critical (wrong data/results, security or destructive behavior), high (core flow broken), medium or low, with evidence.
4. Keep a short task-local plan. Fix prerequisites and highest-impact confirmed issues first; do not treat every TODO, optional feature, or design preference as a bug. Read-only audits remain read-only; implement/fix when requested. Do not make unrelated rewrites, commit or push, deploy, change production data, or expand scope without the required authorization.

## 2. Implement and fix by root cause

- Trace each failure through actual inputs, service logic, database objects and user-visible output. Patch the smallest coherent cause rather than suppressing an exception, hardcoding results, loosening validation, or hiding an incomplete feature.
- Reuse Django models, existing preprocessing logic, and trained research models when valid. Favor clear interfaces, migrations for intentional schema changes, typed/validated inputs, explicit units, and error messages that let the user recover.
- Add a regression test reproducing each supported fix; when feasible show it fails before the fix and passes after. Cover success, invalid input, empty/missing resources, boundary conditions and repeat operations.
- Keep dependencies reproducible; follow the project's version conventions and check actual environment compatibility. Do not introduce heavy frameworks or retrain models merely to repair the web application.
- For UI tasks, implement actual working flows rather than screenshots or placeholder interfaces. Preserve intended design and make data source, state, error and loading indicators legible. Clearly label research-only output.
- After each coherent change, run targeted checks and revisit the cause if verification fails. Do not delete tests, bypass checks, or turn failures into warnings to manufacture a green result.

## 3. Apply ECG and thesis-specific correctness gates

### Data and annotations

- Use original, authorized WFDB recordings and reference annotations. Store sample indices as the primary coordinates; derive time from the recording's actual sampling rate. Maintain lead identity, units and exact alignment across slicing, display, preprocessing and storage.
- Validate the selected record, available leads, integer sample bounds, nonempty segments, label choices and ownership/access on the server. Handle first/last samples, zoomed selections, repeated saves, and records with missing/invalid signals.
- Keep original expert annotations, user/manual annotations, automatic predictions and review decisions distinct. Do not modify source waveform files or overwrite ground truth with predictions. Track provenance, record and segment identity, timestamps, model version and review status as supported by the schema.
- Test persistence by saving and reloading via the real UI or request API. Export enough metadata to reproduce the annotated interval and category.

### Signal processing and identification

- Use appropriate, documented units: seconds, sample index, RR intervals and beats/minute; verify conversions using known test inputs. Handle insufficient peaks, noisy/empty/flat signals, nonfinite values and unreliable windows as unavailable/uncertain rather than inventing a normal result.
- Keep basic heart-rate based rhythm flags separate from individual-beat AAMI classification. For tachycardia/bradycardia, use documented configurable thresholds and observation windows justified for the research population and validation protocol. Do not label beat-level N/S/V/F predictions as a validated rhythm diagnosis.
- When integrating a checkpoint, verify its architecture, feature count/order, label mapping, preprocessing, expected shape, scaling, training assumptions, and model version. Use inference/evaluation mode, correct device and no gradient tracking. Load only trusted weights. Reject mismatched or missing artifacts clearly; never return simulated confidence or silently switch to another model.
- Prefer the previously validated, explicitly chosen model. If no checkpoint is accessible, complete safe independent parts and use clearly labeled synthetic fixtures only for engineering tests; report actual inference as unverified.

### Research integrity

- Maintain patient-level train/validation/test separation and the repository's DS1/DS2 conventions, including any shared-subject exclusions. Fit normalization and selection on training/development data only. Do not tune against held-out DS2, leak patients across folds, change the split to raise scores, or rerun final test selection repeatedly.
- Preserve experiment configurations, seeds, checkpoint identifiers, dataset version, preprocessing parameters and raw predictions where authorized. Distinguish recorded metrics from newly reproduced metrics.
- Report each task separately: R-peak detection, beat classification, and rule-based rhythm identification. Use per-class support, precision, recall and F1, macro F1 and confusion matrices in addition to accuracy; define averaging and denominators. Validate rhythm flags on appropriately labeled windows or report reference limitations.
- Do not optimize reported results by selective examples, class removal, fabricated data, cherry-picked seeds, or editing research outputs by hand. If the dataset/checkpoint/test protocol prevents reproduction, say precisely what is missing.
- This is an academic research prototype, not a certified medical device. Never present a score, threshold output, or experimental prediction as a clinical diagnosis or treatment recommendation.

### Application security and robustness

- Use Django authentication/authorization where needed, CSRF protection, validated uploads and bounded reads. Prevent path traversal, unsafe pickle/checkpoint loading, excessive upload/memory usage, malformed requests and unauthorized record/annotation access.
- Never expose passwords, secret keys, private ECG records, or local paths in public logs, UI, or Git. Use environment/local settings for secrets; do not enable DEBUG for deployment.
- Keep migrations consistent and avoid destructive database changes. Test with an isolated database and authorized sample data, never against the user's live data unless specifically requested.

## 4. Cross-check the result in three distinct passes

Run the relevant checks below, using the actual checkout and environment. The commands are examples, not claims that dependencies or files are available. Record the actual command, exit status, count or observed behavior. Each pass is a different kind of verification; do not merely rerun the same command three times.

**Pass A — Code, schema, and targeted regression**
- Inspect changed files, callers, error paths, and compatibility with existing interfaces.
- For Python/Django changes, run suitable equivalents of:
  - `python -m compileall -q ai_engine apps config tests`
  - `python manage.py check`
  - `python manage.py makemigrations --check --dry-run`
  - Targeted tests for changed behavior, using the repository's actual runner.
- Review any migration; apply it to an isolated test database when relevant.
- For JS/template changes, run the available lint/build checks and inspect console errors.

**Pass B — Real functional verification**

For UI work, use an available browser testing tool (such as Playwright, if already available or approved for installation). When the official Playwright skill is installed, use it for browser interaction; otherwise use the existing project test tools. Do not require a new plugin, paid service or external account merely to run the skill.

- Inspect the page at the intended desktop and a narrower viewport. Test navigation, real waveform/plot rendering, zoom/pan, lead changes, segment selection, labeling, persistence after reload, review and export controls as applicable. Check keyboard navigation, visible focus, contrast, overflow, loading/error/empty states and understandable feedback.
- Verify the ECG display against actual sampled data, timestamps and units. Do not infer correctness from a visually attractive screenshot. Compare saved data to the UI and exported rows. Inspect console errors and failed network requests; capture targeted screenshots or traces as evidence only when useful and free of sensitive content.
- When existing or approved, add Playwright end-to-end regression tests for critical browser flows; use the app's test database and reproducible public/synthetic fixtures. Reuse existing selectors/test setup and avoid brittle sleeps. Do not perform writes on a live public deployment.

- Exercise the entry point the user actually uses, not only helper functions. For web work, start the app locally, use a temporary/test database and inspect routes, UI and requests.
- For the complete pipeline: import a real accessible MIT-BIH record → inspect waveform coordinates/lead → select/label/save → reload → run rhythm rules and real CNN if weights exist → verify stored prediction/provenance → export and compare the output to the stored record.
- Check at least one normal case and applicable boundary or failure cases (invalid segment, missing recording/checkpoint, unauthorized request, malformed input).
- For ML/research changes, validate shapes, split membership, label mapping, finite outputs and metric calculations using data allowed by the experiment protocol. Do not run expensive training or peek at DS2 simply to satisfy this pass.

**Pass C — Fresh final review and regression**
- Re-read the original requirements and diff from a fresh perspective. Inspect call sites, stale imports, duplicate logic, unexpected side effects, misleading UI claims, data integrity, and any new issue introduced by the patch.
- Run the broadest relevant safe test suite available, including existing regression tests. Compare outcome to baseline; distinguish pre-existing failures from new failures.
- Repeat the affected functional check after a clean restart or fresh database/session where practical. Verify the deliverables open, contain the correct data, and match the acceptance criteria.
- If any pass finds a new actionable issue within the task scope, diagnose it, repair it, add a regression test, then repeat the affected passes and the final review. Continue until relevant checks pass or a concrete blocker remains; avoid unbounded retries with no new evidence. Report blocked or skipped checks explicitly.

A test that could not run because of missing dependencies, data, permissions, or weights is not a pass. A passing unit test is not proof of successful end-to-end behavior. Never claim that every possible bug has been found; state the actual coverage and remaining risks.

## Complementary skills and tools

Use the existing stack first. Invoke specialized support only for tasks that benefit from it and only when available: Playwright for browser verification, Security Best Practices for explicit security reviews, and Jupyter Notebook for reproducible exploratory analyses or thesis figures. Their availability is not a prerequisite for ordinary development. Check the installed skill instructions rather than assuming tool names or blindly installing packages. These complementary skills do not replace the ECG-specific evidence gates or authorize external actions.

## 5. Professional completion report

Before finishing, audit the requested acceptance criteria against the actual final changes. Update relevant documentation if setup, API, data format, or user-visible behavior changes. Report:

- **Result:** what now works and what requirements it satisfies.
- **Issues fixed:** concise issue list with severity, root cause, changed file/function and regression coverage.
- **Files changed:** paths and purpose; highlight migrations or dependency changes.
- **Verification:** Pass A, B and C results with actual commands, tests passed/failed/skipped, and observed flow or outputs.
- **Research evidence:** if applicable, dataset/split, model version, evaluation method, meaningful metrics and limitations. Do not invent numbers.
- **Remaining blockers/next action:** missing artifacts or reproducible unresolved issues, with instructions to resolve them.
- **Project handoff:** if authorized, update `PROJECT_MEMORY.md` and describe the next precise task. If the memory file could not be updated, state that explicitly.

If the user requests a review only, provide prioritized findings with precise file references and validation steps, without changing files. If they request implementation, finish the scoped work rather than stopping at a plan. Do not mark a feature as complete until the relevant acceptance test passes, and never imply GitHub or production was changed unless it actually was.

## Default development priority for this thesis

When the user requests the next project milestone and hasn't specified a different one:

1. Reproducible setup and import of one real MIT-BIH recording.
2. Waveform display, segmentation, manual labels and persistence.
3. Basic heart rate/rhythm flags and validated CNN inference integration.
4. Dashboard, review, annotated sample and results export.
5. End-to-end tests, reproducibility, evidence-based thesis documentation.

Keep optional features behind completion of the minimum thesis requirements.


## Usage examples — copy these prompts into Codex

Examples below illustrate how to apply the skill; they do not establish that a feature or bug exists or that a test has passed. Adapt them to the user's current request and the actual workspace. Invoke the skill from the ECG project's root.

### Example 1 — Start a new project session

```text
$ecg-thesis-quality
Read my current ECG project and roadmap. Create or update PROJECT_MEMORY.md with verified progress, requirements, open issues and the next milestone. Do not change implementation yet.
```

Expected approach: Inspect current Git state, Django URL routes, existing models, tests, dataset/weight availability and the research documentation. Compare implemented features with the thesis requirements. Save only the requested handoff and list actual checks and unverified features. Do not make code fixes in this review-only task.

### Example 2 — Implement the first working waveform

```text
$ecg-thesis-quality
Implement MIT-BIH ECG import and an interactive recording detail page. Support a real recording, correct lead and time axes, zoom/pan, and reference beat markers. Use existing models. Test the complete workflow and update project memory.
```

Expected approach: Confirm real ECG files are available, use the actual sampling rate and lead order, implement bounded signal loading and integrate Django routes/templates. Check a real waveform in the browser, zoom and change windows, reject invalid requests, and compare displayed coordinates with source samples. Run targeted regression checks and a fresh end-to-end review. If the data is missing, report that blocker rather than presenting generated waveforms as MIT-BIH data.

### Example 3 — Diagnose and fix an annotation bug

```text
$ecg-thesis-quality
When I zoom the ECG waveform, an annotation appears at the wrong time after I save and reload it. Reproduce the problem, find the root cause, fix it, add a regression test, and cross-check the saved output in the browser and database.
```

Expected approach: Trace the displayed selection, submitted coordinates, and stored sample indices. For example, at 360 samples/second, an interval from 2 s to 3 s corresponds to samples 720 to 1080; verify the actual recording rate and boundary convention instead of hard-coding 360. Include a zoomed-window case that proves the correct absolute offset is preserved. Rerun the test and verify persistence after reload. This is an illustrative bug scenario, not a finding about the current repository.

### Example 4 — Integrate and verify existing CNN

```text
$ecg-thesis-quality
Connect my approved trained CNN to the Django abnormal identification workflow. Save each prediction with record/segment, class, confidence and model version. Verify one real authorized recording from import to result. Do not train a new model or tune against DS2.
```

Expected approach: Locate the intended trusted weights, inspect preprocessing and label mapping, implement inference and persistence, then compare the stored result and UI. Test missing checkpoint, shape mismatch and invalid signal handling. If the checkpoint is unavailable, do not fake the prediction; report actual integration coverage and the exact artifact needed.

### Example 5 — Audit the project before thesis submission

```text
$ecg-thesis-quality
Perform a full thesis readiness review. Find reproducible bugs in scope, fix confirmed issues, run relevant regression and browser tests, and verify the final annotated sample and detection report. Keep existing research results intact and update PROJECT_MEMORY.md.
```

Expected approach: Build a requirements-to-evidence matrix, prioritize defects affecting correctness, data integrity, security and user flow. Apply the three distinct verification passes, revisit issues found, and report the actual final results. State missing data/models or checks that could not run. Keep model-evaluation limitations visible; do not report a prototype as clinically validated.

### Example 6 — Resume after restarting Codex

```text
$ecg-thesis-quality
Read PROJECT_MEMORY.md and inspect the current repository state. Continue the next unfinished roadmap milestone. Fix confirmed bugs in scope, verify the result using all applicable quality gates, then update the memory file.
```

Expected approach: Reconcile the last handoff with current files and Git status, do not repeat verified completed work, and proceed with the highest-priority unblocked milestone. Preserve user changes and decisions. Save the current results, blockers and precise next task for the next session.

### Example 7 — Check research results without modifying them

```text
$ecg-thesis-quality
Review my existing CNN experiment results and thesis claims. Verify dataset splits, reported metrics, confusion matrices and reproducibility. Explain any limitations or inconsistencies. Read-only review; do not change experiment files or run DS2 model selection.
```

Expected approach: Trace each number to its recorded artifact; distinguish R-peak detection, beat classification and rhythm-rule metrics. Check class support, patient separation, aggregation and provenance. Report uncertainty, minority-class weaknesses and unreproduced results honestly; do not invent values.

### Example final report format (fill with actual evidence only)

```text
Task / milestone:
Implementation status: verified / partial / blocked
Confirmed problems and root causes:
Files changed:
Pass A — targeted code/schema/tests:
Pass B — real functional verification:
Pass C — broad regression and fresh review:
Research/data checks (if applicable):
Remaining limitations / blockers:
Project memory saved: yes / no (reason)
Next milestone:
```

Replace every field with results from the current task. Do not reuse old passing-test counts or sample metrics as if they came from the latest run.
