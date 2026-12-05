# Repository Upgrade Audit

> Historical note: this audit describes an earlier project snapshot and is not
> an accurate inventory of the currently supplied upgraded archive. For the
> verified current Streamlit, model-schema, and artifact state, see
> [`docs/frontend_audit.md`](frontend_audit.md).

**Audit date:** 2026-12-05  
**Scope:** Uploaded ZIP contents, source, notebooks, reports, saved outputs, and CSV aggregates.  
**Data handling:** The original uploaded ZIP is retained unchanged. The extracted working copy is used for changes.

## 1. Current architecture

The project is a single-folder Python/Jupyter analysis. It contains
`heart_failure_project.py`, a clean-source notebook and an executed notebook,
the source CSV, historical CSV/JSON outputs, interactive HTML figures, and
Markdown/HTML/PDF reports. It does not yet use the requested `src/`, `api/`,
`app/`, `tests/`, or CI layout.

## 2. Existing functionality

- Loads the supplied CSV and writes schema, descriptive-statistics, target,
  correlation, plausibility, leakage, and experiment outputs.
- Uses scikit-learn preprocessing pipelines with median/mode imputation;
  Logistic Regression and KNN use scaled numeric inputs.
- Tunes Logistic Regression, KNN, and Decision Tree with five-fold stratified
  CV on the training portion, selecting by CV ROC-AUC, then evaluates on a
  stratified 20% holdout.
- Includes a class-weighted Logistic Regression comparison and historical
  confusion matrices, ROC data, charts, reports, and QA logs.
- The existing historical report files and experiment outputs are retained.

The packaged historical artifacts report Logistic Regression test accuracy
89.50%, precision 85.24%, recall 78.61%, F1 81.79%, and ROC-AUC 0.956. These
are historical results, not a fresh run or a guarantee of performance. The
current environment lacks scikit-learn, so the old training script has not
been independently rerun during this audit.

## 3. Dataset and leakage concerns

- The CSV has 12,000 rows and 36 columns. `Readmitted_30_Days` contains 8,400
  zeros and 3,600 ones. All columns are populated; there are no exact duplicate
  rows, and `Patient_ID` has 12,000 unique values.
- No repeated patient identifiers, encounter identifier, or timestamp column
  was found. Grouped or temporal validation therefore cannot be justified from
  the provided fields; this does not establish that the source population is
  independent or temporally representative.
- Data source, collection period, sampling frame, license, feature definitions,
  units, and measurement timing are not documented.
- The existing pipeline uses all non-ID, non-target columns. The timing of
  `Length_of_Stay`, `ICU_Admission`, `Emergency_Admission`, medications, labs,
  vitals, and several severity fields is not established. These could encode
  information only available during or after an admission. In particular,
  existing report language assumes some variables are available by discharge;
  the CSV itself does not verify that assumption.
- The prior analysis has a validation pipeline, but its target, identifier,
  and plausibility checks are hard-coded. Schema changes can cause silent
  exclusions or errors. The previous range checks are screening assumptions,
  not clinically validated bounds.
- The existing split is row-stratified, not temporal or external. Patient ID
  uniqueness in this file alone does not support claims of transportability.

## 4. Missing features and defects

Not present at audit time: schema-driven validation; source data/version
provenance; training-fold-only model comparisons beyond the original three
models; calibration; threshold analysis; uncertainty intervals; error,
subgroup, fairness, or robustness analysis; explainability; a deployable
artifact; Streamlit UI; FastAPI API; monitoring; Docker; CI; and automated
tests.

The CSV has no missing values, but existing code does not report a missingness
visualization or test behavior under missing inputs. Existing leakage decisions
are based on feature names and assumptions rather than documented data lineage.

## 5. Dependency compatibility

The active runtime is Python 3.13.16 with pandas 3.1.1 and NumPy 2.5.5.
scikit-learn, Jupyter, Pandera, imbalanced-learn, XGBoost, LightGBM, CatBoost,
Optuna, SHAP, MLflow, FastAPI, Streamlit, pytest, and DVC are not installed.
The existing `requirements.txt` is minimal and unpinned. Historical QA logs
record a different environment; those logs are not evidence that dependencies
are available in this runtime.

## 6. Prioritized implementation plan

1. Add an observed-data schema, validation, quality/EDA outputs, a feature
   eligibility register, a checksum manifest, conservative feature
   engineering, and focused tests. Preserve all historical outputs.
2. Build leakage-aware splits and reproducible model benchmarking. Keep
   optional third-party estimators optional and do not tune on the final test
   set.
3. Add calibration, thresholds, uncertainty, subgroup/error analysis, and
   explainability, marking results unavailable when data or dependencies do
   not support them.
4. Add research-only Streamlit and FastAPI interfaces using an approved model
   schema, with safe input validation and no raw-feature logging.
5. Add repeatable CLI/MLflow/DVC scaffolding, container and CI configuration,
   monitoring aggregates, and automated tests.
6. Update portfolio documentation only with measured results and label
   unimplemented, unverified, or data-limited items explicitly.

No deployment or GitHub push is authorized by this audit.