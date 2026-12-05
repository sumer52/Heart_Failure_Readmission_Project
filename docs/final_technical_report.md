# Technical report — Heart Failure 30-Day Readmission Research Project

## Executive summary

This repository preserves an existing educational readmission project and adds
a conservative reproducible benchmark, cross-fitted calibration, model
explanations, descriptive subgroup/robustness analysis, a local Streamlit app,
a FastAPI interface, and engineering quality controls. It is **not clinically
validated** and must not guide care or decisions about real patients.

The supplied dataset has 12,000 rows and 36 columns, with 8,400 class-0 and
3,600 class-1 labels. It has no missing cells or exact duplicate records in the
audited snapshot; `Patient_ID` values are unique. No reliable timestamp or
encounter key was observed. Source organization, provenance, publication rights,
feature meaning, units, prediction-time availability, and representativeness are
unknown. See `docs/upgrade_audit.md` and `docs/data_dictionary.md`.

## Methods

The primary benchmark conservatively retained four provisional name-based
features: Age, Gender, Previous_HF_Admissions, and
Previous_Hospital_Admissions. Other features are excluded pending source timing
review, especially variables that may be measured during or after the index
admission. The candidate list itself remains unverified. Preprocessing is fit
within training folds. Optional SMOTENC is confined to training folds. Five-fold
CV and Optuna selection are performed on the training partition; a seeded 80/20
stratified split was used because the snapshot had unique IDs and no timestamp.
This does not prove the records are independent upstream.

The eight model families compared were Logistic Regression, KNN, Decision Tree,
Random Forest, XGBoost, LightGBM, CatBoost, and HistGradientBoosting, plus
class-weight and SMOTENC Logistic Regression variants. Ten bounded trials per
family were recorded for the reported run. The held-out split is consumed and
was not used to choose the model or validation thresholds.

## Measured benchmark

CatBoost had the highest training-only CV ROC-AUC in the recorded run (0.8148);
HistGradientBoosting was close (0.8139). These small differences do not establish
superiority. Uncalibrated CatBoost holdout results:

| Metric | Result |
|---|---:|
| Accuracy | 0.7721 |
| Precision | 0.6821 |
| Recall | 0.4500 |
| F1 | 0.5423 |
| ROC-AUC | 0.8154 |
| Average precision | 0.6641 |
| Brier score | 0.1535 |
| ROC-AUC 95% bootstrap interval | 0.7970–0.8345 |

The bootstrap interval uses 500 stratified row resamples. The older reported
all-feature score of 89.50% accuracy and 0.956 ROC-AUC is preserved in historical
files but was not independently reproduced under this conservative feature
set/protocol; direct comparison would be invalid.

## Calibration and thresholds

Sigmoid and isotonic candidates were compared using cross-fitted training Brier
scores. Isotonic was selected (0.15160 versus 0.15214 for sigmoid). On the
holdout, selected isotonic Brier was 0.15413 versus 0.15350 uncalibrated, so the
calibrator did not improve this test Brier score. The calibration intercept and
slope were -0.0669 and 0.9358. Validation-only threshold examples and quantile
risk groups are included in `reports/evaluation/evaluation_report.md`; none are
clinically approved. Decision-curve analysis depends on hypothetical threshold
utility and does not prove clinical utility.

## Explainability

The base CatBoost workflow generated SHAP global/local outputs, model-native and
permutation importance, PDP/ICE, and three-seed stability summaries. Global
mean absolute SHAP values were largest for Previous_Hospital_Admissions
(0.7640), Previous_HF_Admissions (0.3744), and Age (0.2458) in the model's raw
output space. These associations do not establish causation. The application
uses reference substitutions for per-input sensitivity display, not SHAP; this
is non-additive and not an individual clinical explanation.

## Fairness and robustness

Descriptive holdout recall was 0.441 for encoded Female and 0.501 for encoded
Male. Age-band recall ranged 0.207–0.659 across training-derived quartiles; group
sizes were 564–657. Row-bootstrap intervals are included in
`reports/fairness/fairness_report.md`. The dataset's demographic definitions,
protected-group framework, stakeholder criteria, and intersectional scope are
unknown; no fairness certification is made.

Synthetic MCAR masking degraded the measured ROC-AUC from 0.8143 (baseline) to
0.7781 at 20% masked feature cells. This is a hypothetical stress test, not the
actual missingness mechanism. Internal train/holdout PSI values were small, but
the split came from one data source and cannot establish real-world stability.
Twenty row-bootstrap refits produced a mean per-case probability standard
deviation of 0.0197 and mean 95% interval width 0.0657. This is training-sample
spread, not a calibrated individual probability interval. Details and limits
are in `reports/robustness/robustness_report.md`.

## Application and operations

The Streamlit app has overview, data summary, model comparison, explainability,
research prediction, batch inference, and evaluation sections. Batch input is
limited to 2 MB/500 rows, exact schema, and in-memory processing. FastAPI exposes
health, model info, single and batch prediction, and aggregate metrics. Artifact
hash and runtime-version checks precede model loading. CORS is explicit, payloads
are bounded, and rate limiting is process-local. There is no authentication,
production gateway, durable monitoring, or deployment security review.

MLflow logging is optional and local by default. `dvc.yaml` declares the audit,
benchmark, calibration, explanation, and robustness stages; the dataset checksum
is recorded, but no remote is configured or data is pushed. Docker and GitHub
Actions configuration are present. Docker build and hosted Actions execution
were not verified in the current environment.

## Reproducibility and verification

- Full workflow: `python -m src.pipeline --phase all --trials 10 --bootstrap-samples 500`
- Validation-only: `python -m src.pipeline --phase validate`
- Tests: `python -m pytest -q`
- Lint: `python -m ruff check api app src tests`
- Experiment ID: `c13dd3af864af8fc`
- Dataset SHA-256: `2116b5857acb277f2b2d4c22e63e687e700847f8c660c8ae9d4e135070f739c1`

Local tests passed 30/30 in the recorded verification. A clean copy without the
local dataset and fitted artifacts passed 23 tests with 7 expected skips. This
does not substitute for hosted CI, a Docker build, prospective validation, or
external replication.

## Limitations and next work

The data source and feature semantics/timing require owner documentation before
any modeling claims can be strengthened. Next priorities are an approved data
provenance/licensing statement, independently sourced temporal/external
validation, stakeholder-defined subgroup safety criteria, clean Docker/CI runs,
DVC/MLflow verification in an authorized environment, and a security review.
No deployment or GitHub push has been performed.
