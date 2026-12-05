# Model Card — Research Readmission Model

## Intended use

Educational and research demonstration of a machine-learning workflow for the
provided `Readmitted_30_Days` label. This is not a clinically validated
medical device or clinical decision-support system.

## Prohibited use

Do not use this model to diagnose, triage, treat, discharge, allocate care, or
make decisions about real patients. Do not enter real patient data into the
demonstration interface. No clinical threshold or risk band is approved.

## Data and population

- File: `dataset_12000_records.csv` (12,000 rows, 36 fields in the supplied file).
- Target: `Readmitted_30_Days`, with positive class 1 per the project brief.
- Source organization, collection dates, sampling frame, license, and
  representativeness are unknown.
- Model features: Age, Gender, Previous_HF_Admissions, Previous_Hospital_Admissions.
- These are provisional name-based candidates; definitions and availability
  times require source-owner confirmation.
- The random holdout is internal only; no temporal or external cohort exists.

## Model and version

- Model family: CatBoost.
- Research version: research-0.1.0.
- Calibrated artifact: `models/calibrated_selected_model.joblib`.
- Calibration method: isotonic, chosen by
  cross-fitted training Brier score (not by test-set performance).
- Data fingerprint: `2116b5857acb277f2b2d4c22e63e687e700847f8c660c8ae9d4e135070f739c1`.

## Performance on the held-out split

Metrics below are measured on 2,400 rows after model selection and calibration.
This holdout has been evaluated and is consumed for future model/threshold
tuning. Threshold-dependent metrics use a demonstration cutoff of 0.50.

- Accuracy: 0.7725
- Precision: 0.6706
- Recall: 0.4750
- F1: 0.5561
- ROC-AUC: 0.8143
- Average precision: 0.6495
- Brier score: 0.1541
- Calibration intercept: -0.0669
- Calibration slope: 0.9358

Calibration method selection used cross-fitted training Brier scores:
[
  {
    "method": "sigmoid",
    "validation_brier_score": 0.1521409933967509,
    "validation_rows": 9600,
    "cross_fitted": true,
    "split_strategy": "stratified_random_independent_rows"
  },
  {
    "method": "isotonic",
    "validation_brier_score": 0.15160487003343434,
    "validation_rows": 9600,
    "cross_fitted": true,
    "split_strategy": "stratified_random_independent_rows"
  }
]

## Calibration, thresholds, and risk groups

See `reports/evaluation/`. Reliability curves and test metrics are descriptive.
Threshold candidates and tercile risk bands are derived from cross-fitted
training predictions and are explicitly hypothetical; they are not clinical
recommendations. Decision-curve analysis relies on unverified assumptions
about threshold probabilities and utility.

## Fairness and robustness

Descriptive subgroup metrics, sample sizes, and uncertainty are in `reports/fairness/fairness_report.md`.
Internal-split distribution checks and synthetic missingness stress tests are in `reports/robustness/robustness_report.md`.
These analyses do not establish fairness certification, clinical utility, real-world drift performance, or deployment readiness. Group definitions, source semantics, stakeholder harm criteria, and an external cohort remain unverified.

## Limitations and validation gaps

- Unknown provenance and representativeness; no external or temporal validation.
- Feature timing and semantics are not source-verified.
- The selected four-feature model is conservative relative to the historical
  all-feature baseline, but the candidates remain provisional.
- Internal random validation does not establish transportability.
- Thresholds, calibration, explanations, and decision curves are exploratory.
- Feature importance is not causation; explanation stability uses only three
  seeds and four inputs.
- The original dataset and model artifacts must not be published unless
  licensing, privacy protections, and rights are established.
