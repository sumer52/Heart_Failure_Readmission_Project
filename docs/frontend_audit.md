# Frontend and Model Integration Audit

**Audit date:** 2026-12-05  
**Scope:** Supplied project archive, Streamlit source, trusted model files,
schemas, saved aggregates, reports, and dependency declarations.  
**Purpose:** Record verified behavior before the frontend refresh. Training
code, notebooks, dataset, serialized models, and historical reports are retained.

## Executive summary

The repository already contained a Streamlit app and a substantial research
pipeline. The previous app was a single script with seven sidebar-radio
sections. It did not meet the requested eight-page workflow: there was no
what-if simulator, no supported multipage navigation, no first-class download
library, and several charts were static or missing. The source archive also
contains measured calibration and SHAP artifacts; these were verified and are
used by the refreshed interface rather than being presented as unavailable.

## Existing frontend

Before this refresh, `app/streamlit_app.py`:

- Loaded the `Predictor` through Streamlit resource caching.
- Rendered Overview, Dataset exploration, Model comparison, Explainability,
  Research prediction, Batch inference, and Evaluation reports from a
  `st.sidebar.radio`.
- Generated the single-record form from `configs/inference_schema.json`.
- Used the existing predictor for probability, threshold, support warnings,
  and one-feature-at-a-time reference-substitution explanations.
- Limited batch CSV uploads to 2 MB and 500 rows, and rejected non-exact
  feature-column sets.
- Read saved data-quality, comparison, explanation, and evaluation reports.

Gaps observed in the previous interface:

- Seven sections rather than the requested eight pages; no what-if simulator.
- Radio navigation in one script rather than Streamlit's supported
  multipage navigation.
- No consistent design system, light/dark control, Plotly chart layer, or
  reusable risk/result panels.
- No model selector, no batch progress indicator, and no dedicated reports
  download page.
- The old feature form enforced non-negative values, but did not surface the
  schema's empirical percentile support consistently.
- No input comparison, feature-change summary, or visual probability delta.

## Dataset schema

The supplied CSV is `dataset_12000_records.csv`, measured at **12,000 rows × 36
columns**. `configs/data_schema.json`, the CSV header, and
`reports/data_quality/validation_summary.json` agree on these field names and
order:

1. `Patient_ID`
2. `Age`
3. `Gender`
4. `BMI`
5. `Smoking_Status`
6. `Alcohol_Consumption`
7. `Exercise_Frequency`
8. `Hypertension`
9. `Diabetes`
10. `Chronic_Kidney_Disease`
11. `Coronary_Artery_Disease`
12. `Previous_Stroke`
13. `Atrial_Fibrillation`
14. `Previous_HF_Admissions`
15. `Previous_Hospital_Admissions`
16. `Heart_Failure_Type`
17. `NYHA_Class`
18. `Ejection_Fraction`
19. `Systolic_BP`
20. `Diastolic_BP`
21. `Heart_Rate`
22. `Oxygen_Saturation`
23. `Creatinine`
24. `Sodium`
25. `Potassium`
26. `Hemoglobin`
27. `Blood_Glucose`
28. `BNP`
29. `Length_of_Stay`
30. `ICU_Admission`
31. `Emergency_Admission`
32. `Beta_Blocker`
33. `ACE_ARB`
34. `Diuretic`
35. `SGLT2_Inhibitor`
36. `Readmitted_30_Days`

Observed target distribution: class 0 = **8,400 (70%)** and class 1 = **3,600
(30%)**. The saved validation summary reports 0 missing cells, 0 exact
duplicate rows, and 0 duplicate identifier rows. These checks do not establish
source provenance, representativeness, or clinical validity.

## Model input and preprocessing contract

The prediction schema is deliberately narrower than the dataset. Exact model
input order from both model metadata and `configs/inference_schema.json`:

1. `Age` — non-negative integer; observed 30–95, training p01–p99 34–93.
2. `Gender` — `Female` or `Male`.
3. `Previous_HF_Admissions` — non-negative integer; observed 0–7, p01–p99 0–4.
4. `Previous_Hospital_Admissions` — non-negative integer; observed 0–9,
   p01–p99 0–6.

Empirical ranges are support summaries only, not medically validated bounds.
Units and feature semantics remain unverified. `Patient_ID`, the other 30
dataset fields, and the target are not accepted for inference. The serialized
artifact includes its fitted preprocessing and model pipeline. The predictor
validates exact feature order, null/type/category rules, non-negativity,
probability bounds, artifact SHA-256, and recorded runtime versions before use.

Two CatBoost inference artifacts are present and checksum-verified:

- Base: `models/selected_model.joblib`, SHA-256
  `fd8f68a4cf5a22b58d12071fc611896e606bc0c88cc07e9f49a229a8a4f0d891`.
- Calibrated: `models/calibrated_selected_model.joblib`, SHA-256
  `e2050ae7dded82e4b5dd67085da973f55e6266bc33a90d4f86a12c68976e36d8`.

Both metadata files describe the same four-feature order. The calibrated
metadata's generic `artifact` field currently points to `models/selected_model.joblib`,
while its calibrated artifact field and checksum identify
`models/calibrated_selected_model.joblib`. The dashboard therefore uses explicit
repository paths and verifies the checksum; it does not follow that ambiguous
metadata path.

## Saved model results

`reports/model_comparison/model_comparison.csv` contains 10 model rows from the
four-feature benchmark. Model selection used training-only five-fold CV; the
holdout is a stratified random split (9,600 train / 2,400 test) and is already
consumed.

Selected CatBoost base-model test results in `models/model_metadata.json`:

| Metric | Value |
|---|---:|
| Accuracy | 0.7721 |
| Precision | 0.6821 |
| Recall | 0.4500 |
| F1 | 0.5423 |
| ROC-AUC | 0.8154 |
| Average precision | 0.6641 |
| Brier score | 0.1535 |
| Threshold | 0.50 |

Selected isotonic-calibrated test results in
`models/calibrated_model_metadata.json` and
`reports/evaluation/calibration_test_metrics.csv`:

| Metric | Value |
|---|---:|
| Accuracy | 0.7725 |
| Precision | 0.6706 |
| Recall | 0.4750 |
| F1 | 0.5561 |
| ROC-AUC | 0.8143 |
| Average precision | 0.6495 |
| Brier score | 0.1541 |
| Threshold | 0.50 |

Isotonic calibration was selected by cross-fitted training Brier score; it did
not improve the base model's held-out Brier score. Older aggregate model results
in `outputs/model_evaluation.csv` and `Final_Model_Comparison.csv` are from a
different historical experiment/feature set and are not mixed into the current
four-feature benchmark.

## Explanation and evaluation artifacts

Verified files present in the archive:

- Explainability: `reports/explainability/shap_summary.png`,
  `shap_global_importance.csv`, `feature_importance_comparison.csv`,
  `permutation_importance.csv`, `model_native_importance.csv`,
  `local_reference_explanation.json`, `pdp_ice.png`, and
  `explanation_stability.json`.
- Evaluation: `reports/evaluation/roc_curve_points.csv`,
  `precision_recall_curve_points.csv`, `calibration_reliability.csv`,
  `calibration_test_metrics.csv`, `threshold_validation_oof.csv`,
  `threshold_test_evaluation.csv`, and `decision_curve.csv`.
- Data quality and robustness: target/class aggregates, descriptive feature
  summaries, input support summaries, distribution-shift indicators,
  missingness stress tests, and subgroup metrics/reports.

The SHAP report uses 150 samples and identifies its explainer and output space.
The saved local SHAP example is a constructed marginal reference profile, not
an observed patient. The prediction endpoint's local reference-substitution
effects are a separate method and are not labeled SHAP. Neither method proves
causality or clinical relevance.

## Dependencies, compatibility, and launch

`requirements-runtime.txt` pins the model's recorded NumPy, pandas,
scikit-learn, joblib, and CatBoost versions and includes Streamlit. Plotly was
not declared before this frontend refresh. `requirements-ci.txt` is a lighter
synthetic-test environment.

At audit time, the available Python environment had NumPy 2.5.5, pandas 3.1.1,
and Plotly 7.1.0; Streamlit, scikit-learn, joblib, CatBoost, and pytest were
not installed. The model loader intentionally rejects runtime-version
mismatches. Consequently, app rendering, model inference, and full pytest
execution require installing the declared environment before they can be
verified here.

Existing supported launch command:

```bash
streamlit run app/streamlit_app.py
```

The source dataset, models, notebooks, training scripts, API, and historical
reports were treated as preserved inputs to this frontend change. Deployment
was not performed.

## Frontend refresh verification ledger

### Verification results after implementation

- Installed runtime used for QA: Python 3.13.16, Streamlit 1.68.0, Plotly 7.1.0,
  scikit-learn 1.9.1, joblib 1.6.0, CatBoost 1.2.10, NumPy 2.5.5, and pandas
  3.1.1. These match the recorded serialized-model serving versions.
- The calibrated CatBoost artifact loaded through the project `Predictor` and
  returned a bounded probability of **0.171875** for the default synthetic
  profile (`Age=68`, `Gender=Male`, prior HF admissions 0, prior hospital
  admissions 1). The base artifact was also selected through app state and
  returned **0.165873** for the same profile. Both outputs were labeled
  research-only.
- Streamlit AppTest exercised all eight routes without exceptions. Separate UI
  tests submitted the default synthetic prediction, compared two synthetic
  scenario profiles, and uploaded/predicted/downloaded a one-row synthetic CSV.
- Browser QA opened every route at **320, 375, 768, 1024, and 1440 px**. No
  document-level horizontal overflow or JavaScript page errors were observed.
  The check does not establish device-specific accessibility or exhaustive
  assistive-technology behavior.
- Final automated checks: **41 passed, 1 skipped** (`test_mlflow_tracking.py`,
  optional MLflow dependency unavailable), one third-party FastAPI/OpenTelemetry
  deprecation warning; `ruff check api app src tests` passed; `compileall` passed.
- Existing SHAP, calibration, ROC/PR, threshold, subgroup, and report content is
  read from saved artifacts. Missing-file branches show explicit empty states.
- Batch limits remain 2 MB and 500 rows; inference processes at most 100 rows
  per chunk in memory. No uploaded record is written to disk or globally cached.
- Patient-level dataset visualization, persistent upload storage, model training,
  report fabrication, and deployment were not performed.