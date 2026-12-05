# Implementation status and verification matrix

Status describes repository code and local checks—not clinical validation.
“Partial” means a component exists but some requested condition or external
verification is missing. Unverified items remain explicit.

## Phase 1 — Data engineering

| Feature | Status | Evidence / caveat |
|---|---|---|
| 1 Schema/type/target validation | Implemented | `src/data/validation.py`; schema inferred from supplied CSV. |
| 2 Missingness and fold-local imputation | Implemented | Audit outputs and sklearn training-fold preprocessing; current snapshot has no missing cells. |
| 3 Duplicate/identifier audit and grouped split policy | Implemented | Snapshot has unique IDs; grouped split path unit-tested, not exercised on this source file. |
| 4 IQR and Isolation Forest screen | Implemented | Exploratory flags only; no records automatically removed. |
| 5 EDA summaries and outcome comparisons | Implemented | `reports/data_quality/`; file-backed summary artifacts. |
| 6 Imbalance and optional training-fold SMOTENC | Implemented | Weighted and SMOTENC alternatives appear in benchmark evidence; no holdout resampling. |
| 7 Leakage register and conservative feature subset | Partial | Name/timing screen and target association screen exist; source timing and definitions remain unknown. |
| 8 Defensible feature engineering | Partial | Comorbidity-count helper exists but is not in the selected model; clinical validity unknown. |
| 9 DVC and checksums | Partial | Local DVC initialized, dataset pointer/cache created, DAG and audit dry-run checked; no remote or push. |
| 10 Data dictionary and provenance | Implemented | `docs/data_dictionary.md`; provenance and units explicitly unknown. |

## Phase 2 — Modeling

| Feature | Status | Evidence / caveat |
|---|---|---|
| 11–15 Model families | Implemented | LR, KNN, Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost, HistGradientBoosting. |
| 16 Optuna search | Implemented | Bounded 10 trials/model in recorded experiment; no held-out tuning. |
| 17 Cross-validation policy | Implemented | Stratified, group-aware and temporal paths; temporal and repeated-ID paths not exercised by current CSV. |
| 18 Common-protocol comparison | Implemented | Metrics include discrimination, calibration, confusion counts and PR average precision. |
| 19 Statistical uncertainty | Implemented | Bootstrap intervals; row-based here because IDs are unique, but upstream independence is unknown. |
| 20 Error analysis | Implemented | False-positive/negative and group summaries in model comparison reports. |

## Phase 3 — Explainability

| Feature | Status | Evidence / caveat |
|---|---|---|
| 21 SHAP global/local | Implemented | Tree and permutation explainers; local reference example is not an individual clinical explanation. |
| 22 Importance comparisons | Implemented | Native, permutation and SHAP summaries; association is not causation. |
| 23 PDP/ICE | Implemented | Generated for supported numeric features; exploratory only. |
| 24 Prediction-specific explanation | Partial | App/API use one-feature reference substitution; distinct from SHAP, non-additive, and non-causal. |
| 25 Stability | Partial | Three seeded refits; only four provisional inputs and no external stability assessment. |

## Phase 4 — Evaluation and safety

| Feature | Status | Evidence / caveat |
|---|---|---|
| 26 Calibration | Implemented | Cross-fitted sigmoid/isotonic selection and reliability metrics; selected calibration worsened holdout Brier slightly. |
| 27 Threshold analysis | Implemented | Validation-only threshold examples for hypothetical objectives; no clinically approved cutoff. |
| 28 Risk categories | Implemented | Training OOF quantiles; research groups only. |
| 29 Decision curve | Implemented | Exploratory and dependent on unvalidated utility assumptions. |
| 30 Model card | Implemented | `docs/model_card.md`. |

## Phase 5 — Fairness and robustness

| Feature | Status | Evidence / caveat |
|---|---|---|
| 31–32 Subgroups/fairness metrics | Partial | Descriptive gender and training-derived age-band metrics with intervals; not certification, no stakeholder harm framework. |
| 33 Missingness stress | Partial | Synthetic MCAR masks; actual missingness mechanism is unknown. |
| 34 Distribution shift | Partial | Internal random split PSI/KS only; no temporal or deployment data. |
| 35 Prediction uncertainty/support | Partial | Training bootstrap spread and empirical support warnings; not calibrated individual intervals; no clinical abstention rules. |

## Phase 6 — Streamlit application

| Feature | Status | Evidence / caveat |
|---|---|---|
| 36 Dashboard sections | Implemented | Eight native Streamlit pages: overview, prediction, explainability, model comparison, advanced analytics, scenario simulator, batch, and reports. All routes pass AppTest. |
| 37 Dynamic feature input | Partial | Generated from the four-field inference schema; units unknown, non-negative validation, empirical support warnings only. |
| 38 Prediction visualization | Implemented | Probability, non-clinical research band, threshold, model version/time, local reference-substitution explanation, and disclaimer. |
| 39 Interactive analytics | Implemented | Plotly ROC/PR, confusion matrix, reliability curves, training-OOF threshold analysis, class/feature summaries, and subgroup tables; saved evidence only. |
| 40 Batch inference | Implemented | Exact schema, strict column/value validation, 2 MB/500-row limits, chunked in-memory inference, preview/download, no file persistence. |

## Phase 7 — FastAPI

| Feature | Status | Evidence / caveat |
|---|---|---|
| 41 Endpoints and schemas | Implemented | `/health`, `/model/info`, `/predict`, `/predict/batch`; `/metrics` is an additional aggregate endpoint. |
| 42 Inference security | Partial | Strict schema, checksum/version checks, body limit, explicit CORS, process-local rate cap, no raw-input logs; no authentication or external security review. |

## Phase 8 — MLOps

| Feature | Status | Evidence / caveat |
|---|---|---|
| 43 MLflow | Partial | Opt-in local tracking code logs metrics/config/checksum/artifacts; lightweight local-store contract test is included. |
| 44 CLI pipeline | Implemented | `python -m src.pipeline`; phase-specific and plan-only options. |
| 45 Docker | Partial | Dockerfile and Compose files added; build/runtime not verified unless Docker is available. |
| 46 CI | Partial | GitHub Actions workflow added; equivalent local lint/tests pass; hosted Actions not run. |
| 47 Monitoring | Partial | Process-local aggregate request/error/latency/probability/support metrics; no durable drift monitoring or patient-level logging. |

## Phase 9 — QA

| Feature | Status | Evidence / caveat |
|---|---|---|
| 48 Automated tests | Implemented | 39 passed, 1 optional MLflow test skipped after frontend refresh; includes API contracts, artifact checks, all-page AppTest, synthetic prediction, scenario, and batch flow. |

## Phase 10 — Portfolio documentation

| Feature | Status | Evidence / caveat |
|---|---|---|
| 49 README | Implemented | Setup, measured results, architecture, API, privacy and reproduction guidance; desktop overview and desktop/mobile prediction screenshots visually reviewed. |
| 50 Technical report | Implemented | `docs/final_technical_report.md`; actual measured results and unresolved limitations separated. |

## Acceptance criteria not established

No clinical readiness or utility, external/temporal validation, model superiority,
subgroup fairness certification, production security, live drift detection,
Docker build, hosted GitHub Actions pass, remote DVC/MLflow run, or deployment is
claimed. Source data publication rights and provenance are unknown.
