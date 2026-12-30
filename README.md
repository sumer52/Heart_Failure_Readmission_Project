# Heart Failure 30-Day Readmission Prediction

A reproducible educational ML study of 30-day heart-failure readmission prediction, with model comparison, interpretable outputs, an API and a research dashboard.

[Hosted research dashboard](https://appapppy-h9epgqwgkhczxgz4ckrujk.streamlit.app/) · [Project case study](https://sumer-ai-engineering-lab.vercel.app/projects/heart/) · [Developer portfolio](https://sumer-ai-engineering-lab.vercel.app/)

## Project snapshot

| Area | Overview |
| --- | --- |
| **Engineering focus** | Leakage-aware feature eligibility, model selection, calibration, robustness checks, explainability and experiment tracking. |
| **Technology stack** | Python, scikit-learn, CatBoost, FastAPI, Streamlit, DVC, MLflow. |
| **Current scope** | Research only. The dataset provenance and clinical validity are not established. The public research dashboard is not a verified live prediction service; no real-world medical decisions or real patient data. |

**Explore the repository:** [Research report](Final_Report.md) · [Training and evaluation code](src/) · [Tests](tests/) · [Documentation](docs/)

> Documentation and source manifest review only. Existing test results and deployment links are historical evidence; no new runtime verification or production promotion is implied.


![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-service-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Lint](https://img.shields.io/badge/ruff-passing-2B6CB0)
![Tests](https://img.shields.io/badge/tests-41%20passing-2F855A)
![Research only](https://img.shields.io/badge/use-research%20only-9B2C2C)

A reproducible, leakage-aware machine-learning engineering project for 30-day
heart-failure readmission prediction, built around the supplied
`Readmitted_30_Days` label. It includes conservative feature eligibility,
training-only model selection, calibration, explainability, robustness checks, a
Streamlit research dashboard, a FastAPI service, and DVC/MLflow reproducibility
tooling.

---

> [!WARNING]
> **Research-only notice.** This project is an educational and research
> demonstration only. It is **not** a clinically validated medical device or
> clinical decision-support system. Do not use it for diagnosis, triage,
> treatment, discharge, care planning, or any decision about a real person. Do not
> enter real patient data. The supplied dataset's source, license, sampling
> frame, feature semantics, and measurement timing are unverified.

```text
Repository : https://github.com/sumer52/Heart_Failure_Readmission_Project
License    : none declared — research/demonstration use only
```

## Table of contents

- [Key results](#key-results)
- [Dataset and features](#dataset-and-features)
- [Model benchmark](#model-benchmark)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Quickstart](#quickstart)
- [API reference](#api-reference)
- [Dashboard](#dashboard)
- [Reproducibility](#reproducibility)
- [Testing and CI](#testing-and-ci)
- [Data, privacy, and security](#data-privacy-and-security)
- [Limitations and known issues](#limitations-and-known-issues)
- [Documentation index](#documentation-index)

## Key results

The current conservative benchmark uses **four provisional inputs only** —
`Age`, `Gender`, `Previous_HF_Admissions`, and `Previous_Hospital_Admissions`.
CatBoost was selected by five-fold training-only cross-validation (mean ROC-AUC
`0.8148`, ten bounded Optuna trials per model, 100 trials total).

On the internal 2,400-row held-out split:

| Metric | Uncalibrated | Calibrated (isotonic) |
|---|---:|---:|
| ROC-AUC | **0.8154** | 0.8143 |
| ROC-AUC 95% bootstrap CI | 0.7970 – 0.8345 | — |
| Accuracy | 0.7721 | — |
| Precision | 0.6821 | — |
| Recall | 0.4500 | — |
| F1 | 0.5423 | — |
| Average precision | 0.6641 | — |
| Brier score | **0.1535** | 0.1541 |

Calibration did **not** improve the holdout Brier score. These numbers are
**not comparable** to the historical all-feature baseline (89.50 % accuracy,
0.956 ROC-AUC) because the conservative model deliberately excludes features
with unverified prediction-time availability. Historical outputs are preserved
and were not substituted for the new experiment evidence.

Full evidence: [`reports/model_comparison/benchmark_report.md`](reports/model_comparison/benchmark_report.md),
[`reports/evaluation/evaluation_report.md`](reports/evaluation/evaluation_report.md),
[`docs/model_card.md`](docs/model_card.md).

## Dataset and features

- **Rows:** 12,000 · **Training:** 9,600 · **Held-out:** 2,400
- **Target:** `Readmitted_30_Days`
- **Split:** seeded (`42`) stratified random split — the supplied file has unique
  `Patient_ID` values and no timestamp/encounter column, so temporal and
  patient-grouped splits are implemented but not exercisable on this source.
- **Selected inputs (provisional):** `Age`, `Gender`,
  `Previous_HF_Admissions`, `Previous_Hospital_Admissions`
- **Excluded:** all other predictors pending temporal-availability review (see
  [`reports/data_quality/feature_eligibility.csv`](reports/data_quality/feature_eligibility.csv)
  and [`docs/data_dictionary.md`](docs/data_dictionary.md)).

Preprocessing (median/mode imputation, scaling, one-hot encoding) and optional
SMOTENC resampling live inside each model pipeline and are fitted **only within
the current training fold**.

## Model benchmark

Ten estimator variants were compared under a common protocol. Metrics below are
held-out, at the default `0.50` cutoff (not a clinically chosen threshold).

| Model | CV ROC-AUC | Test ROC-AUC (95% CI) | Accuracy | F1 | Brier |
|---|---:|---:|---:|---:|---:|
| **CatBoost** (selected) | **0.8148** | 0.815 (0.797–0.835) | 0.772 | 0.542 | 0.1535 |
| HistGradientBoosting | 0.8139 | 0.816 (0.798–0.834) | 0.770 | 0.529 | 0.1536 |
| Random Forest | 0.8136 | 0.815 (0.796–0.834) | 0.729 | 0.622 | 0.1769 |
| LightGBM | 0.8136 | 0.815 (0.797–0.835) | 0.770 | 0.546 | 0.1535 |
| XGBoost | 0.8134 | 0.816 (0.798–0.834) | 0.770 | 0.537 | 0.1535 |
| Logistic Regression (class-weighted) | 0.8122 | 0.813 (0.795–0.832) | 0.740 | 0.619 | 0.1763 |
| Logistic Regression | 0.8121 | 0.813 (0.795–0.832) | 0.770 | 0.538 | 0.1546 |
| Logistic Regression + SMOTENC | 0.8115 | 0.813 (0.795–0.831) | 0.738 | 0.619 | 0.1780 |
| Decision Tree | 0.8100 | 0.811 (0.793–0.830) | 0.769 | 0.572 | 0.1549 |
| KNN | 0.8025 | 0.799 (0.780–0.820) | 0.771 | 0.542 | 0.1582 |

CatBoost and HistGradientBoosting differ by a small margin; their intervals
overlap, so **no superiority claim** is supported. Intervals are percentile
bootstrap intervals from 500 stratified resamples of the held-out split and
quantify internal test-sample uncertainty only.

## Architecture

```text
Local source CSV (not tracked in Git)
  ├── src/data/            schema inference, validation, quality/EDA, leakage register
  ├── src/models/          split policy, fold-local preprocessing, Optuna CV benchmark
  ├── src/evaluation/      cross-fitted calibration, thresholds, DCA, ROC/PR curves
  ├── src/explainability/  SHAP, native + permutation importance, PDP/ICE, stability
  ├── src/robustness/      subgroups, missingness stress, shift, support, bootstrap
  └── src/monitoring/      process-local aggregate API telemetry only

Serialized local artifacts + inference schema (checksum verified)
  ├── api/     FastAPI: strict Pydantic contracts, single/batch prediction
  └── app/     Streamlit: 8 research pages, saved evidence only, in-memory batch
```

Trust boundaries, split policy, and leakage rules are documented in
[`docs/architecture.md`](docs/architecture.md).

## Project structure

```text
.
├── api/                     FastAPI app, schemas, predictor services
├── app/                     Streamlit dashboard (pages, components, services, utils)
├── configs/                 data schema, inference schema, model config
├── docs/                    architecture, data dictionary, model card, audits, screenshots
├── figures/                 exported interaction charts
├── outputs/                 evidence exports from the legacy analysis
├── reports/                 measured data-quality, comparison, evaluation evidence
├── src/                     data, models, evaluation, explainability, robustness, monitoring
├── tests/                   12 test modules (API, app, models, evaluation, robustness)
├── .github/workflows/ci.yml GitHub Actions: lint + tests (no dataset, no training)
├── .streamlit/config.toml   dark theme, 2 MB upload cap
├── Dockerfile               python:3.13-slim, non-root, loopback bound
├── docker-compose.yml       API (8000) + dashboard (8501), read-only mounts
├── dvc.yaml / dvc.lock      data audit → benchmark → calibration → XAI → robustness
├── dataset_12000_records.csv.dvc  DVC pointer (data itself is not in Git)
├── requirements*.txt        full research / runtime / lightweight CI pinning
├── pyproject.toml           project metadata, pytest and ruff configuration
├── heart_failure_project.py preserved legacy script
└── Heart_Failure_Readmission_Project*.ipynb  preserved ORIGINAL vs UPGRADED notebooks
```

## Quickstart

Tested on **Python 3.13** (declared `>=3.10`).

```bash
# 1. Create and activate an environment
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Three requirement sets are provided:

| File | Purpose |
|---|---|
| `requirements.txt` | full research environment (boosting, SHAP, MLflow, DVC) |
| `requirements-runtime.txt` | exact versions pinning the currently serialized model |
| `requirements-ci.txt` | lightweight: no dataset, no training dependencies |

### Provide the dataset

The patient-level CSV is **not tracked in Git**. Place
`dataset_12000_records.csv` in the project root, or restore it through the DVC
pointer if you have access to the original data. Then validate:

```bash
python -m src.pipeline --phase validate
```

### Train and evaluate

```bash
# Full default workflow: audit, benchmark, calibration, curves, XAI, robustness.
# Long-running; the recorded run used 10 trials/model and 500 bootstrap samples.
python -m src.pipeline --phase all --trials 10 --bootstrap-samples 500
```

Training uses a fixed seed, training-only CV for selection, and a single held-out
split for descriptive evaluation. **The holdout is consumed** — do not reuse it
for further tuning; use a new external or temporal cohort instead.

### Run the dashboard and API

```bash
# Dashboard — http://127.0.0.1:8501
streamlit run app/streamlit_app.py

# API (separate terminal) — http://127.0.0.1:8000/docs
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

### Containerized local run

After local training has produced `models/`:

```bash
docker compose up --build
```

Services bind to loopback only (API `127.0.0.1:8000`, dashboard
`127.0.0.1:8501`). Model, config, and aggregate report directories are mounted
read-only. **The Docker build and Compose stack have not been executed in this
workspace** (Docker availability was not established) and remain unverified
until built and smoke-tested on a Docker-enabled host.

## API reference

`GET /health` returns model-loaded health status. `GET /model/info` reports
checksum-verified artifact and version metadata. `POST /predict` scores one
record. `POST /predict/batch` scores up to 500 rows. `GET /metrics` exposes
aggregate-only telemetry.

Example request — **synthetic demonstration values only**:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"Age":65,"Gender":"Female","Previous_HF_Admissions":1,"Previous_Hospital_Admissions":2}'
```

Input features must match the inference schema exactly. Identifiers and target
columns are rejected; numeric values must be non-negative; bodies are size
limited (1 MB default) and rate limited per process. Validation reports
empirical support warnings — **not clinical ranges**. Per-prediction
explanations are one-feature-at-a-time reference substitutions, **not SHAP and
not causal**. The process-local rate cap and aggregate telemetry are demo
guards, not a production security perimeter.

## Dashboard

Eight native Streamlit pages, backed only by saved evidence (absent artifacts are
marked missing rather than invented):

| Page | Purpose |
|---|---|
| Overview | study framing, key metrics, disclaimers |
| Risk Prediction | four-field prediction form with research band and model version |
| Explainable AI | SHAP / permutation importance and reference substitution |
| Model Comparison | benchmark table, ROC/PR, confusion matrices, CV evidence |
| Advanced Analytics | reliability curves, thresholds, subgroup tables, summaries |
| What-if Simulator | counterfactual reference exploration |
| Batch Prediction | strict schema validation, 2 MB / 500 rows, in-memory only |
| Reports & Documentation | evidence files and project documentation |

The sidebar exposes a display preference and a selector limited to
checksum- and schema-verified local model artifacts. No patient-level file is
rendered by the dashboard.

### Screenshots

![Research dashboard overview](docs/screenshots/dashboard_overview_desktop.png)

![Research prediction form on desktop](docs/screenshots/dashboard_prediction_desktop.png)

![Research prediction form on a narrow mobile viewport](docs/screenshots/dashboard_prediction_mobile.png)

## Reproducibility

Configuration lives in `configs/model_config.json`; model feature order and
observed support in `configs/inference_schema.json`; dataset checksum and
provenance caveats in `reports/data_quality/data_manifest.json`.

**DVC** stages are declared in `dvc.yaml` (`data_audit` → `benchmark` →
`calibration` → `explainability` → `robustness`). The DVC cache and dataset
pointer are local; **no DVC remote is configured and nothing is pushed.**

```bash
dvc dag
dvc repro data_audit
```

**MLflow** is opt-in and local by default — it logs metrics, parameters,
checksums, metadata, and artifacts to a local SQLite store and does not upload:

```bash
python -m src.pipeline --phase all --mlflow
```

Do not point MLflow at a remote service without explicit authorization.

## Testing and CI

```bash
ruff check api app src tests
python -m pytest -q
```

- **Ruff:** clean across `api app src tests`.
- **Tests:** `41 passed`, `1 failed` in the last local Windows run (103 s). The
  failure is `tests/test_mlflow_tracking.py`, blocked by a Windows temp-file lock
  (`PermissionError: [WinError 32]` on `mlflow.db`) rather than a code defect.
  Re-runs on a Linux environment are expected to clear it, but this has **not**
  been verified here.
- Tests are synthetic and dataset-independent; dataset-specific tests skip when
  the local CSV is absent.
- **GitHub Actions** (`.github/workflows/ci.yml`) lints and tests on
  `ubuntu-latest` with `requirements-ci.txt`; **the hosted workflow has not
  been run from this workspace.**

## Data, privacy, and security

- The source CSV, serialized models, local experiment runs, and the DVC cache are
  **not tracked in Git**; `models/` is mounted read-only in containers.
- No `.env` secrets are committed; only `.env.example` is tracked. A repository
  scan for API keys, tokens, and private keys found none.
- The predictor verifies the model SHA-256 against metadata and requires the
  recorded model-library versions before loading. A checksum detects mismatch but
  is **not a digital signature** — only load artifacts from a trusted source,
  because joblib/pickle deserialization can execute code.
- CORS origins are explicit; the API binds to loopback by default. There is **no
  authentication**, durable rate limiting, key management, or external
  monitoring.
- API metrics retain aggregate counters and fixed probability bins only — no raw
  patient input or row-level predictions are intentionally logged or stored.

Dataset provenance and publication rights are unknown. Do not configure a shared
DVC/MLflow remote or publish data-derived artifacts without reviewing rights,
privacy protections, and authorization.

## Limitations and known issues

- No clinical validation, external/temporal cohort, approved decision thresholds,
  clinical utility assessment, or fairness certification.
- The four selected features are **provisional**; source definitions and
  prediction-time availability remain unverified.
- The held-out split has been evaluated and is **consumed**.
- Docker build and Compose runtime are **unverified**.
- Hosted GitHub Actions has **not** been run; local lint and tests were run.
- No remote DVC or MLflow service is configured.
- `requirements-ci.txt` currently lists `httpx2>=2,<3`, which appears to be a
  typo for `httpx`; it may break `pip install -r requirements-ci.txt` in CI.
  It is left unchanged pending review.
- No `LICENSE` file is declared; treat the repository as research/demonstration
  code only.

## Documentation index

| Document | Contents |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | components, data flow, trust boundaries |
| [`docs/model_card.md`](docs/model_card.md) | intended use, metrics, limitations |
| [`docs/data_dictionary.md`](docs/data_dictionary.md) | inferred schema and unknowns |
| [`docs/final_technical_report.md`](docs/final_technical_report.md) | measured technical report |
| [`docs/implementation_status.md`](docs/implementation_status.md) | feature-by-feature verification matrix |
| [`docs/frontend_audit.md`](docs/frontend_audit.md) | dashboard audit and verification ledger |
| [`docs/upgrade_audit.md`](docs/upgrade_audit.md) | initial repository audit |
| [`reports/model_comparison/benchmark_report.md`](reports/model_comparison/benchmark_report.md) | model benchmark protocol and results |
| [`reports/evaluation/evaluation_report.md`](reports/evaluation/evaluation_report.md) | calibration and threshold evaluation |
| [`reports/robustness/robustness_report.md`](reports/robustness/robustness_report.md) | robustness and subgroup checks |
| [`Final_Report.md`](Final_Report.md) | preserved original project report |

### Preserved original files

The original `heart_failure_project.py`, notebooks, dataset, comparison CSV,
PDFs, and historical artifacts are retained unchanged. Historical metrics are
quoted only as historical claims and were not reproduced under the new protocol.
