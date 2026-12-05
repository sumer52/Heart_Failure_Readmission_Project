# Heart Failure 30-Day Readmission Prediction

A reproducible, research-only machine-learning engineering project built around
the supplied `Readmitted_30_Days` label. The original project and historical
reports remain in place; the upgraded workflows add conservative feature
eligibility, leakage-aware evaluation, calibration, explainability, robustness
checks, a Streamlit dashboard, a FastAPI service, and reproducibility tooling.

> **Research-only notice:** For educational and research demonstration only.
> Not for clinical decision-making. Do not use for diagnosis, triage, treatment,
> discharge, care planning, or decisions about real people. Do not enter real
> patient data. The supplied dataset's source, license, sampling frame, feature
> semantics, and measurement timing are unverified.

## Results and interpretation

The new conservative benchmark uses four provisional inputs only:
`Age`, `Gender`, `Previous_HF_Admissions`, and
`Previous_Hospital_Admissions`. CatBoost was selected by five-fold training-only
CV (mean ROC-AUC 0.8148 after 10 bounded trials per model). On the internal
2,400-row holdout, the uncalibrated model had ROC-AUC 0.8154 (95% bootstrap CI
0.7970–0.8345), accuracy 0.7721, precision 0.6821, recall 0.4500, F1 0.5423,
average precision 0.6641, and Brier score 0.1535. The calibrated isotonic model
had holdout ROC-AUC 0.8143 and Brier score 0.1541; calibration did **not**
improve the holdout Brier score.

These new numbers are **not comparable** to the historical all-feature baseline
(89.50% accuracy and 0.956 ROC-AUC) because the new conservative model excludes
features with unverified prediction-time availability. Historical output files
are preserved and were not substituted for the new experiment evidence. Full
results and limitations are in [`reports/model_comparison/benchmark_report.md`](reports/model_comparison/benchmark_report.md),
[`reports/evaluation/evaluation_report.md`](reports/evaluation/evaluation_report.md),
and [`docs/model_card.md`](docs/model_card.md).

## Current status

- Phases 1–7: implemented, with tests and local app/API smoke checks.
- Phase 8: pipeline, optional MLflow, DVC stages, Docker files, CI workflow, and
  aggregate-only monitoring are present. The DVC audit stage and synthetic local
  MLflow contract passed; Docker build and hosted GitHub Actions remain unverified.
  No remote DVC/MLflow service is configured.
- Phase 9: the earlier project baseline reported 30 passing tests. After the
  frontend refresh, the current full suite reports 41 passed and 1 optional
  MLflow test skipped; Ruff and compile checks pass.
- Phase 10: documentation/reporting included; full clean-environment reproduction
  and external validation remain outstanding.

The Streamlit frontend has since been refreshed as eight native pages: Overview,
Risk Prediction, Explainable AI, Model Comparison, Advanced Analytics, What-if
Simulator, Batch Prediction, and Reports & Documentation. Read
[`docs/frontend_audit.md`](docs/frontend_audit.md) for the verified pre-refresh
schema/artifact audit and frontend verification ledger. The dashboard uses saved
evidence only and marks absent artifacts rather than inventing results.

See [`docs/implementation_status.md`](docs/implementation_status.md) for a
feature-by-feature implementation and verification matrix, and
[`docs/upgrade_audit.md`](docs/upgrade_audit.md) for the initial repository audit.

## Architecture

```text
src/data/                 schema checks, quality audit, leakage register
src/features/             explicitly supported research feature helpers
src/models/                split policy, nested fold preprocessing, Optuna benchmark
src/evaluation/            cross-fitted calibration, thresholds, DCA, curves
src/explainability/        SHAP, permutation/native importance, PDP/ICE, stability
src/robustness/            subgroup, missingness, shift, support and bootstrap checks
src/monitoring/            aggregate process-local API telemetry only
api/                       strict FastAPI schemas, safe artifact loader, endpoints
app/                       Streamlit research dashboard and in-memory batch flow
configs/                   inferred reference schema, inference schema, model config
reports/                    measured evidence and descriptive technical reports
models/                     locally generated artifacts; intentionally git-ignored
```

See [`docs/architecture.md`](docs/architecture.md) for data flow and trust boundaries.

### Dashboard screenshots

![Research dashboard overview](docs/screenshots/dashboard_overview_desktop.png)

![Research prediction form on desktop](docs/screenshots/dashboard_prediction_desktop.png)

![Research prediction form on a narrow mobile viewport](docs/screenshots/dashboard_prediction_mobile.png)

## Data and privacy

The source CSV, serialized models, local experiment runs, and DVC cache are not
tracked in Git by default. Dataset provenance and publication rights are
unknown. The repository includes a local DVC pipeline definition and SHA-256
manifest generation; it has **no configured DVC remote**. Do not configure a
shared remote or publish data-derived model artifacts without reviewing rights,
privacy protections, and authorization. The containers intentionally exclude
the source CSV and mount model artifacts read-only from the local `models/`
directory.

All features are provisional until source-owner confirmation of meaning and
availability at the intended prediction time. See
[`reports/data_quality/feature_eligibility.csv`](reports/data_quality/feature_eligibility.csv)
and [`docs/data_dictionary.md`](docs/data_dictionary.md).

## Setup

Tested on Python 3.13. The full research environment installs optional boosting,
explainability, calibration, MLOps, and testing tools:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements-runtime.txt` pins the currently generated model's serving
versions and includes Plotly for interactive dashboard charts.
`requirements-ci.txt` is intentionally lighter and excludes private data and
full model-training dependencies.

## Reproducible workflow

Start with data validation:

```bash
python -m src.pipeline --phase validate
```

The full default workflow runs data audit, model benchmarking, calibration and
threshold evaluation, ROC/PR curve export, explainability, and robustness. It
can take substantially longer than a unit-test run:

```bash
python -m src.pipeline --phase all --trials 10 --bootstrap-samples 500
```

Training uses a fixed seed, training-only CV for model selection, and a single
held-out split for descriptive evaluation. The holdout has already been used;
do not reuse it for further tuning. Opt-in local MLflow tracking:

```bash
python -m src.pipeline --phase all --mlflow
```

This logs metrics, parameters, checksums, metadata, and model/evidence artifacts
to a local SQLite tracking database (`mlflow.db`) and local artifact directory by default. It does not upload records. Do
not point MLflow at a remote service without explicit rights and authorization.

DVC is configured in `dvc.yaml`; initialize locally if needed, and inspect the
plan before execution:

```bash
dvc init --no-scm                 # if the project is not in Git
# No remote is configured by default; do not run dvc push without approval.
dvc dag
dvc repro data_audit
```

A local DVC pointer (`dataset_12000_records.csv.dvc`) and cache were created;
no remote is configured and nothing was pushed. A checksum is also recorded in
`reports/data_quality/data_manifest.json`. Local experiment files and generated
models are ignored by Git. The DVC graph and a data-audit dry run were checked;
full DVC model stages were not executed again.

## Run the dashboard and API

Dashboard (local interface):

```bash
streamlit run app/streamlit_app.py
```

The app uses Streamlit's supported multipage navigation. Its sidebar contains
the display preference and a selector limited to checksum- and schema-verified
local model artifacts. Batch upload is limited to 2 MB and 500 rows; no
patient-level dataset file is rendered by the dashboard.

API (separate terminal):

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Available endpoints: `GET /health`, `GET /model/info`, `POST /predict`,
`POST /predict/batch`, and aggregate-only `GET /metrics`. Interactive API docs
are available at `/docs` on the local server.

Example single request using **synthetic demonstration values only**:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"Age":65,"Gender":"Female","Previous_HF_Admissions":1,"Previous_Hospital_Admissions":2}'
```

Input features must match the model schema exactly; identifiers and target
columns are rejected. Batch inference accepts at most 500 rows and the API
limits request bodies. Numeric validation uses non-negative type constraints
and empirical support warnings—not clinical ranges. Inference explanations are
one-feature-at-a-time reference substitutions, not SHAP or causal evidence.
The process-local rate limit and aggregate telemetry are suitable only for a
local research demo, not a production security perimeter.

## Containerized local run

After the local training workflow has created `models/` and its metadata:

```bash
docker compose up --build
```

Services bind only to loopback by default: API `127.0.0.1:8000`, dashboard
`127.0.0.1:8501`. The model, config, and aggregate report directories mount
read-only. The Docker build and Compose deployment were not executed in this
workspace because Docker availability was not established; treat them as
unverified until built and smoke-tested in a Docker-enabled environment.

## Tests and CI

```bash
python -m ruff check api app src tests
python -m pytest -q
```

GitHub Actions uses `requirements-ci.txt`, synthetic tests, and does not require
the dataset, model-training jobs, secrets, or a remote service. Dataset-specific
tests skip when the local dataset is absent. Local verification most recently
reported **30 passed** and `ruff` clean, with three dependency deprecation warnings.
GitHub Actions itself has not been run from this workspace.

## Preserved original files

The original `heart_failure_project.py`, notebooks, dataset, reports, comparison
CSV, and historical artifacts are retained. The original project remains
available separately from the new conservative model pipeline. Historical
metrics are quoted only as historical claims; they have not been independently
recreated under the new protocol.
