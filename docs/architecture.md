# Architecture and data flow

## Scope

This repository is an educational/research prototype, not a clinically
validated medical device or clinical decision-support system. It has no
external validation cohort, temporal evaluation set, source data dictionary,
production traffic, or approved decision thresholds.

## Components

```text
Local source CSV
  ├── src/data/audit.py -> inferred schema, validation, quality/EDA reports,
  │                         SHA-256 manifest, feature eligibility register
  ├── src/models/benchmark.py -> conservative feature subset, split planning,
  │                               fold-local preprocessing/resampling, Optuna CV,
  │                               bootstrap holdout metrics, model artifact
  ├── src/evaluation/calibration.py -> train-only cross-fitted calibration and
  │                                    validation threshold/risk band analysis
  ├── src/evaluation/curves.py -> fixed holdout ROC / PR coordinate files
  ├── src/explainability/ -> SHAP, native and permutation importance, PDP/ICE
  └── src/robustness/ -> subgroup, MCAR stress, distribution indicators,
                         empirical input support, training bootstrap spread

Serialized, locally generated artifacts + inference schema
  ├── api/ -> strict Pydantic contracts, checksum/version checked loader,
  │           single/batch endpoints, bounded request handling
  ├── app/ -> Streamlit reports and synthetic-only demo; batch CSV held in memory
  └── src/monitoring/ -> process-local aggregate counts, latency, probability bins,
                        and support-warning totals; no raw rows/features
```

## Split and leakage policy

`src/models/splitting.py` selects temporal splitting when reliable time values
are explicitly supplied, patient-grouped splitting when identifiers repeat,
and stratified row splitting for independent records. It fails closed if
repeated patient groups and timestamps coexist without a combined policy. The
supplied dataset has unique `Patient_ID` values and no timestamp/encounter field;
therefore the benchmark used a seeded stratified random split and five-fold
stratified CV. This does not establish the upstream records are independent.

The primary model uses four provisional features selected by names and the
feature-eligibility register. Preprocessing is fitted inside each CV fold; the
optional SMOTENC workflow also resides inside the training pipeline. The test
partition is not used for Optuna selection or threshold selection. It has been
consumed for evaluation and must not be reused for additional tuning.

## Trust and privacy boundaries

- Dataset, models, MLflow local files, DVC cache, and outputs are excluded from
  Git by default; containers do not copy the source dataset or model file.
- Container inference mounts artifacts read-only. `Predictor` checks the model
  SHA-256 against metadata and requires the recorded model-library versions
  before loading. A checksum detects mismatches but is **not a digital signature**;
  only load artifacts from a trusted source because joblib/pickle deserialization
  can execute code.
- API models reject identifiers, target labels, extra fields, invalid categories,
  negative numeric values, and malformed records. The batch UI enforces a 2 MB /
  500-row cap and does not persist uploaded files.
- CORS is explicit and loopback defaults are used. A process-local global rate
  cap is a demo guard only. Production would need an authenticated gateway,
  durable rate controls, monitoring and security review.
- API metrics retain aggregate counters and fixed probability bins only; no raw
  patient input or row-level predictions are intentionally logged or stored.
- No cloud deployment, external API, GitHub push, DVC push, or remote MLflow
  tracking is performed by this project.

## Reproducibility and artifacts

The command-line entry point is `python -m src.pipeline`. Configuration lives in
`configs/model_config.json`; model feature order and observed support are
recorded in `configs/inference_schema.json`; dataset checksum and provenance
caveats are written to `reports/data_quality/data_manifest.json`. MLflow is
optional and local by default. `dvc.yaml` declares stages but no DVC remote is
configured, and no dataset content is pushed.

## Operational limitations

There is no authentication, secure session management, external monitoring,
production-grade rate limiting, service-level objective, key management,
secrets integration, or clinical workflow. The outputs are intended for local
engineering demonstration only. See `docs/model_card.md` and
`docs/implementation_status.md` for limitations and feature-level status.
