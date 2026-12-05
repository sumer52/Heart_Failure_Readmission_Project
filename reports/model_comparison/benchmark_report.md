# Phase 2 — Conservative Feature Model Benchmark

## Scope and protocol

This benchmark uses only the four provisional candidates recorded in `reports/data_quality/feature_eligibility.csv`: `Age`, `Gender`, `Previous_HF_Admissions`, and `Previous_Hospital_Admissions`. Their source definitions and timing are still unverified. All other predictor columns were excluded pending temporal-availability review. This is intentionally not a like-for-like rerun of the historical baseline, which used a broader feature set.

- Dataset fingerprint: `2116b5857acb277f2b2d4c22e63e687e700847f8c660c8ae9d4e135070f739c1`
- Experiment ID: `c13dd3af864af8fc`; all 100 Optuna trials completed across 10 model variants.
- Rows: 12,000; training rows: 9,600; held-out rows: 2,400.
- Split: `stratified_random_independent_rows`; patient IDs are unique in the supplied file, and no timestamps are present.
- Preprocessing: median/mode imputers, numeric scaling where appropriate, and one-hot encoding are inside each model pipeline and are fit only within the current training fold.
- Hyperparameter search: Optuna, 10 bounded trials per estimator, five-fold training-only CV, fixed random seed 42, one worker. Selection uses mean CV ROC-AUC only; the held-out test set does not select models.
- SMOTENC is in the imbalanced-learn pipeline, so resampling is limited to each training fold. It is not applied to validation or test data.
- Reported 95% intervals are percentile intervals from 500 stratified bootstrap resamples of the held-out test data. They quantify internal test-sample uncertainty only.

## Results

All threshold metrics use the default 0.50 cutoff, which is not clinically chosen. Test metrics are provided for descriptive comparison after model selection; small CV differences are not evidence of superiority.

| Model | Best CV ROC-AUC | Test accuracy | Precision | Recall | F1 | Test ROC-AUC (95% CI) | Average precision | Brier | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CatBoost (selected by CV) | 0.8148 | 0.772 | 0.682 | 0.450 | 0.542 | 0.815 (0.797–0.835) | 0.664 | 0.1535 | 1529 / 151 / 396 / 324 |
| HistGradientBoosting | 0.8139 | 0.770 | 0.688 | 0.429 | 0.529 | 0.816 (0.798–0.834) | 0.660 | 0.1536 | 1540 / 140 / 411 / 309 |
| Random Forest | 0.8136 | 0.729 | 0.535 | 0.743 | 0.622 | 0.815 (0.796–0.834) | 0.664 | 0.1769 | 1215 / 465 / 185 / 535 |
| LightGBM | 0.8136 | 0.770 | 0.671 | 0.460 | 0.546 | 0.815 (0.797–0.835) | 0.663 | 0.1535 | 1518 / 162 / 389 / 331 |
| XGBoost | 0.8134 | 0.770 | 0.678 | 0.444 | 0.537 | 0.816 (0.798–0.834) | 0.663 | 0.1535 | 1528 / 152 / 400 / 320 |
| Logistic Regression (class-weighted) | 0.8122 | 0.740 | 0.552 | 0.704 | 0.619 | 0.813 (0.795–0.832) | 0.662 | 0.1763 | 1268 / 412 / 213 / 507 |
| Logistic Regression | 0.8121 | 0.770 | 0.675 | 0.447 | 0.538 | 0.813 (0.795–0.832) | 0.663 | 0.1546 | 1525 / 155 / 398 / 322 |
| Logistic Regression + SMOTENC | 0.8115 | 0.738 | 0.548 | 0.711 | 0.619 | 0.813 (0.795–0.831) | 0.662 | 0.1780 | 1258 / 422 / 208 / 512 |
| Decision Tree | 0.8100 | 0.769 | 0.643 | 0.515 | 0.572 | 0.811 (0.793–0.830) | 0.638 | 0.1549 | 1474 / 206 / 349 / 371 |
| KNN | 0.8025 | 0.771 | 0.676 | 0.453 | 0.542 | 0.799 (0.780–0.820) | 0.641 | 0.1582 | 1524 / 156 / 394 / 326 |

CatBoost was selected by the highest training-only CV ROC-AUC (0.8148); its held-out ROC-AUC was 0.815 (95% bootstrap CI 0.797–0.835), accuracy 0.772, precision 0.682, recall 0.450, F1 0.542, average precision 0.664, and Brier score 0.1535.

Weighted Logistic Regression and Logistic Regression + SMOTENC increased recall at the default cutoff relative to unweighted Logistic Regression, with lower precision. These are threshold-dependent trade-offs, not evidence that the weighted or resampled model is safer or more useful.

## Interpretation and limitations

- The CatBoost and HistGradientBoosting CV ROC-AUC values are close; no superiority claim is supported by this small numerical difference. Their test ROC-AUC intervals overlap.
- The conservative four-feature model performs below the historical all-feature baseline on this split; the feature sets and protocol differ, and this is not a controlled comparison.
- The holdout has now been evaluated and should be treated as consumed. Further model or threshold tuning must use training-only CV/validation, or a new external/temporal dataset.
- Calibration, clinically justified thresholds, external validation, source-level feature timing, and clinical utility have not been established. A Brier score alone is not a calibration analysis.
- Group error counts are descriptive only; no fairness certification or causal explanation is implied.
- This is an educational/research benchmark, not a clinical decision system.

## Reproduction

```bash
python -m src.data.audit --data dataset_12000_records.csv --schema configs/data_schema.json --output-dir reports/data_quality
python -m src.models.benchmark --trials 10 --bootstrap-samples 500
python -m unittest discover -v
```

Optuna trial records and per-run metadata are saved under `outputs/experiments/`; the selected fitted pipeline is saved locally to `models/selected_model.joblib` (ignored by Git by default).
