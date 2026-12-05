# Phase 4 — Calibration, Thresholds, Risk Bands, and Decision Curves

## Calibration protocol

Calibration method comparison used nested cross-fitted probabilities generated only from the 9,600-row training partition. Sigmoid and isotonic candidates were fit without using the held-out labels; the method with the lower cross-fitted training Brier score was selected. The final calibrated pipeline was then fit on training data and evaluated on the 2,400-row holdout. The model hyperparameters had already been selected by training CV, so calibration-method comparisons are still exploratory rather than a fully nested end-to-end estimate.

| Method | Training OOF Brier | Test Brier | Test intercept | Test slope | Test ROC-AUC | Test precision | Test recall | Test F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sigmoid | 0.15214 | 0.15529 | -0.034 | 0.973 | 0.815 | 0.680 | 0.460 | 0.548 |
| isotonic (selected on OOF Brier) | 0.15160 | 0.15413 | -0.067 | 0.936 | 0.814 | 0.671 | 0.475 | 0.556 |

The uncalibrated CatBoost holdout Brier score was 0.15350. The selected isotonic model had test Brier 0.15413, so calibration did **not** improve Brier score on this holdout. Calibration plots and intercept/slope are descriptive, not proof of future calibration.

## Threshold analysis

Thresholds were selected only from cross-fitted training probabilities for hypothetical objectives. The test table below evaluates those validation-selected cutoffs; it was not used to choose them.

| Validation objective | Threshold | Test precision | Test recall | Test specificity | Test F1 | Test flagged rate |
|---|---:|---:|---:|---:|---:|---:|
| validation_max_f1 | 0.314 | 0.549 | 0.714 | 0.749 | 0.621 | 39.0% |
| validation_recall_objective | 0.200 | 0.478 | 0.846 | 0.605 | 0.611 | 53.0% |
| validation_capacity_objective | 0.550 | 0.724 | 0.375 | 0.939 | 0.494 | 15.5% |

At the validation-selected maximum-F1 threshold (0.314), test recall was 0.714 and precision 0.549. A hypothetical validation recall constraint of at least 0.80 selected 0.20; test recall was 0.846 with precision 0.478 and a 53.0% flagged rate. A hypothetical maximum-20%-flag-rate objective selected 0.55; test flagged rate was 15.5% and recall 0.375. These trade-offs are not clinical recommendations.

## Research-only risk bands

Lower/intermediate/higher bands use the 33rd and 67th percentiles of cross-fitted calibrated training probabilities (0.14190 and 0.37812). On the test set the sample counts and observed rates were:

| Band | Test N | Test observed event rate | Test mean probability |
|---|---:|---:|---:|
| Lower predicted risk | 661 | 0.051 | 0.062 |
| Intermediate predicted risk | 917 | 0.227 | 0.222 |
| Higher predicted risk | 822 | 0.582 | 0.589 |

These are empirical quantile groups for demonstration only; boundaries are not approved clinical thresholds and may shift across samples.

## Decision-curve analysis

Decision-curve net benefit was computed on the held-out set across threshold probabilities 0.01–0.50 and compared with treat-all/treat-none strategies. The threshold probability encodes an implicit benefit/harm trade-off. No clinically plausible threshold range, treatment effect, or resource/cost assumption was supplied, so the curve is exploratory and does not establish clinical utility.

## Limitations

- The same internal holdout has already been used for the Phase 2 model report; it is consumed and not suitable for further tuning.
- No external, temporal, or prospective validation is available.
- Calibration methods were selected using training-only cross-fitted Brier scores, but model hyperparameters had previously been selected on the same overall training partition.
- The current data do not support clinical thresholds or validated risk categories.
- See `docs/model_card.md` for prohibited use, provenance, performance, fairness status, and remaining validation gaps.
