# Internal robustness and support checks

> Research-only stress tests. These checks do not establish clinical input
> validity, real-world drift detection, or reliable individual-level certainty.

## Missing-input stress

A calibrated selected model was evaluated on the same 2,400-row internal
holdout. Feature cells were independently masked under hypothetical MCAR
scenarios and passed through the fitted preprocessing pipeline. This is a
sensitivity test, not an estimate of actual missingness.

| Scenario | ROC-AUC | Brier | Recall at 0.50 |
|---|---:|---:|---:|
| No synthetic masking | 0.8143 | 0.1541 | 0.4750 |
| 5% of feature cells masked | 0.8062 | 0.1566 | 0.4472 |
| 10% masked | 0.8022 | 0.1594 | 0.4083 |
| 20% masked | 0.7781 | 0.1685 | 0.3458 |

## Train/holdout distribution indicators

Four eligible inputs were compared between the 9,600-row training partition and
2,400-row holdout. PSI values were 0.0000–0.0031; numeric-feature KS p-values
were 0.7406–1.0000. The partitions are from the same source and random split;
this is not evidence against temporal or external distribution shift.

## Empirical support and bootstrap spread

The holdout contained values outside the training 1st–99th percentile ranges
for Age (48 rows), Previous_HF_Admissions (8), and
Previous_Hospital_Admissions (6). These are empirical support warnings only,
not invalid-value findings or clinical range checks.

Twenty stratified row-bootstrap refits of the uncalibrated base model produced
mean per-case probability standard deviation 0.0197 (median 0.0171, 95th
percentile 0.0422); mean 95% interval width was 0.0657, and 7.9% of intervals
crossed 0.50. This spread reflects resampling/training variability; it is not a
calibrated probability interval and does not quantify an individual's clinical
certainty.

## Limits

- Only a random internal holdout was available; no temporal/external evaluation.
- Synthetic masking assumes MCAR and does not reproduce real missingness.
- No production requests or deployment monitoring stream exists.
- Bootstrap rows assume independence; unique identifiers in this snapshot do
  not prove that the upstream sampling process was independent.

See `missingness_stress_test.csv`, `distribution_shift_indicators.csv`,
`test_input_support_summary.json`, and `bootstrap_uncertainty_summary.json` for
the machine-readable evidence.
