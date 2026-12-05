# Descriptive subgroup evaluation

> Educational/research analysis only. This is not a fairness certification,
> clinical validation, or evidence of equitable performance in deployment.

## Protocol

The report uses the same 2,400-row internal random holdout and calibrated
research artifact described in `docs/model_card.md`. The demonstration
threshold is 0.50. Gender is used as encoded in the supplied data. Age bands
are quartiles derived from the training split. Subgroup intervals use 500
stratified row-bootstrap replicates; no patient grouping is supported by the
available dataset audit. Groups and cutoffs are exploratory, not protected
class definitions or recommended policy.

## Measured subgroup metrics

| Grouping | Group | n | Positive n | Recall | FNR | FPR | Precision | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gender | Female | 1,013 | 313 | 0.441 | 0.559 | 0.093 | 0.680 | 0.158 |
| Gender | Male | 1,387 | 407 | 0.501 | 0.499 | 0.105 | 0.664 | 0.152 |
| Age band 1 | training-derived | 657 | 116 | 0.207 | 0.793 | 0.015 | 0.750 | 0.115 |
| Age band 2 | training-derived | 567 | 116 | 0.353 | 0.647 | 0.058 | 0.612 | 0.130 |
| Age band 3 | training-derived | 612 | 224 | 0.460 | 0.540 | 0.126 | 0.678 | 0.183 |
| Age band 4 | training-derived | 564 | 264 | 0.659 | 0.341 | 0.283 | 0.672 | 0.193 |

For gender, 95% bootstrap intervals for recall were 0.387–0.498 (female) and
0.455–0.553 (male). Age-band recall intervals were 0.138–0.276, 0.271–0.440,
0.397–0.525, and 0.602–0.716 in band order. The observed variation is
important for follow-up; this descriptive holdout analysis alone does not
identify causes or establish fairness.

## Limits and next steps

- The dataset's meaning, collection process, demographics, and subgroup
  appropriateness are undocumented.
- Small-to-moderate subgroup samples produce uncertainty; the bootstrap resamples
  rows and does not account for unobserved patient clustering.
- No fairness objective, stakeholder-defined harm model, intersectional review,
  external cohort, or deployment evaluation has been specified.
- Do not use subgroup results to make real-patient decisions or to claim parity.

Machine-readable metrics and intervals are in `subgroup_metrics.csv` and
`subgroup_bootstrap_intervals.csv`.
