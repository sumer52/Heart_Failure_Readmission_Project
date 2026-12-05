# Phase 3 — Explainability Audit

## Methods

The selected CatBoost pipeline was explained with SHAP TreeExplainer using a deterministic background sample from training data. One-hot encoded contributions are summed back to the four raw input features. Global values are mean absolute SHAP in the tree model output space (typically log-odds for this binary model). The saved local example is a constructed training-median/mode profile, not an observed person; raw feature values and identifiers are not stored in the report.

Permutation importance is measured on the already-consumed holdout and is explicitly exploratory. Native importance, permutation importance, and SHAP answer different model-dependent questions; none is causal evidence. PDP/ICE plots are conditional summaries, not intervention effects.

## Measured global SHAP summary

| Feature | Mean absolute SHAP | Mean signed SHAP |
|---|---:|---:|
| Previous_Hospital_Admissions | 0.7640 | -0.0875 |
| Previous_HF_Admissions | 0.3744 | -0.0228 |
| Age | 0.2458 | 0.0231 |
| Gender | 0.0201 | 0.0004 |

Across 3 repeated training seeds, pairwise Spearman correlations of the global importance ranks were 1.0, 1.0, 1.0. This is a small four-feature stability check and does not establish robust explanations.

## Files

- `shap_global_importance.csv`, `shap_summary.png` — global SHAP summary.
- `local_reference_explanation.json` — local attribution for a constructed marginal median/mode profile only.
- `model_native_importance.csv`, `permutation_importance.csv`, `feature_importance_comparison.csv` — different importance definitions side by side.
- `pdp_ice.png` — training-set partial dependence and ICE for supported numeric features.
- `stability_importance_by_seed.csv`, `explanation_stability.json` — repeated-fit rank stability.

Feature contributions describe the fitted model and selected background; they do not establish causation, clinical meaning, or individual certainty. Features are still provisional pending source timing review.
