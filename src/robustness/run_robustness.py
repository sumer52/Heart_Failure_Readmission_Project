"""Evaluate subgroup, missing-input, shift, and bootstrap uncertainty behavior."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)

from src.models.splitting import make_split_plan
from src.robustness.support import assess_input_support, build_support_profile


def _positive_probability(model: Any, X: pd.DataFrame) -> np.ndarray:
    p = model.predict_proba(X)
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Model does not expose positive class 1.")
    return p[:, classes.index(1)]


def _subgroup_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float | int | None]:
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    n_pos, n_neg = tp + fn, tn + fp
    observed = float(y.mean()) if len(y) else np.nan
    mean_probability = float(np.mean(p)) if len(p) else np.nan
    return {
        "N": int(len(y)),
        "Positive_N": int(y.sum()),
        "Negative_N": int(len(y) - y.sum()),
        "Recall": float(tp / n_pos) if n_pos else None,
        "False_Negative_Rate": float(fn / n_pos) if n_pos else None,
        "False_Positive_Rate": float(fp / n_neg) if n_neg else None,
        "Precision": float(tp / (tp + fp)) if tp + fp else None,
        "Brier_Score": float(brier_score_loss(y, p)) if len(y) else None,
        "Observed_Event_Rate": observed,
        "Mean_Predicted_Probability": mean_probability,
        "Calibration_Gap_MeanPredMinusObserved": (
            mean_probability - observed if len(y) else None
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def _subgroup_bootstrap(
    y: np.ndarray,
    p: np.ndarray,
    *,
    groups: np.ndarray | None,
    threshold: float,
    samples: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    grouped = groups is not None and len(pd.unique(groups)) < len(groups)
    metrics = [
        "Recall",
        "False_Negative_Rate",
        "False_Positive_Rate",
        "Precision",
        "Brier_Score",
        "Calibration_Gap_MeanPredMinusObserved",
    ]
    values: dict[str, list[float]] = {key: [] for key in metrics}
    if grouped:
        unique_groups = pd.unique(groups)
        group_rows = {g: np.flatnonzero(groups == g) for g in unique_groups}
    else:
        class_rows = {c: np.flatnonzero(y == c) for c in np.unique(y)}
    attempts = 0
    while attempts < samples:
        attempts += 1
        if grouped:
            chosen = rng.choice(list(group_rows), size=len(group_rows), replace=True)
            indices = np.concatenate([group_rows[g] for g in chosen])
        else:
            indices = np.concatenate(
                [
                    rng.choice(rows, size=len(rows), replace=True)
                    for rows in class_rows.values()
                ]
            )
        if len(np.unique(y[indices])) < 2:
            continue
        result = _subgroup_metrics(y[indices], p[indices], threshold)
        for metric in metrics:
            value = result[metric]
            if value is not None and np.isfinite(value):
                values[metric].append(float(value))
    return {
        "strategy": "patient_group_bootstrap" if grouped else "stratified_row_bootstrap",
        "requested_replicates": samples,
        "metrics": {
            name: {
                "lower_2_5": float(np.quantile(data, 0.025)) if data else None,
                "upper_97_5": float(np.quantile(data, 0.975)) if data else None,
                "valid_replicates": len(data),
            }
            for name, data in values.items()
        },
    }


def _psi(reference_counts: np.ndarray, comparison_counts: np.ndarray) -> float:
    k = len(reference_counts)
    ref = (reference_counts + 0.5) / (reference_counts.sum() + 0.5 * k)
    cmp = (comparison_counts + 0.5) / (comparison_counts.sum() + 0.5 * k)
    return float(np.sum((cmp - ref) * np.log(cmp / ref)))


def _distribution_shift(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for feature in X_train.columns:
        train, test = X_train[feature], X_test[feature]
        if pd.api.types.is_numeric_dtype(train):
            train_num = pd.to_numeric(train, errors="coerce").dropna().to_numpy(float)
            test_num = pd.to_numeric(test, errors="coerce").dropna().to_numpy(float)
            quantiles = np.unique(np.quantile(train_num, np.linspace(0, 1, 11)))
            edges = np.concatenate(([-np.inf], quantiles[1:-1], [np.inf]))
            if len(edges) < 2:
                edges = np.array([-np.inf, np.inf])
            train_counts = np.histogram(train_num, bins=edges)[0]
            test_counts = np.histogram(test_num, bins=edges)[0]
            ks = ks_2samp(train_num, test_num)
            rows.append(
                {
                    "Feature": feature,
                    "Type": "numeric",
                    "Population_Stability_Index": _psi(train_counts, test_counts),
                    "KS_Statistic": float(ks.statistic),
                    "KS_P_Value": float(ks.pvalue),
                    "Train_N": len(train_num),
                    "Evaluation_N": len(test_num),
                }
            )
        else:
            categories = sorted(
                set(train.dropna().astype(str)) | set(test.dropna().astype(str))
            )
            train_counts = np.array([(train.astype(str) == x).sum() for x in categories])
            test_counts = np.array([(test.astype(str) == x).sum() for x in categories])
            rows.append(
                {
                    "Feature": feature,
                    "Type": "categorical",
                    "Population_Stability_Index": _psi(train_counts, test_counts),
                    "KS_Statistic": np.nan,
                    "KS_P_Value": np.nan,
                    "Train_N": len(train),
                    "Evaluation_N": len(test),
                }
            )
    return pd.DataFrame(rows)


def _missingness_stress(
    calibrated_model: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    *,
    threshold: float,
) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    baseline_p = _positive_probability(calibrated_model, X_test)
    for level in (0.0, 0.05, 0.10, 0.20):
        scenario = X_test.copy()
        if level:
            cell_count = scenario.shape[0] * scenario.shape[1]
            mask_count = int(round(cell_count * level))
            flat = rng.choice(cell_count, size=mask_count, replace=False)
            row_index, col_index = np.unravel_index(flat, scenario.shape)
            for row, col in zip(row_index, col_index):
                scenario.iat[row, col] = np.nan
        probability = baseline_p if level == 0 else _positive_probability(calibrated_model, scenario)
        pred = probability >= threshold
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "Scenario": "Baseline" if level == 0 else f"Hypothetical MCAR {level:.0%} cells",
                "Masked_Cell_Fraction": level,
                "Masked_Cell_Count": int(round(X_test.shape[0] * X_test.shape[1] * level)),
                "Accuracy": float(np.mean(pred == y_test)),
                "Precision": float(tp / (tp + fp)) if tp + fp else 0.0,
                "Recall": float(tp / (tp + fn)) if tp + fn else 0.0,
                "ROC_AUC": float(roc_auc_score(y_test, probability)),
                "Average_Precision": float(average_precision_score(y_test, probability)),
                "Brier_Score": float(brier_score_loss(y_test, probability)),
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
                "Limitation": "Synthetic MCAR stress test; real missingness mechanism is unknown.",
            }
        )
    return pd.DataFrame(rows)


def _bootstrap_prediction_uncertainty(
    base_model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    *,
    groups: np.ndarray | None,
    ensemble_size: int,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    y_values = y_train.to_numpy()
    if groups is not None and len(pd.unique(groups)) < len(groups):
        unique_groups = pd.unique(groups)
        group_indices = {g: np.flatnonzero(groups == g) for g in unique_groups}
    else:
        unique_groups = None
        class_indices = {label: np.flatnonzero(y_values == label) for label in np.unique(y_values)}
    probabilities = []
    for iteration in range(ensemble_size):
        if unique_groups is not None:
            chosen = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            indices = np.concatenate([group_indices[g] for g in chosen])
        else:
            indices = np.concatenate(
                [
                    rng.choice(rows, size=len(rows), replace=True)
                    for rows in class_indices.values()
                ]
            )
        estimator = clone(base_model)
        if hasattr(estimator, "named_steps") and "model" in estimator.named_steps:
            fitted_model = estimator.named_steps["model"]
            params = fitted_model.get_params(deep=False)
            if "random_seed" in params:
                fitted_model.set_params(random_seed=seed + iteration)
            elif "random_state" in params:
                fitted_model.set_params(random_state=seed + iteration)
        estimator.fit(X_train.iloc[indices], y_train.iloc[indices])
        probabilities.append(_positive_probability(estimator, X_test))
    matrix = np.vstack(probabilities)
    lower, upper = np.quantile(matrix, [0.025, 0.975], axis=0)
    standard_deviation = matrix.std(axis=0, ddof=1) if ensemble_size > 1 else np.zeros(matrix.shape[1])
    return {
        "method": "training bootstrap ensemble of uncalibrated base model",
        "ensemble_size": int(ensemble_size),
        "sampling": "stratified row bootstrap" if unique_groups is None else "patient-group bootstrap",
        "mean_test_probability_std_across_cases": float(standard_deviation.mean()),
        "median_test_probability_std_across_cases": float(np.median(standard_deviation)),
        "p95_test_probability_std_across_cases": float(np.quantile(standard_deviation, 0.95)),
        "mean_95_percent_interval_width": float(np.mean(upper - lower)),
        "fraction_intervals_crossing_0_50": float(np.mean((lower <= 0.5) & (upper >= 0.5))),
        "warning": (
            "Bootstrap spread is model/training-sample uncertainty, not a calibrated "
            "probability interval or an individual clinical certainty measure."
        ),
    }


def run_robustness(root: str | Path, *, ensemble_size: int = 20, bootstrap_samples: int = 500) -> dict[str, Any]:
    root = Path(root)
    fairness_dir = root / "reports" / "fairness"
    robustness_dir = root / "reports" / "robustness"
    fairness_dir.mkdir(parents=True, exist_ok=True)
    robustness_dir.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((root / "models/model_metadata.json").read_text())
    calibrated_metadata = json.loads((root / "models/calibrated_model_metadata.json").read_text())
    schema = json.loads((root / "configs/data_schema.json").read_text())
    frame = pd.read_csv(root / "dataset_12000_records.csv")
    features = metadata["feature_names_in_order"]
    target = schema["target"]
    identifier = schema.get("identifier")
    X = frame[features].copy()
    y = pd.to_numeric(frame[target], errors="raise").astype(int)
    patient_ids = frame[identifier] if identifier and identifier in frame else None
    timestamp_columns = [
        name for name in frame.columns
        if any(term in name.lower() for term in ("date", "timestamp", "datetime"))
    ]
    time_values = (
        pd.to_datetime(frame[timestamp_columns[0]], errors="coerce")
        if timestamp_columns
        else None
    )
    split = make_split_plan(
        X,
        y,
        patient_ids=patient_ids,
        time_values=time_values,
        test_size=float(metadata["test_size"]),
        random_state=int(metadata["random_state"]),
        n_splits=int(metadata.get("cv_folds", 5)),
    )
    X_train = X.iloc[split.train_positions].copy()
    X_test = X.iloc[split.test_positions].copy()
    y_train = y.iloc[split.train_positions].reset_index(drop=True)
    y_test = y.iloc[split.test_positions].to_numpy()
    groups_test = split.groups[split.test_positions] if split.groups is not None else None
    groups_train = split.groups[split.train_positions] if split.groups is not None else None
    threshold = float(calibrated_metadata["threshold"])
    calibrated_model = joblib.load(root / "models/calibrated_selected_model.joblib")
    base_model = joblib.load(root / "models/selected_model.joblib")
    test_probability = _positive_probability(calibrated_model, X_test)

    subgroup_definitions: list[tuple[str, pd.Series]] = []
    if "Gender" in X_test:
        subgroup_definitions.append(("Gender", X_test["Gender"].reset_index(drop=True)))
    if "Age" in X_test:
        quantiles = np.unique(X_train["Age"].quantile([0, 0.25, 0.50, 0.75, 1]).to_numpy())
        if len(quantiles) >= 3:
            labels = [f"Age band {i + 1}" for i in range(len(quantiles) - 1)]
            age_group = pd.cut(
                pd.to_numeric(X_test["Age"], errors="coerce"),
                bins=quantiles,
                labels=labels,
                include_lowest=True,
                duplicates="drop",
            ).astype("string").fillna("Outside training range")
            subgroup_definitions.append(("Age_quantiles_from_training", age_group.reset_index(drop=True)))
    subgroup_rows, interval_rows = [], []
    for definition, group_values in subgroup_definitions:
        for value in sorted(group_values.astype(str).unique()):
            mask = group_values.astype(str).to_numpy() == value
            y_sub, p_sub = y_test[mask], test_probability[mask]
            result = _subgroup_metrics(y_sub, p_sub, threshold)
            subgroup_rows.append(
                {
                    "Grouping": definition,
                    "Group": value,
                    "Threshold": threshold,
                    **result,
                    "Interpretation": "Descriptive subgroup evaluation; not a fairness certification.",
                }
            )
            group_sub = groups_test[mask] if groups_test is not None else None
            intervals = _subgroup_bootstrap(
                y_sub,
                p_sub,
                groups=group_sub,
                threshold=threshold,
                samples=bootstrap_samples,
            )
            for metric, ci in intervals["metrics"].items():
                interval_rows.append(
                    {
                        "Grouping": definition,
                        "Group": value,
                        "Metric": metric,
                        "CI_Lower_2_5": ci["lower_2_5"],
                        "CI_Upper_97_5": ci["upper_97_5"],
                        "Valid_Replicates": ci["valid_replicates"],
                        "Bootstrap": intervals["strategy"],
                    }
                )
    pd.DataFrame(subgroup_rows).to_csv(fairness_dir / "subgroup_metrics.csv", index=False)
    pd.DataFrame(interval_rows).to_csv(fairness_dir / "subgroup_bootstrap_intervals.csv", index=False)

    missingness = _missingness_stress(
        calibrated_model,
        X_test,
        y_test,
        threshold=threshold,
    )
    missingness.to_csv(robustness_dir / "missingness_stress_test.csv", index=False)

    shift = _distribution_shift(X_train, X_test)
    shift.to_csv(robustness_dir / "distribution_shift_indicators.csv", index=False)
    support = build_support_profile(X_train)
    (robustness_dir / "empirical_input_support.json").write_text(
        json.dumps(support, indent=2), encoding="utf-8"
    )
    support_report = assess_input_support(X_test, support)
    (robustness_dir / "test_input_support_summary.json").write_text(
        json.dumps(support_report, indent=2), encoding="utf-8"
    )

    uncertainty = _bootstrap_prediction_uncertainty(
        base_model,
        X_train,
        y_train,
        X_test,
        groups=groups_train,
        ensemble_size=ensemble_size,
    )
    (robustness_dir / "bootstrap_uncertainty_summary.json").write_text(
        json.dumps(uncertainty, indent=2), encoding="utf-8"
    )
    summary = {
        "split_strategy": split.strategy,
        "subgroup_count": len(subgroup_rows),
        "fairness_status": "descriptive subgroup evaluation completed; no fairness certification",
        "missingness_scenarios": missingness[
            ["Scenario", "ROC_AUC", "Brier_Score", "Recall"]
        ].to_dict(orient="records"),
        "distribution_shift_fields": int(len(shift)),
        "ood_support_warnings": support_report["warnings"],
        "bootstrap_uncertainty": uncertainty,
        "limitations": (
            "Random holdout comparisons are internal only. MCAR masking is hypothetical; "
            "real missingness mechanisms and deployment drift are unknown. Bootstrap spread "
            "is not a calibrated probability interval."
        ),
    }
    (robustness_dir / "robustness_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(root))
    parser.add_argument("--ensemble-size", type=int, default=20)
    parser.add_argument("--bootstrap-samples", type=int, default=500)
    args = parser.parse_args(argv)
    if args.ensemble_size < 2 or args.bootstrap_samples < 50:
        parser.error("--ensemble-size must be >= 2 and --bootstrap-samples >= 50.")
    try:
        result = run_robustness(
            args.root,
            ensemble_size=args.ensemble_size,
            bootstrap_samples=args.bootstrap_samples,
        )
    except Exception as exc:
        print(f"Robustness analysis failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())