"""Cross-fitted probability calibration and validation-based threshold analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.models.splitting import RANDOM_STATE, make_split_plan


def _inner_cv(
    y: pd.Series,
    groups: np.ndarray | None,
    *,
    seed: int,
    folds: int = 3,
) -> Any:
    if groups is not None and len(pd.unique(groups)) < len(groups):
        splitter = StratifiedGroupKFold(
            n_splits=folds, shuffle=True, random_state=seed
        )
        return list(splitter.split(np.zeros(len(y)), y, groups))
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y))


def _fit_calibrator(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    method: str,
    groups: np.ndarray | None,
    seed: int,
) -> CalibratedClassifierCV:
    calibrator = CalibratedClassifierCV(
        estimator=clone(estimator),
        method=method,
        cv=_inner_cv(y, groups, seed=seed),
        ensemble=False,
    )
    calibrator.fit(X, y)
    return calibrator


def _positive_probability(model: Any, X: pd.DataFrame) -> np.ndarray:
    probability = model.predict_proba(X)
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Calibrated model does not expose positive class 1.")
    return probability[:, classes.index(1)]


def _metrics(y: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, Any]:
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "brier_score": float(brier_score_loss(y, probability)),
        "predicted_positive_rate": float(prediction.mean()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _calibration_slope_intercept(y: np.ndarray, probability: np.ndarray) -> tuple[float, float]:
    clipped = np.clip(probability, 1e-6, 1 - 1e-6)
    logit = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    model = LogisticRegression(
        C=1e6,
        solver="lbfgs",
        max_iter=2000,
        random_state=RANDOM_STATE,
    )
    model.fit(logit, y)
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def _threshold_table(
    y: np.ndarray,
    probability: np.ndarray,
    thresholds: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for threshold in thresholds:
        rows.append(_metrics(y, probability, float(threshold)))
    return pd.DataFrame(rows)


def _recommend_thresholds(table: pd.DataFrame) -> dict[str, Any]:
    f1_row = table.sort_values(
        ["f1", "precision", "threshold"],
        ascending=[False, False, False],
    ).iloc[0]
    recall_feasible = table[table["recall"] >= 0.80]
    if len(recall_feasible):
        recall_row = recall_feasible.sort_values(
            ["precision", "threshold"], ascending=[False, False]
        ).iloc[0]
        recall_objective: dict[str, Any] | None = {
            "name": "hypothetical_recall_at_least_0.80",
            "status": "candidate_found",
            "threshold": float(recall_row["threshold"]),
            "validation_recall": float(recall_row["recall"]),
            "validation_precision": float(recall_row["precision"]),
        }
    else:
        recall_objective = {
            "name": "hypothetical_recall_at_least_0.80",
            "status": "not_met_on_validation_grid",
            "threshold": None,
        }
    capacity_feasible = table[table["predicted_positive_rate"] <= 0.20]
    capacity_row = (
        capacity_feasible.sort_values("recall", ascending=False).iloc[0]
        if len(capacity_feasible)
        else None
    )
    return {
        "threshold_maximizing_validation_f1": {
            "name": "hypothetical_maximum_F1",
            "threshold": float(f1_row["threshold"]),
            "validation_f1": float(f1_row["f1"]),
            "validation_precision": float(f1_row["precision"]),
            "validation_recall": float(f1_row["recall"]),
        },
        "recall_objective": recall_objective,
        "capacity_objective": (
            {
                "name": "hypothetical_max_20_percent_flag_rate",
                "threshold": float(capacity_row["threshold"]),
                "validation_flag_rate": float(capacity_row["predicted_positive_rate"]),
                "validation_recall": float(capacity_row["recall"]),
            }
            if capacity_row is not None
            else {
                "name": "hypothetical_max_20_percent_flag_rate",
                "status": "not_met_on_validation_grid",
            }
        ),
        "warning": (
            "These are research threshold examples based on cross-fitted training "
            "predictions, not clinically approved cutoffs or recommendations."
        ),
    }


def _decision_curve(y: np.ndarray, probability: np.ndarray) -> pd.DataFrame:
    rows = []
    prevalence = float(np.mean(y))
    for threshold in np.linspace(0.01, 0.50, 50):
        pred = probability >= threshold
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        n = len(y)
        odds = threshold / (1 - threshold)
        rows.append(
            {
                "threshold_probability": float(threshold),
                "model_net_benefit": float(tp / n - (fp / n) * odds),
                "treat_all_net_benefit": float(prevalence - (1 - prevalence) * odds),
                "treat_none_net_benefit": 0.0,
            }
        )
    return pd.DataFrame(rows)


def run_evaluation(root: str | Path, *, calibration_folds: int = 5) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(root)
    evaluation_dir = root / "reports" / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    model_metadata = json.loads((root / "models/model_metadata.json").read_text())
    schema = json.loads((root / "configs/data_schema.json").read_text())
    frame = pd.read_csv(root / "dataset_12000_records.csv")
    features = model_metadata["feature_names_in_order"]
    target = schema["target"]
    identifier = schema.get("identifier")
    X = frame[features].copy()
    y = pd.to_numeric(frame[target], errors="raise").astype(int)
    patient_ids = frame[identifier] if identifier and identifier in frame else None
    timestamp_cols = [
        name for name in frame.columns
        if any(term in name.lower() for term in ("date", "timestamp", "datetime"))
    ]
    times = pd.to_datetime(frame[timestamp_cols[0]], errors="coerce") if timestamp_cols else None
    split = make_split_plan(
        X,
        y,
        patient_ids=patient_ids,
        time_values=times,
        test_size=0.20,
        random_state=int(model_metadata["random_state"]),
        n_splits=calibration_folds,
    )
    X_train = X.iloc[split.train_positions].copy()
    X_test = X.iloc[split.test_positions].copy()
    y_train = y.iloc[split.train_positions].reset_index(drop=True)
    y_test = y.iloc[split.test_positions].to_numpy()
    train_groups = split.groups[split.train_positions] if split.groups is not None else None
    base_pipeline = joblib.load(root / "models/selected_model.joblib")

    # Produce cross-fitted calibrated validation scores using only the training
    # portion; these scores select the calibration method and thresholds.
    outer_splits = (
        list(split.cv.split(X_train, y_train, train_groups))
        if train_groups is not None
        else list(split.cv.split(X_train, y_train))
    )
    oof_probabilities: dict[str, np.ndarray] = {}
    calibration_method_results = []
    for method in ("sigmoid", "isotonic"):
        oof = np.full(len(X_train), np.nan, dtype=float)
        for fold, (fit_idx, valid_idx) in enumerate(outer_splits):
            fold_groups = train_groups[fit_idx] if train_groups is not None else None
            calibrator = _fit_calibrator(
                base_pipeline,
                X_train.iloc[fit_idx],
                y_train.iloc[fit_idx],
                method=method,
                groups=fold_groups,
                seed=42 + fold,
            )
            oof[valid_idx] = _positive_probability(
                calibrator, X_train.iloc[valid_idx]
            )
        valid = np.isfinite(oof)
        if valid.sum() == 0 or len(np.unique(y_train.to_numpy()[valid])) < 2:
            raise RuntimeError(f"No valid cross-fitted scores generated for {method}.")
        oof_probabilities[method] = oof
        brier = float(brier_score_loss(y_train.to_numpy()[valid], oof[valid]))
        calibration_method_results.append(
            {
                "method": method,
                "validation_brier_score": brier,
                "validation_rows": int(valid.sum()),
                "cross_fitted": True,
                "split_strategy": split.strategy,
            }
        )
    chosen_method = min(
        calibration_method_results, key=lambda row: row["validation_brier_score"]
    )["method"]

    final_calibrators = {}
    test_probabilities = {}
    test_calibration_rows = []
    reliability_rows = []
    slope_rows = []
    for method in ("sigmoid", "isotonic"):
        calibrator = _fit_calibrator(
            base_pipeline,
            X_train,
            y_train,
            method=method,
            groups=train_groups,
            seed=42,
        )
        final_calibrators[method] = calibrator
        test_probability = _positive_probability(calibrator, X_test)
        test_probabilities[method] = test_probability
        metrics = _metrics(y_test, test_probability, threshold=0.50)
        intercept, slope = _calibration_slope_intercept(y_test, test_probability)
        test_calibration_rows.append(
            {
                "Method": method,
                **metrics,
                "Calibration_Intercept_Test": intercept,
                "Calibration_Slope_Test": slope,
                "Selected_By_Training_OOF_Brier": method == chosen_method,
            }
        )
        fraction_positive, mean_predicted = calibration_curve(
            y_test,
            test_probability,
            n_bins=10,
            strategy="quantile",
        )
        for bin_index, (predicted, observed) in enumerate(
            zip(mean_predicted, fraction_positive), start=1
        ):
            reliability_rows.append(
                {
                    "Method": method,
                    "Bin": bin_index,
                    "Mean_Predicted_Probability": float(predicted),
                    "Observed_Event_Rate": float(observed),
                }
            )
        slope_rows.append(
            {
                "Method": method,
                "Calibration_Intercept": intercept,
                "Calibration_Slope": slope,
                "Ideal_Intercept": 0.0,
                "Ideal_Slope": 1.0,
            }
        )
    pd.DataFrame(calibration_method_results).to_csv(
        evaluation_dir / "calibration_oof_method_selection.csv", index=False
    )
    pd.DataFrame(test_calibration_rows).to_csv(
        evaluation_dir / "calibration_test_metrics.csv", index=False
    )
    pd.DataFrame(reliability_rows).to_csv(
        evaluation_dir / "calibration_reliability.csv", index=False
    )
    pd.DataFrame(slope_rows).to_csv(
        evaluation_dir / "calibration_intercept_slope.csv", index=False
    )

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#777", label="Ideal")
    for method in ("sigmoid", "isotonic"):
        curve = pd.DataFrame(reliability_rows)
        curve = curve[curve["Method"] == method]
        ax.plot(
            curve["Mean_Predicted_Probability"],
            curve["Observed_Event_Rate"],
            marker="o",
            label=method.title(),
        )
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability", ylabel="Observed event rate")
    ax.set_title("Test-set reliability diagram (descriptive)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(evaluation_dir / "calibration_reliability.png", dpi=160)
    plt.close(fig)

    selected_oof = oof_probabilities[chosen_method]
    valid_oof = np.isfinite(selected_oof)
    y_oof = y_train.to_numpy()[valid_oof]
    p_oof = selected_oof[valid_oof]
    threshold_grid = np.unique(
        np.concatenate([np.linspace(0.05, 0.95, 19), np.quantile(p_oof, np.linspace(0.05, 0.95, 19))])
    )
    threshold_table = _threshold_table(y_oof, p_oof, threshold_grid)
    threshold_table.insert(0, "Calibration_Method", chosen_method)
    threshold_table.to_csv(
        evaluation_dir / "threshold_validation_oof.csv", index=False
    )
    recommendations = _recommend_thresholds(threshold_table)
    (evaluation_dir / "threshold_recommendations.json").write_text(
        json.dumps(recommendations, indent=2), encoding="utf-8"
    )

    selected_calibrator = final_calibrators[chosen_method]
    selected_test_probability = test_probabilities[chosen_method]
    f1_threshold = recommendations["threshold_maximizing_validation_f1"]["threshold"]
    recall_threshold = recommendations["recall_objective"].get("threshold")
    capacity_threshold = recommendations["capacity_objective"].get("threshold")
    validation_chosen = {
        "validation_max_f1": f1_threshold,
        "validation_recall_objective": recall_threshold,
        "validation_capacity_objective": capacity_threshold,
    }
    threshold_test_rows = []
    for objective, threshold in validation_chosen.items():
        if threshold is None:
            continue
        threshold_test_rows.append(
            {"Objective": objective, **_metrics(y_test, selected_test_probability, threshold)}
        )
    pd.DataFrame(threshold_test_rows).to_csv(
        evaluation_dir / "threshold_test_evaluation.csv", index=False
    )

    risk_boundaries = np.quantile(p_oof, [1 / 3, 2 / 3]).astype(float).tolist()
    categories = {
        "Lower predicted risk": float(risk_boundaries[0]),
        "Intermediate predicted risk": float(risk_boundaries[1]),
        "Higher predicted risk": None,
    }
    risk_label = np.where(
        selected_test_probability <= risk_boundaries[0],
        "Lower predicted risk",
        np.where(
            selected_test_probability <= risk_boundaries[1],
            "Intermediate predicted risk",
            "Higher predicted risk",
        ),
    )
    risk_rows = []
    for label in ("Lower predicted risk", "Intermediate predicted risk", "Higher predicted risk"):
        mask = risk_label == label
        if mask.any():
            risk_rows.append(
                {
                    "Research_Risk_Category": label,
                    "Lower_Boundary": (
                        0.0 if label == "Lower predicted risk" else
                        categories["Lower predicted risk"] if label == "Intermediate predicted risk" else
                        categories["Intermediate predicted risk"]
                    ),
                    "Upper_Boundary": (
                        categories["Lower predicted risk"] if label == "Lower predicted risk" else
                        categories["Intermediate predicted risk"] if label == "Intermediate predicted risk" else
                        1.0
                    ),
                    "N": int(mask.sum()),
                    "Observed_Readmission_Rate": float(y_test[mask].mean()),
                    "Mean_Predicted_Probability": float(selected_test_probability[mask].mean()),
                }
            )
    pd.DataFrame(risk_rows).to_csv(evaluation_dir / "risk_stratification_test.csv", index=False)
    risk_config = {
        "calibration_method_selected_by_training_oof_brier": chosen_method,
        "lower_boundary": categories["Lower predicted risk"],
        "upper_boundary": categories["Intermediate predicted risk"],
        "derivation": "Tertiles of cross-fitted calibrated training probabilities.",
        "category_names": [
            "Lower predicted risk",
            "Intermediate predicted risk",
            "Higher predicted risk",
        ],
        "clinical_approval": False,
        "warning": "Research quantiles only; do not use as clinical risk categories.",
    }
    (evaluation_dir / "risk_categories.json").write_text(
        json.dumps(risk_config, indent=2), encoding="utf-8"
    )

    dca = _decision_curve(y_test, selected_test_probability)
    dca.to_csv(evaluation_dir / "decision_curve.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    for col, label in (
        ("model_net_benefit", "Model"),
        ("treat_all_net_benefit", "Treat all"),
        ("treat_none_net_benefit", "Treat none"),
    ):
        ax.plot(dca["threshold_probability"], dca[col], label=label)
    ax.set(
        xlabel="Threshold probability",
        ylabel="Net benefit",
        title="Exploratory decision curve — assumptions not clinically validated",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(evaluation_dir / "decision_curve.png", dpi=160)
    plt.close(fig)

    model_dir = root / "models"
    model_dir.mkdir(exist_ok=True)
    calibrated_path = model_dir / "calibrated_selected_model.joblib"
    joblib.dump(selected_calibrator, calibrated_path, compress=3)
    selected_row = next(row for row in test_calibration_rows if row["Method"] == chosen_method)
    calibrated_metadata = {
        **model_metadata,
        "calibration_method": chosen_method,
        "calibrated_artifact": calibrated_path.name,
        "artifact_sha256": hashlib.sha256(calibrated_path.read_bytes()).hexdigest(),
        "calibration_method_selected_by": "lowest cross-fitted training Brier score",
        "threshold": 0.50,
        "threshold_status": "demonstration default; not clinically approved",
        "risk_categories": risk_config,
        "calibrated_test_metrics": selected_row,
    }
    (model_dir / "calibrated_model_metadata.json").write_text(
        json.dumps(calibrated_metadata, indent=2), encoding="utf-8"
    )
    summary = {
        "selected_calibration_method": chosen_method,
        "method_selection": "lowest cross-fitted training Brier score",
        "calibration_validation_results": calibration_method_results,
        "calibrated_test_metrics": selected_row,
        "threshold_recommendations": recommendations,
        "risk_categories": risk_config,
        "decision_curve_threshold_range": [0.01, 0.50],
        "decision_curve_assumptions": (
            "Threshold probabilities encode implicit benefit/harm trade-offs; no "
            "clinically plausible range or utility has been established."
        ),
        "split_strategy": split.strategy,
        "clinical_use": "prohibited; educational/research demonstration only",
    }
    (evaluation_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _write_model_card(root, model_metadata, summary)
    return summary


def _write_model_card(root: Path, model_metadata: dict[str, Any], summary: dict[str, Any]) -> None:
    metrics = summary["calibrated_test_metrics"]
    val = summary["calibration_validation_results"]
    text = f"""# Model Card — Research Readmission Model

## Intended use

Educational and research demonstration of a machine-learning workflow for the
provided `Readmitted_30_Days` label. This is not a clinically validated
medical device or clinical decision-support system.

## Prohibited use

Do not use this model to diagnose, triage, treat, discharge, allocate care, or
make decisions about real patients. Do not enter real patient data into the
demonstration interface. No clinical threshold or risk band is approved.

## Data and population

- File: `dataset_12000_records.csv` (12,000 rows, 36 fields in the supplied file).
- Target: `Readmitted_30_Days`, with positive class 1 per the project brief.
- Source organization, collection dates, sampling frame, license, and
  representativeness are unknown.
- Model features: {", ".join(model_metadata["feature_names_in_order"])}.
- These are provisional name-based candidates; definitions and availability
  times require source-owner confirmation.
- The random holdout is internal only; no temporal or external cohort exists.

## Model and version

- Model family: {model_metadata["model_name"]}.
- Research version: {model_metadata["model_version"]}.
- Calibrated artifact: `models/calibrated_selected_model.joblib`.
- Calibration method: {summary["selected_calibration_method"]}, chosen by
  cross-fitted training Brier score (not by test-set performance).
- Data fingerprint: `{model_metadata["dataset_sha256"]}`.

## Performance on the held-out split

Metrics below are measured on 2,400 rows after model selection and calibration.
This holdout has been evaluated and is consumed for future model/threshold
tuning. Threshold-dependent metrics use a demonstration cutoff of 0.50.

- Accuracy: {metrics["accuracy"]:.4f}
- Precision: {metrics["precision"]:.4f}
- Recall: {metrics["recall"]:.4f}
- F1: {metrics["f1"]:.4f}
- ROC-AUC: {metrics["roc_auc"]:.4f}
- Average precision: {metrics["average_precision"]:.4f}
- Brier score: {metrics["brier_score"]:.4f}
- Calibration intercept: {metrics["Calibration_Intercept_Test"]:.4f}
- Calibration slope: {metrics["Calibration_Slope_Test"]:.4f}

Calibration method selection used cross-fitted training Brier scores:
{json.dumps(val, indent=2)}

## Calibration, thresholds, and risk groups

See `reports/evaluation/`. Reliability curves and test metrics are descriptive.
Threshold candidates and tercile risk bands are derived from cross-fitted
training predictions and are explicitly hypothetical; they are not clinical
recommendations. Decision-curve analysis relies on unverified assumptions
about threshold probabilities and utility.

## Fairness and robustness

{_model_card_robustness_section(root)}

## Limitations and validation gaps

- Unknown provenance and representativeness; no external or temporal validation.
- Feature timing and semantics are not source-verified.
- The selected four-feature model is conservative relative to the historical
  all-feature baseline, but the candidates remain provisional.
- Internal random validation does not establish transportability.
- Thresholds, calibration, explanations, and decision curves are exploratory.
- Feature importance is not causation; explanation stability uses only three
  seeds and four inputs.
- The original dataset and model artifacts must not be published unless
  licensing, privacy protections, and rights are established.
"""
    (root / "docs/model_card.md").write_text(text, encoding="utf-8")


def _model_card_robustness_section(root: Path) -> str:
    fairness = root / "reports/fairness/fairness_report.md"
    robustness = root / "reports/robustness/robustness_report.md"
    lines = []
    if fairness.exists():
        lines.append(
            "Descriptive subgroup metrics, sample sizes, and uncertainty are in "
            "`reports/fairness/fairness_report.md`."
        )
    else:
        lines.append("Subgroup evaluation has not been run; no fairness conclusion is available.")
    if robustness.exists():
        lines.append(
            "Internal-split distribution checks and synthetic missingness stress "
            "tests are in `reports/robustness/robustness_report.md`."
        )
    else:
        lines.append("Robustness evaluation has not been run.")
    lines.append(
        "These analyses do not establish fairness certification, clinical utility, "
        "real-world drift performance, or deployment readiness. Group definitions, "
        "source semantics, stakeholder harm criteria, and an external cohort remain "
        "unverified."
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(root))
    parser.add_argument("--calibration-folds", type=int, default=5)
    parser.add_argument(
        "--model-card-only",
        action="store_true",
        help="Refresh the model card from saved evaluation metadata without refitting.",
    )
    args = parser.parse_args(argv)
    try:
        if args.model_card_only:
            root_path = Path(args.root).resolve()
            model_metadata = json.loads(
                (root_path / "models/model_metadata.json").read_text(encoding="utf-8")
            )
            summary = json.loads(
                (root_path / "reports/evaluation/evaluation_summary.json").read_text(
                    encoding="utf-8"
                )
            )
            _write_model_card(root_path, model_metadata, summary)
            print(f"Model card refreshed from saved results: {root_path / 'docs/model_card.md'}")
            return 0
        result = run_evaluation(args.root, calibration_folds=args.calibration_folds)
    except Exception as exc:
        print(f"Evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())