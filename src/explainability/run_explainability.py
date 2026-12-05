"""Generate SHAP, importance, PDP/ICE, and explanation-stability reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.model_selection import train_test_split

from src.explainability.explanations import explain_prediction, shap_explanations


def _load_data(root: Path) -> tuple[pd.DataFrame, list[str], str, str | None]:
    frame = pd.read_csv(root / "dataset_12000_records.csv")
    schema = json.loads((root / "configs/data_schema.json").read_text())
    target = schema["target"]
    identifier = schema.get("identifier")
    eligibility = pd.read_csv(root / "reports/data_quality/feature_eligibility.csv")
    features = eligibility.loc[
        eligibility["Eligibility"] == "PROVISIONAL_CANDIDATE", "Feature"
    ].tolist()
    return frame, features, target, identifier


def _map_transformed_importance(
    values: np.ndarray,
    transformed_names: list[str],
    source_names: list[str],
) -> pd.DataFrame:
    rows = []
    for source in source_names:
        indices = [
            i for i, name in enumerate(transformed_names)
            if name == source or name.startswith(f"{source}_")
        ]
        rows.append(
            {
                "Feature": source,
                "Importance": float(np.sum(values[indices])) if indices else 0.0,
                "Transformed_Columns": ";".join(transformed_names[i] for i in indices),
            }
        )
    return pd.DataFrame(rows)


def _make_reference_profile(training: pd.DataFrame) -> pd.DataFrame:
    data: dict[str, Any] = {}
    for name in training.columns:
        if pd.api.types.is_numeric_dtype(training[name]):
            data[name] = float(training[name].median())
        else:
            modes = training[name].mode(dropna=True)
            data[name] = modes.iloc[0] if len(modes) else None
    return pd.DataFrame([data], columns=training.columns)


def run_explainability(
    root: str | Path,
    *,
    max_explanation_rows: int = 300,
    stability_runs: int = 3,
) -> dict[str, Any]:
    import joblib
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(root)
    output_dir = root / "reports" / "explainability"
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = root / "models" / "selected_model.joblib"
    metadata = json.loads((root / "models/model_metadata.json").read_text())
    pipeline = joblib.load(artifact)
    frame, features, target, identifier = _load_data(root)
    X = frame[features].copy()
    y = pd.to_numeric(frame[target], errors="raise").astype(int)
    positions = np.arange(len(frame))
    train_positions, test_positions = train_test_split(
        positions, test_size=0.20, random_state=42, stratify=y
    )
    X_train = X.iloc[train_positions].copy()
    X_test = X.iloc[test_positions].copy()
    y_test = y.iloc[test_positions].to_numpy()
    explain_n = min(max_explanation_rows, len(X_test))
    explain_X = X_test.sample(n=explain_n, random_state=42)
    attrs = shap_explanations(pipeline, X_train, explain_X)
    shap_values = attrs["values"]
    feature_names = attrs["feature_names"]
    global_rows = []
    for index, feature in enumerate(feature_names):
        global_rows.append(
            {
                "Feature": feature,
                "Mean_Absolute_SHAP": float(np.mean(np.abs(shap_values[:, index]))),
                "Mean_Signed_SHAP": float(np.mean(shap_values[:, index])),
                "Explanation_Sample_Size": int(len(shap_values)),
                "Explainer": attrs["explainer"],
                "Output_Space": attrs["output_space"],
            }
        )
    global_df = pd.DataFrame(global_rows).sort_values(
        "Mean_Absolute_SHAP", ascending=False
    )
    global_df.to_csv(output_dir / "shap_global_importance.csv", index=False)

    plt.figure(figsize=(8, 4.5))
    ordered = global_df.sort_values("Mean_Absolute_SHAP")
    plt.barh(ordered["Feature"], ordered["Mean_Absolute_SHAP"], color="#286b8e")
    plt.xlabel(f"Mean absolute SHAP ({attrs['output_space']})")
    plt.title("Global SHAP importance — research-only")
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary.png", dpi=160)
    plt.close()

    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    transformed_names = list(preprocessor.get_feature_names_out())
    native_raw = getattr(estimator, "feature_importances_", None)
    if native_raw is None and hasattr(estimator, "coef_"):
        native_raw = np.abs(np.ravel(estimator.coef_))
    if native_raw is not None:
        native = _map_transformed_importance(
            np.asarray(native_raw, dtype=float), transformed_names, features
        ).rename(columns={"Importance": "Native_Importance"})
        native.to_csv(
            output_dir / "model_native_importance.csv", index=False
        )
    else:
        native = pd.DataFrame({"Feature": features, "Native_Importance": np.nan})
        native.to_csv(output_dir / "model_native_importance.csv", index=False)

    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=20,
        random_state=42,
        n_jobs=1,
    )
    permutation_df = pd.DataFrame(
        {
            "Feature": features,
            "Permutation_Importance_Mean": perm.importances_mean,
            "Permutation_Importance_Std": perm.importances_std,
            "Scoring": "ROC-AUC",
            "Permutations": 20,
        }
    ).sort_values("Permutation_Importance_Mean", ascending=False)
    permutation_df.to_csv(output_dir / "permutation_importance.csv", index=False)
    comparison = (
        global_df[["Feature", "Mean_Absolute_SHAP"]]
        .merge(native[["Feature", "Native_Importance"]], on="Feature", how="left")
        .merge(permutation_df, on="Feature", how="left")
    )
    comparison["Causality_Claim"] = False
    comparison.to_csv(output_dir / "feature_importance_comparison.csv", index=False)

    reference = _make_reference_profile(X_train)
    explanation = explain_prediction(
        pipeline,
        reference,
        X_train,
        model_version=metadata["model_version"],
        decision_threshold=float(metadata["threshold"]),
    )
    explanation["input_profile_type"] = (
        "Constructed marginal median/mode reference profile; not an observed patient."
    )
    (output_dir / "local_reference_explanation.json").write_text(
        json.dumps(explanation, indent=2), encoding="utf-8"
    )

    numeric_features = [
        name for name in ("Age", "Previous_Hospital_Admissions")
        if name in features
    ]
    if numeric_features:
        fig, ax = plt.subplots(figsize=(10, 5))
        pdp_frame = X_train.copy()
        for feature in numeric_features:
            pdp_frame[feature] = pd.to_numeric(
                pdp_frame[feature], errors="raise"
            ).astype(float)
        PartialDependenceDisplay.from_estimator(
            pipeline,
            pdp_frame,
            features=numeric_features,
            kind="both",
            response_method="predict_proba",
            subsample=min(200, len(X_train)),
            random_state=42,
            grid_resolution=20,
            ax=ax,
        )
        fig.suptitle("Partial dependence and ICE — exploratory, not causal")
        fig.tight_layout()
        fig.savefig(output_dir / "pdp_ice.png", dpi=160)
        plt.close(fig)

    stability_rows = []
    if stability_runs > 1 and hasattr(estimator, "get_params"):
        y_train = y.iloc[train_positions]
        background = X_train.sample(n=min(100, len(X_train)), random_state=42)
        importances = []
        for seed in range(42, 42 + stability_runs):
            repeated_estimator = clone(estimator)
            params = repeated_estimator.get_params(deep=False)
            if "random_seed" in params:
                repeated_estimator.set_params(random_seed=seed)
            elif "random_state" in params:
                repeated_estimator.set_params(random_state=seed)
            repeated_pipeline = clone(pipeline)
            repeated_pipeline.set_params(model=repeated_estimator)
            repeated_pipeline.fit(X_train, y_train)
            repeated_attrs = shap_explanations(
                repeated_pipeline,
                background,
                explain_X,
            )
            importances.append(
                np.mean(np.abs(repeated_attrs["values"]), axis=0)
            )
            for j, feature in enumerate(features):
                stability_rows.append(
                    {
                        "Seed": seed,
                        "Feature": feature,
                        "Mean_Absolute_SHAP": float(importances[-1][j]),
                    }
                )
        stability_frame = pd.DataFrame(stability_rows)
        stability_frame.to_csv(output_dir / "stability_importance_by_seed.csv", index=False)
        pairwise = []
        for i in range(len(importances)):
            for j in range(i + 1, len(importances)):
                result = spearmanr(importances[i], importances[j])
                pairwise.append(
                    {
                        "Seed_A": 42 + i,
                        "Seed_B": 42 + j,
                        "Spearman_Rank_Correlation": (
                            float(result.statistic) if np.isfinite(result.statistic) else None
                        ),
                    }
                )
        stability_summary = {
            "status": "completed",
            "runs": stability_runs,
            "seed_start": 42,
            "pairwise_rank_correlations": pairwise,
            "warning": "Rank stability across repeated fits is exploratory and not evidence of causal or clinical validity.",
        }
    else:
        stability_summary = {
            "status": "skipped",
            "reason": "Selected estimator did not support repeated tree explanation.",
        }
    (output_dir / "explanation_stability.json").write_text(
        json.dumps(stability_summary, indent=2), encoding="utf-8"
    )

    summary = {
        "model": metadata["model_name"],
        "model_version": metadata["model_version"],
        "explainer": attrs["explainer"],
        "explanation_sample_size": int(len(explain_X)),
        "features": features,
        "output_space": attrs["output_space"],
        "permutation_importance_uses": "already consumed held-out set; exploratory only",
        "stability": stability_summary["status"],
        "warning": (
            "Importance is model association, not causation. Explanations depend on "
            "the model, background sample, provisional feature set, and supplied data."
        ),
    }
    (output_dir / "explainability_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--max-explanation-rows", type=int, default=300)
    parser.add_argument("--stability-runs", type=int, default=3)
    args = parser.parse_args(argv)
    try:
        result = run_explainability(
            args.root,
            max_explanation_rows=args.max_explanation_rows,
            stability_runs=args.stability_runs,
        )
    except Exception as exc:
        print(f"Explainability failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())