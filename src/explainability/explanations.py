"""Global and local explanations with explicit attribution limitations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _positive_probability(model: Any, frame: pd.DataFrame) -> np.ndarray:
    values = model.predict_proba(frame)
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("The fitted model does not expose positive class 1.")
    return values[:, classes.index(1)]


def _aggregate_one_hot(
    values: np.ndarray,
    transformed_names: list[str],
    input_names: list[str],
) -> np.ndarray:
    aggregated = np.zeros((values.shape[0], len(input_names)), dtype=float)
    for output_index, source_name in enumerate(input_names):
        indices = [
            index
            for index, transformed_name in enumerate(transformed_names)
            if transformed_name == source_name
            or transformed_name.startswith(f"{source_name}_")
        ]
        if indices:
            aggregated[:, output_index] = values[:, indices].sum(axis=1)
    return aggregated


def _unpack_values(explanation: Any, positive_class_index: int = 1) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(explanation.values)
    base = np.asarray(explanation.base_values)
    if values.ndim == 3:
        values = values[:, :, positive_class_index]
    if base.ndim == 2:
        base = base[:, positive_class_index]
    if base.ndim == 0:
        base = np.repeat(float(base), values.shape[0])
    return values, base.astype(float).reshape(-1)


def shap_explanations(
    pipeline: Any,
    background: pd.DataFrame,
    observations: pd.DataFrame,
    *,
    max_background: int = 100,
) -> dict[str, Any]:
    """Compute SHAP values; tree models use TreeExplainer, others permutation."""
    import shap

    input_names = list(observations.columns)
    raw_background = background[input_names].sample(
        n=min(max_background, len(background)),
        random_state=42,
    )
    if hasattr(pipeline, "named_steps") and "preprocessor" in pipeline.named_steps:
        preprocessor = pipeline.named_steps["preprocessor"]
        estimator = pipeline.named_steps["model"]
        transformed_background = preprocessor.transform(raw_background)
        transformed_observations = preprocessor.transform(observations[input_names])
        transformed_names = list(preprocessor.get_feature_names_out())
        if hasattr(transformed_background, "toarray"):
            transformed_background = transformed_background.toarray()
        if hasattr(transformed_observations, "toarray"):
            transformed_observations = transformed_observations.toarray()
        try:
            explainer = shap.TreeExplainer(
                estimator,
                data=np.asarray(transformed_background),
                feature_perturbation="interventional",
            )
            raw_explanation = explainer(np.asarray(transformed_observations))
            raw_values, base_values = _unpack_values(raw_explanation)
            aggregated = _aggregate_one_hot(
                raw_values,
                transformed_names,
                input_names,
            )
            return {
                "values": aggregated,
                "base_values": base_values,
                "feature_names": input_names,
                "transformed_feature_names": transformed_names,
                "output_space": "tree raw model output (often log-odds for binary models)",
                "explainer": "TreeExplainer",
            }
        except Exception:
            # Fallback keeps the raw input schema and explains the positive
            # probability. It is slower but works for non-tree estimators too.
            pass

    def predict_positive(array: np.ndarray) -> np.ndarray:
        input_frame = pd.DataFrame(array, columns=input_names)
        return _positive_probability(pipeline, input_frame)

    masker = shap.maskers.Independent(raw_background)
    explainer = shap.PermutationExplainer(predict_positive, masker)
    raw_explanation = explainer(
        observations[input_names],
        max_evals=2 * len(input_names) + 1,
    )
    values, base_values = _unpack_values(raw_explanation)
    return {
        "values": values,
        "base_values": base_values,
        "feature_names": input_names,
        "transformed_feature_names": input_names,
        "output_space": "positive-class probability",
        "explainer": "PermutationExplainer",
    }


def explain_prediction(
    pipeline: Any,
    input_frame: pd.DataFrame,
    background: pd.DataFrame,
    *,
    model_version: str,
    decision_threshold: float,
    top_k: int = 5,
) -> dict[str, Any]:
    """Return a local research explanation without persisting input values."""
    if len(input_frame) != 1:
        raise ValueError("Local explanation requires exactly one input row.")
    probability = float(_positive_probability(pipeline, input_frame)[0])
    attribution = shap_explanations(pipeline, background, input_frame)
    contributions = attribution["values"][0]
    ranked = np.argsort(np.abs(contributions))[::-1][:top_k]
    return {
        "predicted_probability": probability,
        "risk_category": "not configured",
        "decision_threshold": float(decision_threshold),
        "threshold_class": int(probability >= decision_threshold),
        "model_version": model_version,
        "explainer": attribution["explainer"],
        "attribution_output_space": attribution["output_space"],
        "most_influential_features": [
            {
                "feature": attribution["feature_names"][index],
                "signed_contribution": float(contributions[index]),
            }
            for index in ranked
        ],
        "limitations": (
            "Feature contributions describe this fitted model and reference sample; "
            "they do not establish causation, clinical relevance, or individual certainty. "
            "The model is not clinically validated."
        ),
    }