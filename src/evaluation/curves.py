"""Export ROC and precision-recall coordinates for the predeclared holdout."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from src.models.splitting import make_split_plan


def export_test_curves(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    metadata = json.loads((root / "models/calibrated_model_metadata.json").read_text(encoding="utf-8"))
    frame = pd.read_csv(root / "dataset_12000_records.csv")
    features = list(metadata["feature_names_in_order"])
    target = metadata["target"]
    y = pd.to_numeric(frame[target], errors="raise").astype(int)
    schema = json.loads((root / "configs/data_schema.json").read_text(encoding="utf-8"))
    plan = make_split_plan(
        frame[features],
        y,
        patient_ids=frame[schema.get("identifier")] if schema.get("identifier") in frame else None,
        test_size=float(metadata.get("test_size", 0.2)),
        random_state=int(metadata.get("random_state", 42)),
        n_splits=int(metadata.get("cv_folds", 5)),
    )
    model = joblib.load(root / "models/calibrated_selected_model.joblib")
    test_frame = frame.iloc[plan.test_positions][features]
    probability = model.predict_proba(test_frame)[:, list(model.classes_).index(1)]
    truth = y.iloc[plan.test_positions].to_numpy()
    fpr, tpr, thresholds = roc_curve(truth, probability)
    pd.DataFrame({
        "false_positive_rate": fpr,
        "true_positive_rate": tpr,
        "threshold": thresholds,
    }).to_csv(root / "reports/evaluation/roc_curve_points.csv", index=False)
    precision, recall, pr_thresholds = precision_recall_curve(truth, probability)
    threshold_values = list(pr_thresholds) + [None]
    pd.DataFrame({"recall": recall, "precision": precision, "threshold": threshold_values}).to_csv(
        root / "reports/evaluation/precision_recall_curve_points.csv", index=False
    )
    info = {
        "source": "calibrated model evaluated on the predeclared internal holdout; no tuning performed",
        "n_test": int(len(truth)),
        "split_strategy": plan.strategy,
        "model_version": metadata.get("model_version"),
        "curve_points": {"roc": int(len(fpr)), "precision_recall": int(len(recall))},
    }
    (root / "reports/evaluation/curve_metadata.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(root))
    args = parser.parse_args(argv)
    try:
        result = export_test_curves(args.root)
    except Exception as exc:
        print(f"Curve export failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
