"""Reproducible command-line orchestration for the research workflow.

The held-out split is evaluated, not tuned. Full runs can be expensive and
require the locally supplied dataset and optional model libraries.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Sequence


def _run(root: Path, label: str, args: Sequence[str], *, plan_only: bool) -> None:
    print(f"[{label}] {' '.join(args)}", flush=True)
    if not plan_only:
        subprocess.run(list(args), cwd=root, check=True)


def build_steps(args: argparse.Namespace, root: Path) -> list[tuple[str, list[str]]]:
    py = sys.executable
    data = str(root / "dataset_12000_records.csv")
    schema = str(root / "configs/data_schema.json")
    eligibility = str(root / "reports/data_quality/feature_eligibility.csv")
    phase = args.phase
    steps: list[tuple[str, list[str]]] = []
    if phase in {"validate", "all", "benchmark"}:
        steps.append(("data validation and audit", [py, "-m", "src.data.audit", "--data", data, "--schema", schema, "--output-dir", str(root / "reports/data_quality"), "--isolation-forest"]))
    if phase in {"all", "benchmark"}:
        command = [py, "-m", "src.models.benchmark", "--data", data, "--schema", schema, "--eligibility", eligibility,
                   "--output-dir", str(root / "reports/model_comparison"), "--model-dir", str(root / "models"),
                   "--experiment-root", str(root / "outputs/experiments"), "--config", str(root / "configs/model_config.json")]
        if args.trials is not None:
            command.extend(["--trials", str(args.trials)])
        if args.bootstrap_samples is not None:
            command.extend(["--bootstrap-samples", str(args.bootstrap_samples)])
        if args.mlflow:
            command.append("--mlflow")
        if args.mlflow_tracking_uri:
            command.extend(["--mlflow-tracking-uri", args.mlflow_tracking_uri])
        steps.append(("training and model comparison", command))
    if phase in {"all", "evaluate"}:
        steps.append(("calibration and evaluation", [py, "-m", "src.evaluation.calibration", "--root", str(root)]))
        steps.append(("held-out curve export", [py, "-m", "src.evaluation.curves", "--root", str(root)]))
    if phase in {"all", "explain"} and not args.skip_explainability:
        steps.append(("explainability", [py, "-m", "src.explainability.run_explainability", "--root", str(root)]))
    if phase in {"all", "robustness"} and not args.skip_robustness:
        command = [py, "-m", "src.robustness.run_robustness", "--root", str(root)]
        if args.bootstrap_samples is not None:
            command.extend(["--bootstrap-samples", str(args.bootstrap_samples)])
        steps.append(("robustness and subgroup evaluation", command))
        steps.append((
            "refresh model card with fairness and robustness evidence",
            [py, "-m", "src.evaluation.calibration", "--root", str(root), "--model-card-only"],
        ))
    return steps


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(default_root))
    parser.add_argument("--phase", choices=["validate", "benchmark", "evaluate", "explain", "robustness", "all"], default="all")
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=None)
    parser.add_argument("--mlflow", action="store_true", help="Opt in to MLflow tracking (local store by default).")
    parser.add_argument("--mlflow-tracking-uri", default=None)
    parser.add_argument("--skip-explainability", action="store_true")
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    if args.phase != "validate" and not args.plan_only and not (root / "dataset_12000_records.csv").exists():
        parser.error("The supplied local dataset is missing; no data is bundled or downloaded.")
    try:
        steps = build_steps(args, root)
        for label, command in steps:
            if (
                label == "refresh model card with fairness and robustness evidence"
                and not args.plan_only
                and not (root / "reports/evaluation/evaluation_summary.json").exists()
            ):
                print("[model card] skipped; saved evaluation results are unavailable.", flush=True)
                continue
            _run(root, label, command, plan_only=args.plan_only)
    except subprocess.CalledProcessError as exc:
        print(f"Pipeline stopped at exit code {exc.returncode}; later phases were not run.", file=sys.stderr)
        return int(exc.returncode or 1)
    print("Pipeline phases completed." if not args.plan_only else "Plan printed; no commands executed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
