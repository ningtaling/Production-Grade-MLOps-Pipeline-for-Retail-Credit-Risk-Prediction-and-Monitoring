"""
Register the trained champion model in the MLflow Model Registry (assignment step #4).

Takes the champion chosen by `src/select_model.py` (read from
`reports/model_selection/leaderboard.json`; falls back to the champion in
`models/metrics.json`), logs `models/<champion>.joblib` as an MLflow model together with
its metrics, registers it under a
model name and points the `champion` alias at the new version. Nothing is retrained:
the registered model is byte-for-byte the pipeline the deployment already serves.

The deployment API can then load it by name (see deployment/README.md):

    MODEL_URI=models:/home-credit-pd@champion        # or models:/home-credit-pd/1

Usage
-----
    python src/register_model.py                                   # champion -> home-credit-pd
    python src/register_model.py --model models/lr.joblib --name home-credit-pd-baseline --alias baseline
    mlflow ui                                                      # open the "Models" tab
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=None,
                    help="fitted pipeline to register (default: models/<champion>.joblib)")
    ap.add_argument("--selection", type=Path,
                    default=PROJECT_ROOT / "reports" / "model_selection" / "leaderboard.json")
    ap.add_argument("--metrics", type=Path, default=PROJECT_ROOT / "models" / "metrics.json")
    ap.add_argument("--name", default="home-credit-pd", help="registered model name")
    ap.add_argument("--alias", default="champion", help="alias to point at the new version")
    ap.add_argument("--experiment", default="home-credit-training")
    args = ap.parse_args()

    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient

    if args.model is None:
        champion = None
        if args.selection.exists():
            champion = json.loads(args.selection.read_text()).get("champion")
        if champion is None and args.metrics.exists():
            champion = json.loads(args.metrics.read_text()).get("champion")
        args.model = PROJECT_ROOT / "models" / f"{champion or 'xgb'}.joblib"
        print(f"Champion: {champion or 'xgb (default)'} -> {args.model}")

    pipe = joblib.load(args.model)
    model_key = args.model.stem  # "xgb" or "lr", the key used in metrics.json
    metrics, params = {}, {}
    if args.metrics.exists():
        m = json.loads(args.metrics.read_text())
        entry = m.get("models", {}).get(model_key, {})
        metrics = {k: float(v) for k, v in entry.get("metrics", {}).items() if isinstance(v, (int, float))}
        params = {k: v for k, v in entry.get("params", {}).items() if v is not None}

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=f"register-{model_key}") as run:
        mlflow.set_tag("stage", "registry")
        mlflow.set_tag("source_file", str(args.model))
        if params:
            mlflow.log_params(params)
        if metrics:
            mlflow.log_metrics(metrics)
        try:
            info = mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle",
                                            registered_model_name=args.name)          # MLflow >= 3
        except TypeError:
            info = mlflow.sklearn.log_model(pipe, artifact_path="model", serialization_format="cloudpickle",
                                            registered_model_name=args.name)          # MLflow 2.x

    client = MlflowClient()
    version = max(int(v.version) for v in client.search_model_versions(f"name='{args.name}'"))
    client.set_registered_model_alias(args.name, args.alias, str(version))
    client.set_model_version_tag(args.name, str(version), "test_roc_auc",
                                 f"{metrics.get('test_roc_auc', float('nan')):.4f}")
    print(f"Registered {args.model} as '{args.name}' version {version} (alias '{args.alias}'), run {run.info.run_id}")
    print(f"Load it with: mlflow.sklearn.load_model('models:/{args.name}@{args.alias}')")


if __name__ == "__main__":
    main()
