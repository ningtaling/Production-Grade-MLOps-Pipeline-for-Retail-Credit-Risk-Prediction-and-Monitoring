"""
AutoML stage (assignment step #4): use FLAML to compare algorithm families and
refine which category of model to train.

What it does
------------
1. Uses the TRAIN split: all of it by default, or a stratified sample with
   `--sample N` (the reported run used `--sample 50000 --time-budget 600` to fit
   free Colab). The test set is never loaded for fitting or scoring, so it stays
   a clean holdout.
2. Applies the same preprocessing as the LR baseline (median impute + scale +
   one-hot, from `src/preprocessing.py`) so every algorithm sees the same inputs.
3. Runs a time-budgeted FLAML search over five learners, scored by 3-fold CV ROC-AUC:
       lgbm, xgboost        -> gradient-boosted trees
       rf, extra_tree       -> bagged trees
       lrl1                 -> L1-regularised logistic regression (linear)
4. Writes a leaderboard by learner and by family, the best configuration found
   for each learner, and two figures; optionally logs everything to MLflow.

How the result is used
----------------------
The leaderboard is the candidate list for `src/select_model.py`, which evaluates
every candidate on the full training data with the same CV folds and picks the
champion. This script does not create or replace any model used downstream
(`models/xgb.joblib`, `test_predictions.csv` are untouched).

Outputs (`reports/automl/` by default)
--------------------------------------
- `leaderboard.json` / `leaderboard.csv` : best CV ROC-AUC, number of trials, search time per learner
- `family_summary.json`                  : best CV ROC-AUC per algorithm family
- `best_configs.json`                    : best hyperparameters found per learner
- `automl_leaderboard.png`               : bar chart by learner
- `automl_search_progress.png`           : each new overall best over search time
- `flaml.log`                            : full FLAML trial log

Usage
-----
    python src/automl.py --mlflow                          # full train split, 60-minute budget
    python src/automl.py --sample 50000 --time-budget 600  # the reported run (fits free Colab)
    python src/automl.py --sample 20000 --time-budget 120  # quick check
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from src.preprocessing import TARGET, build_preprocessor, load_splits
except ModuleNotFoundError:
    from preprocessing import TARGET, build_preprocessor, load_splits

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("automl")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FAMILY = {
    "lgbm": "Gradient-boosted trees",
    "xgboost": "Gradient-boosted trees",
    "rf": "Bagged trees",
    "extra_tree": "Bagged trees",
    "lrl1": "Linear (logistic regression)",
}
LABEL = {
    "lgbm": "LightGBM",
    "xgboost": "XGBoost",
    "rf": "Random forest",
    "extra_tree": "Extra trees",
    "lrl1": "L1 logistic regression",
}


def to_jsonable(obj):
    """Make FLAML configs (numpy types) JSON-serialisable."""
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def trials_from_log(log_path: Path) -> pd.DataFrame:
    """One row per FLAML trial: learner, wall-clock time, CV ROC-AUC."""
    rows = []
    if not log_path.exists():
        return pd.DataFrame(columns=["learner", "wall_clock_time", "cv_roc_auc"])
    with open(log_path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            learner = rec.get("learner")
            loss = rec.get("validation_loss")
            if learner is None or loss is None:
                continue
            rows.append({"learner": learner, "wall_clock_time": rec.get("wall_clock_time"),
                         "cv_roc_auc": 1.0 - float(loss)})
    return pd.DataFrame(rows)


def plot_leaderboard(board: pd.DataFrame, path: Path, sample_n: int):
    b = board.sort_values("best_cv_roc_auc")
    colors = {"Gradient-boosted trees": "#185FA5", "Bagged trees": "#1D9E75",
              "Linear (logistic regression)": "#BA7517"}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.barh(b["label"], b["best_cv_roc_auc"], color=[colors[f] for f in b["family"]])
    for bar, v in zip(bars, b["best_cv_roc_auc"]):
        ax.text(v + 0.002, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=9)
    lo = max(0.5, b["best_cv_roc_auc"].min() - 0.03)
    ax.set_xlim(lo, b["best_cv_roc_auc"].max() + 0.02)
    ax.set_xlabel("Best 3-fold CV ROC-AUC")
    ax.set_title(f"FLAML AutoML leaderboard ({sample_n:,}-row stratified train sample)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    ax.legend(handles, colors.keys(), fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_progress(trials: pd.DataFrame, path: Path):
    """FLAML logs a trial whenever it sets a new overall best; plot that best-so-far curve."""
    if trials.empty:
        return
    t = trials.sort_values("wall_clock_time")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.step(t["wall_clock_time"], t["cv_roc_auc"].cummax(), where="post", color="#888780", lw=1)
    for learner, g in t.groupby("learner"):
        ax.scatter(g["wall_clock_time"], g["cv_roc_auc"], s=18, label=LABEL.get(learner, learner), zorder=3)
    ax.set_xlabel("Search time (s)")
    ax.set_ylabel("CV ROC-AUC of each new best")
    ax.set_title("FLAML search progress (new overall bests, coloured by learner)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports" / "automl")
    ap.add_argument("--sample", type=int, default=0,
                    help="stratified rows of TRAIN used for the search (0 = the full train split)")
    ap.add_argument("--time-budget", type=int, default=3600, help="total FLAML search time in seconds")
    ap.add_argument("--n-splits", type=int, default=3, help="CV folds inside the search")
    ap.add_argument("--estimators", default="lgbm,xgboost,rf,extra_tree,lrl1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mlflow", action="store_true", help="log the search as an MLflow run")
    ap.add_argument("--experiment", default="home-credit-automl")
    args = ap.parse_args()

    from flaml import AutoML  # imported here so `--help` works without flaml installed

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    estimators = [e.strip() for e in args.estimators.split(",") if e.strip()]

    meta = json.loads((args.processed_dir / "feature_metadata.json").read_text())
    num_cols, cat_cols = meta["numeric_features"], meta["categorical_features"]

    X_train, y_train, _, _ = load_splits(args.processed_dir)  # test split is not used here
    f64 = X_train.select_dtypes("float64").columns
    X_train[f64] = X_train[f64].astype(np.float32)
    n = len(X_train) if not args.sample else min(args.sample, len(X_train))
    if n < len(X_train):
        X_s, _, y_s, _ = train_test_split(X_train, y_train, train_size=n, stratify=y_train,
                                          random_state=args.seed)
    else:
        X_s, y_s = X_train, y_train
    del X_train
    log.info("search sample: %d rows (default rate %.4f) from the train split | %d num + %d cat features",
             len(X_s), y_s.mean(), len(num_cols), len(cat_cols))

    pre = build_preprocessor(num_cols, cat_cols)
    Z = pre.fit_transform(X_s).astype(np.float32)
    y_arr = y_s.to_numpy()
    log.info("preprocessed matrix: %s", Z.shape)

    log_path = out / "flaml.log"
    if log_path.exists():
        log_path.unlink()
    automl = AutoML()
    t0 = time.time()
    automl.fit(Z, y_arr, task="classification", metric="roc_auc", time_budget=args.time_budget,
               estimator_list=estimators, eval_method="cv", n_splits=args.n_splits,
               split_type="stratified", seed=args.seed, log_file_name=str(log_path), verbose=1)
    elapsed = time.time() - t0
    log.info("search finished in %.0fs; best learner: %s (CV ROC-AUC %.4f)",
             elapsed, automl.best_estimator, 1 - automl.best_loss)

    trials = trials_from_log(log_path)
    rows = []
    for est in estimators:
        loss = automl.best_loss_per_estimator.get(est)
        state = getattr(automl, "_search_states", {}).get(est)  # FLAML internals: trials and time per learner
        rows.append({
            "learner": est, "label": LABEL.get(est, est), "family": FAMILY.get(est, "Other"),
            "best_cv_roc_auc": None if loss is None or not np.isfinite(loss) else round(1 - float(loss), 4),
            "n_trials": int(getattr(state, "total_iter", 0) or 0),
            "search_time_s": round(float(getattr(state, "total_time_used", 0.0) or 0.0), 1),
        })
    board = pd.DataFrame(rows).dropna(subset=["best_cv_roc_auc"])
    board = board.sort_values("best_cv_roc_auc", ascending=False).reset_index(drop=True)
    board.insert(0, "rank", range(1, len(board) + 1))
    family = (board.groupby("family")["best_cv_roc_auc"].max().sort_values(ascending=False)
              .rename("best_cv_roc_auc").reset_index())

    settings = {"sample_rows": int(len(X_s)), "time_budget_s": args.time_budget,
                "elapsed_s": round(elapsed, 1), "cv_folds": args.n_splits, "metric": "roc_auc",
                "seed": args.seed, "estimators": estimators, "n_features_after_encoding": int(Z.shape[1]),
                "best_learner": automl.best_estimator, "best_cv_roc_auc": round(1 - automl.best_loss, 4)}
    (out / "leaderboard.json").write_text(json.dumps(
        {"settings": settings, "leaderboard": board.to_dict("records")}, indent=2))
    board.to_csv(out / "leaderboard.csv", index=False)
    (out / "family_summary.json").write_text(json.dumps(family.to_dict("records"), indent=2))
    (out / "best_configs.json").write_text(json.dumps(
        to_jsonable(automl.best_config_per_estimator), indent=2))
    plot_leaderboard(board, out / "automl_leaderboard.png", len(X_s))
    plot_progress(trials, out / "automl_search_progress.png")

    if args.mlflow:
        import mlflow
        mlflow.set_experiment(args.experiment)
        with mlflow.start_run(run_name="flaml-automl"):
            mlflow.set_tag("stage", "automl")
            mlflow.log_params({k: (",".join(v) if isinstance(v, list) else v)
                               for k, v in settings.items() if k not in ("best_cv_roc_auc", "elapsed_s")})
            mlflow.log_metric("best_cv_roc_auc", settings["best_cv_roc_auc"])
            for r in board.itertuples():
                mlflow.log_metric(f"cv_roc_auc_{r.learner}", r.best_cv_roc_auc)
            for f in ["leaderboard.json", "family_summary.json", "best_configs.json",
                      "automl_leaderboard.png", "automl_search_progress.png", "flaml.log"]:
                if (out / f).exists():
                    mlflow.log_artifact(str(out / f))

    print("\n" + board[["rank", "label", "family", "best_cv_roc_auc", "n_trials", "search_time_s"]].to_string(index=False))
    print("\nBest per family:\n" + family.to_string(index=False))
    print(f"\nBest learner: {LABEL.get(automl.best_estimator, automl.best_estimator)}  ->  outputs in {out}")


if __name__ == "__main__":
    main()
