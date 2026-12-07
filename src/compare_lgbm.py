"""
Full-data LightGBM vs XGBoost comparison (same protocol as the champion).

FLAML AutoML ranked LightGBM first on a 50k-row sample with a short budget, while the
champion is an XGBoost tuned on the full training split. This script closes that gap:
it trains LightGBM on the SAME full training split, with the SAME tree preprocessor,
the SAME early-stopping slice (10% of train), and the SAME 3-fold stratified CV
(identical folds: StratifiedKFold, shuffle=True, random_state=seed). The XGBoost CV
numbers are read from models/metrics.json, which used the identical folds.

The test set is scored once at the end for reporting only; the comparison decision
is made on CV AUC, as for the champion.

Usage:
    python src/compare_lgbm.py                 # 3-fold CV, writes reports/lgbm_vs_xgb/
    python src/compare_lgbm.py --mlflow        # also log the LightGBM run to MLflow
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

try:
    from src.preprocessing import load_splits
    from src.train import (build_tree_preprocessor, compute_metrics, cross_validate, timer,
                           log_to_mlflow, PROJECT_ROOT)
except ModuleNotFoundError:
    from preprocessing import load_splits
    from train import (build_tree_preprocessor, compute_metrics, cross_validate, timer,
                       log_to_mlflow, PROJECT_ROOT)

log = logging.getLogger("compare_lgbm")

# Mirrors the XGBoost champion's settings where the two libraries have an equivalent.
LGBM_PARAMS = {"n_estimators": 3000, "learning_rate": 0.05, "num_leaves": 31, "max_depth": -1,
               "min_child_samples": 20, "subsample": 0.8, "subsample_freq": 1,
               "colsample_bytree": 0.5, "reg_lambda": 5.0, "reg_alpha": 0.0}


def build_lgbm(num_cols, cat_cols, seed, n_estimators=None) -> Pipeline:
    p = dict(LGBM_PARAMS)
    if n_estimators is not None:
        p["n_estimators"] = n_estimators
    model = lgb.LGBMClassifier(**p, random_state=seed, n_jobs=-1, verbose=-1)
    return Pipeline([("pre", build_tree_preprocessor(num_cols, cat_cols)), ("model", model)])


def lgbm_best_iteration(X, y, num_cols, cat_cols, seed) -> int:
    """Early stopping on the same 10% stratified slice of TRAIN used for XGBoost."""
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.1, stratify=y, random_state=seed)
    pipe = build_lgbm(num_cols, cat_cols, seed)
    pre = pipe.named_steps["pre"].fit(X_tr)
    model = pipe.named_steps["model"]
    model.fit(pre.transform(X_tr), y_tr, eval_set=[(pre.transform(X_val), y_val)], eval_metric="auc",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    best = int(model.best_iteration_)
    log.info("lgbm early stopping: best n_estimators = %d (val AUC %.4f)",
             best, model.best_score_["valid_0"]["auc"])
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    ap.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models",
                    help="where the champion's metrics.json lives")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports" / "lgbm_vs_xgb")
    ap.add_argument("--cv", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mlflow", action="store_true")
    ap.add_argument("--experiment", default="home-credit-training")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((args.processed_dir / "feature_metadata.json").read_text())
    num_cols, cat_cols = meta["numeric_features"], meta["categorical_features"]

    with timer("load data"):
        X_train, y_train, X_test, y_test = load_splits(args.processed_dir)
        for df in (X_train, X_test):
            f64 = df.select_dtypes("float64").columns
            df[f64] = df[f64].astype(np.float32)
        gc.collect()

    with timer("lgbm early stopping"):
        n_est = lgbm_best_iteration(X_train, y_train, num_cols, cat_cols, args.seed)
    pipe = build_lgbm(num_cols, cat_cols, args.seed, n_est)

    with timer(f"lgbm {args.cv}-fold CV"):
        cv_res, _ = cross_validate(pipe, X_train, y_train, args.cv, args.seed)
    log.info("lgbm CV AUC %.4f ± %.4f", cv_res["cv_roc_auc_mean"], cv_res["cv_roc_auc_std"])

    with timer("lgbm fit on full train"):
        pipe.fit(X_train, y_train)
    test = {f"test_{k}": v for k, v in compute_metrics(y_test, pipe.predict_proba(X_test)[:, 1]).items()}

    lgbm_metrics = {**cv_res, **test}
    params = {"model": "lgbm", "cv_folds": args.cv, "seed": args.seed, "n_train": len(X_train),
              **LGBM_PARAMS, "n_estimators": n_est}

    champ = json.loads((args.models_dir / "metrics.json").read_text())
    xgb = champ["models"]["xgb"]
    same_folds = xgb["params"].get("cv_folds") == args.cv and xgb["params"].get("seed") == args.seed

    keys = ["cv_roc_auc_mean", "cv_roc_auc_std", "test_roc_auc", "test_gini", "test_ks",
            "test_pr_auc", "test_brier", "test_log_loss"]
    table = {k: {"xgb": xgb["metrics"].get(k), "lgbm": lgbm_metrics.get(k)} for k in keys}
    diff = lgbm_metrics["cv_roc_auc_mean"] - xgb["metrics"]["cv_roc_auc_mean"]
    out = {"protocol": {"cv_folds": args.cv, "seed": args.seed, "identical_folds_to_xgb": same_folds,
                        "n_train": len(X_train), "n_test": len(X_test),
                        "selection_metric": "cv_roc_auc_mean"},
           "lgbm_params": params, "xgb_params": xgb["params"], "comparison": table,
           "cv_auc_diff_lgbm_minus_xgb": diff}
    (args.out_dir / "lgbm_vs_xgb.json").write_text(json.dumps(out, indent=2))

    if args.mlflow:
        log_to_mlflow("lgbm", pipe, params, lgbm_metrics, [args.out_dir / "lgbm_vs_xgb.json"], args.experiment)

    print(f"\n{'metric':<18}{'XGBoost':>10}{'LightGBM':>10}")
    for k in keys:
        x, l = table[k]["xgb"], table[k]["lgbm"]
        print(f"{k:<18}{x:>10.4f}{l:>10.4f}")
    print(f"\nCV AUC difference (LightGBM - XGBoost): {diff:+.4f}   identical folds: {same_folds}")


if __name__ == "__main__":
    main()
