"""
Model training for the Home Credit Default Risk project.

Models
------
- ``lr``  : Logistic Regression (baseline). Uses the data-engineering preprocessor
            (median impute + scale + one-hot), L2-regularised.
- ``xgb`` : XGBoost (challenger). Uses a tree preprocessor: numeric columns are
            passed through with NaN kept (XGBoost learns the missing-value
            direction itself), categoricals are one-hot encoded.
- ``dt``  : Decision tree (optional, interpretable challenger).

Validation design
-----------------
- The 80/20 stratified holdout from ``src/preprocessing.py`` is kept as the test
  set and is used ONCE, at the end, to report final metrics.
- Model comparison and champion selection use stratified K-fold CV on the train
  split only. The preprocessor is re-fitted inside every fold (it sits in the
  Pipeline), so validation folds never leak into imputation / scaling.
- XGBoost picks its number of trees by early stopping on a 10% stratified
  validation slice of train, then the whole pipeline is refitted on full train.
- A time-based (out-of-time) split is not possible: every date in Home Credit is
  relative to each applicant's own application date (see the EDA notebook).

Metrics: ROC-AUC (primary), Gini = 2*AUC - 1, KS, PR-AUC, Brier score, log loss.
No class re-weighting by default, so predicted scores stay usable as PDs; the
imbalance is handled by the choice of metrics. Use ``--balanced`` to compare.

Outputs (``models/`` by default)
--------------------------------
- ``<model>.joblib``         : full fitted Pipeline (preprocessing + model);
                               ``pipe.predict_proba(test_df)[:, 1]`` works on the
                               raw ``test.csv`` columns
- ``metrics.json``           : CV and test metrics per model + champion
- ``test_predictions.csv``   : SK_ID_CURR, TARGET, score per model (for monitoring)
- ``figures/``               : ROC / PR curves, calibration, XGB feature importance

Usage
-----
    python src/train.py                                   # lr + xgb, 5-fold CV
    python src/train.py --models lr,xgb,dt --mlflow       # also log runs to MLflow
    python src/train.py --sample 50000 --cv 3             # quick dev run
    python src/train.py --processed-dir data/synthetic_processed --out-dir models_synthetic
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

try:  # works both as `python src/train.py` and `from src.train import ...`
    from src.preprocessing import ID_COL, TARGET, build_preprocessor, load_splits
except ModuleNotFoundError:
    from preprocessing import ID_COL, TARGET, build_preprocessor, load_splits

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("train")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Default hyperparameters. Kept here (not buried in code) so they are logged and
# easy to change; tune later if time allows.
PARAMS = {
    "lr": {"C": 0.1, "penalty": "l2", "solver": "lbfgs", "max_iter": 2000},
    "xgb": {"n_estimators": 3000, "learning_rate": 0.05, "max_depth": 5,
            "min_child_weight": 20, "subsample": 0.8, "colsample_bytree": 0.5,
            "reg_lambda": 5.0, "reg_alpha": 0.0, "gamma": 0.0,
            "tree_method": "hist", "eval_metric": "auc", "early_stopping_rounds": 100},
    "dt": {"max_depth": 6, "min_samples_leaf": 200},
}


@contextmanager
def timer(name: str):
    t0 = time.time()
    yield
    log.info("%s done in %.1fs", name, time.time() - t0)


# --------------------------------------------------------------------------- #
# Pipelines
# --------------------------------------------------------------------------- #
def build_tree_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """No imputation / scaling for trees: NaN is passed through to XGBoost."""
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005,
                                 sparse_output=False, dtype=np.float32)),
    ])
    return ColumnTransformer(
        [("num", "passthrough", num_cols), ("cat", categorical, cat_cols)],
        remainder="drop", verbose_feature_names_out=False,
    )


def build_pipeline(name: str, num_cols, cat_cols, seed: int, balanced: bool,
                   pos_weight: float, xgb_n_estimators: int | None = None) -> Pipeline:
    if name == "lr":
        model = LogisticRegression(**PARAMS["lr"], class_weight="balanced" if balanced else None,
                                   random_state=seed)
        return Pipeline([("pre", build_preprocessor(num_cols, cat_cols)), ("model", model)])

    if name == "dt":
        # Trees in sklearn don't accept NaN in every version -> reuse the imputing preprocessor
        model = DecisionTreeClassifier(**PARAMS["dt"], class_weight="balanced" if balanced else None,
                                       random_state=seed)
        return Pipeline([("pre", build_preprocessor(num_cols, cat_cols)), ("model", model)])

    if name == "xgb":
        p = dict(PARAMS["xgb"])
        if xgb_n_estimators is not None:  # final / CV fits: fixed tree count, no early stopping
            p["n_estimators"] = xgb_n_estimators
            p.pop("early_stopping_rounds")
        model = XGBClassifier(**p, scale_pos_weight=pos_weight if balanced else 1.0,
                              random_state=seed, n_jobs=-1)
        return Pipeline([("pre", build_tree_preprocessor(num_cols, cat_cols)), ("model", model)])

    raise ValueError(f"unknown model {name!r}")


def xgb_best_iteration(X, y, num_cols, cat_cols, seed, balanced, pos_weight) -> int:
    """Early stopping on a 10% stratified slice of TRAIN (test is never touched)."""
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.1, stratify=y, random_state=seed)
    pipe = build_pipeline("xgb", num_cols, cat_cols, seed, balanced, pos_weight)
    pre = pipe.named_steps["pre"].fit(X_tr)
    model = pipe.named_steps["model"]
    model.fit(pre.transform(X_tr), y_tr, eval_set=[(pre.transform(X_val), y_val)], verbose=False)
    best = int(model.best_iteration) + 1
    log.info("xgb early stopping: best n_estimators = %d (val AUC %.4f)", best, model.best_score)
    return best


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def ks_stat(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def compute_metrics(y, p) -> dict:
    auc = roc_auc_score(y, p)
    p_clip = np.clip(p, 1e-7, 1 - 1e-7)
    return {"roc_auc": float(auc), "gini": float(2 * auc - 1), "ks": ks_stat(y, p),
            "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p_clip)),
            "mean_pred": float(np.mean(p)), "base_rate": float(np.mean(y))}


def cross_validate(pipe: Pipeline, X, y, k: int, seed: int) -> dict:
    """Stratified K-fold on train. Returns mean/std of each metric and OOF predictions."""
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    fold_metrics = []
    for i, (tr, va) in enumerate(skf.split(X, y), 1):
        m = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        fold_metrics.append(compute_metrics(y.iloc[va], oof[va]))
        del m
        gc.collect()
        log.info("  fold %d/%d AUC %.4f", i, k, fold_metrics[-1]["roc_auc"])
    df = pd.DataFrame(fold_metrics)
    out = {f"cv_{c}_mean": float(df[c].mean()) for c in df.columns}
    out.update({f"cv_{c}_std": float(df[c].std()) for c in df.columns})
    return out, oof


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_curves(y, preds: dict[str, np.ndarray], fig_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        axes[1].plot(rec, prec, label=f"{name} (AP {average_precision_score(y, p):.3f})")
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        axes[2].plot(mean_pred, frac_pos, marker="o", label=name)
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(title="ROC (test)", xlabel="FPR", ylabel="TPR")
    axes[1].axhline(np.mean(y), color="k", ls="--", lw=0.8)
    axes[1].set(title="Precision-Recall (test)", xlabel="Recall", ylabel="Precision")
    lim = max(max(p.max() for p in preds.values()), np.mean(y) * 3)
    axes[2].plot([0, lim], [0, lim], "k--", lw=0.8)
    axes[2].set(title="Calibration (test, decile bins)", xlabel="mean predicted PD",
                ylabel="observed default rate")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "test_roc_pr_calibration.png", dpi=150)
    plt.close(fig)


def plot_xgb_importance(pipe: Pipeline, fig_dir: Path, top: int = 25) -> pd.DataFrame:
    names = pipe.named_steps["pre"].get_feature_names_out()
    booster = pipe.named_steps["model"].get_booster()
    gain = booster.get_score(importance_type="gain")  # keys f0, f1, ...
    imp = pd.DataFrame({"feature": names,
                        "gain": [gain.get(f"f{i}", 0.0) for i in range(len(names))]})
    imp = imp.sort_values("gain", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    imp.head(top).iloc[::-1].plot.barh(x="feature", y="gain", ax=ax, legend=False, color="#4C72B0")
    ax.set(title=f"XGBoost top {top} features (gain)", xlabel="gain", ylabel="")
    fig.tight_layout()
    fig.savefig(fig_dir / "xgb_feature_importance.png", dpi=150)
    plt.close(fig)
    return imp


def plot_lr_coefficients(pipe: Pipeline, fig_dir: Path, top: int = 25) -> pd.DataFrame:
    names = pipe.named_steps["pre"].get_feature_names_out()
    coef = pipe.named_steps["model"].coef_.ravel()
    df = pd.DataFrame({"feature": names, "coef": coef})
    df = df.reindex(df["coef"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    sub = df.head(top).iloc[::-1]
    ax.barh(sub["feature"], sub["coef"], color=np.where(sub["coef"] > 0, "#DD8452", "#4C72B0"))
    ax.set(title=f"Logistic Regression top {top} |coef| (standardised inputs)",
           xlabel="coefficient (+ = higher default risk)")
    fig.tight_layout()
    fig.savefig(fig_dir / "lr_coefficients.png", dpi=150)
    plt.close(fig)
    return df


# --------------------------------------------------------------------------- #
# MLflow (optional)
# --------------------------------------------------------------------------- #
def log_to_mlflow(name, pipe, params, metrics, artifacts: list[Path], experiment: str):
    import mlflow
    import mlflow.sklearn

    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=name):
        mlflow.set_tag("model_family", name)
        mlflow.log_params({k: v for k, v in params.items() if v is not None})
        mlflow.log_metrics(metrics)
        for a in artifacts:
            if a.exists():
                mlflow.log_artifact(str(a))
        # cloudpickle: newer MLflow defaults to skops, which rejects this pipeline's numpy dtypes
        try:
            mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle")  # MLflow >= 3
        except TypeError:
            mlflow.sklearn.log_model(pipe, artifact_path="model",
                                     serialization_format="cloudpickle")                     # MLflow 2.x
        except Exception as e:  # never lose a training run because of model logging
            log.warning("mlflow log_model failed (%s); logging the joblib file instead", e)
            tmp = Path(f"{name}.joblib")
            joblib.dump(pipe, tmp)
            mlflow.log_artifact(str(tmp))
            tmp.unlink()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "models")
    ap.add_argument("--models", default="lr,xgb", help="comma list from: lr, xgb, dt")
    ap.add_argument("--cv", type=int, default=5, help="number of CV folds on train (0 = skip CV)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample", type=int, default=None, help="stratified subsample of train (dev)")
    ap.add_argument("--balanced", action="store_true",
                    help="class_weight='balanced' / scale_pos_weight (hurts PD calibration)")
    ap.add_argument("--mlflow", action="store_true", help="log each model as an MLflow run")
    ap.add_argument("--experiment", default="home-credit-training")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    out_dir = args.out_dir
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((args.processed_dir / "feature_metadata.json").read_text())
    num_cols, cat_cols = meta["numeric_features"], meta["categorical_features"]

    with timer("load data"):
        X_train, y_train, X_test, y_test = load_splits(args.processed_dir)
        # float64 -> float32 halves memory; the full run otherwise exceeds free Colab's ~12 GB RAM
        for df in (X_train, X_test):
            f64 = df.select_dtypes("float64").columns
            df[f64] = df[f64].astype(np.float32)
        gc.collect()
        if args.sample and args.sample < len(X_train):
            X_train, _, y_train, _ = train_test_split(X_train, y_train, train_size=args.sample,
                                                      stratify=y_train, random_state=args.seed)
            X_train, y_train = X_train.reset_index(drop=True), y_train.reset_index(drop=True)
        log.info("train %s (default rate %.4f) | test %s (default rate %.4f) | %d num + %d cat features",
                 X_train.shape, y_train.mean(), X_test.shape, y_test.mean(), len(num_cols), len(cat_cols))

    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    results, test_preds, fitted = {}, {}, {}

    for name in models:
        log.info("==== %s ====", name)
        run_params = {"model": name, "balanced": args.balanced, "cv_folds": args.cv,
                      "seed": args.seed, "n_train": len(X_train), **PARAMS[name]}

        xgb_n = None
        if name == "xgb":
            with timer("xgb early stopping"):
                xgb_n = xgb_best_iteration(X_train, y_train, num_cols, cat_cols,
                                           args.seed, args.balanced, pos_weight)
            run_params["n_estimators"] = xgb_n
            run_params.pop("early_stopping_rounds", None)

        pipe = build_pipeline(name, num_cols, cat_cols, args.seed, args.balanced, pos_weight, xgb_n)

        res = {}
        if args.cv and args.cv > 1:
            with timer(f"{name} {args.cv}-fold CV"):
                cv_res, _ = cross_validate(pipe, X_train, y_train, args.cv, args.seed)
            res.update(cv_res)
            log.info("%s CV AUC %.4f ± %.4f", name, res["cv_roc_auc_mean"], res["cv_roc_auc_std"])

        with timer(f"{name} fit on full train"):
            pipe.fit(X_train, y_train)

        p_test = pipe.predict_proba(X_test)[:, 1]
        res.update({f"test_{k}": v for k, v in compute_metrics(y_test, p_test).items()})
        log.info("%s TEST AUC %.4f | Gini %.4f | KS %.4f | PR-AUC %.4f",
                 name, res["test_roc_auc"], res["test_gini"], res["test_ks"], res["test_pr_auc"])

        joblib.dump(pipe, out_dir / f"{name}.joblib")
        results[name] = {"params": run_params, "metrics": res}
        test_preds[name] = p_test
        fitted[name] = pipe

    # Explainability plots
    artifacts = {m: [] for m in models}
    if "lr" in fitted:
        plot_lr_coefficients(fitted["lr"], fig_dir).to_csv(out_dir / "lr_coefficients.csv", index=False)
        artifacts["lr"] += [fig_dir / "lr_coefficients.png"]
    if "xgb" in fitted:
        plot_xgb_importance(fitted["xgb"], fig_dir).to_csv(out_dir / "xgb_feature_importance.csv", index=False)
        artifacts["xgb"] += [fig_dir / "xgb_feature_importance.png"]
    plot_curves(y_test.values, test_preds, fig_dir)

    # Champion = best CV AUC (chosen on train only); falls back to test AUC if CV was skipped
    key = "cv_roc_auc_mean" if args.cv and args.cv > 1 else "test_roc_auc"
    champion = max(results, key=lambda m: results[m]["metrics"][key])
    summary = {"champion": champion, "selected_by": key, "models": results,
               "data": {"processed_dir": str(args.processed_dir), "n_train": len(X_train),
                        "n_test": len(X_test), "train_default_rate": float(y_train.mean()),
                        "test_default_rate": float(y_test.mean())}}
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))

    pred_df = pd.DataFrame({ID_COL: X_test[ID_COL].values, TARGET: y_test.values})
    for name, p in test_preds.items():
        pred_df[f"score_{name}"] = p
    pred_df.to_csv(out_dir / "test_predictions.csv", index=False)

    if args.mlflow:
        for name in models:
            log_to_mlflow(name, fitted[name], results[name]["params"], results[name]["metrics"],
                          artifacts[name] + [fig_dir / "test_roc_pr_calibration.png", out_dir / "metrics.json"],
                          args.experiment)

    # Console summary
    rows = []
    for name, r in results.items():
        m = r["metrics"]
        rows.append({"model": name,
                     "cv_auc": f"{m['cv_roc_auc_mean']:.4f} ± {m['cv_roc_auc_std']:.4f}" if "cv_roc_auc_mean" in m else "-",
                     "test_auc": round(m["test_roc_auc"], 4), "test_gini": round(m["test_gini"], 4),
                     "test_ks": round(m["test_ks"], 4), "test_pr_auc": round(m["test_pr_auc"], 4),
                     "test_brier": round(m["test_brier"], 5)})
    print("\n" + pd.DataFrame(rows).to_string(index=False))
    print(f"\nChampion (by {key}): {champion}   ->  {out_dir / (champion + '.joblib')}")


if __name__ == "__main__":
    main()
