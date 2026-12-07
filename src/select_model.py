"""
AutoML-driven model selection on the full training data (assignment step #4).

Stage 2a (`src/automl.py`) runs FLAML on a 50k-row sample to screen algorithm families.
This script takes the learners FLAML searched, maps each one to a full-data candidate,
and evaluates every candidate on the FULL training split with the SAME 3-fold stratified
CV (StratifiedKFold, shuffle=True, random_state=seed), so all scores are directly
comparable. The champion is whichever candidate has the highest CV ROC-AUC: nothing about
the winner is hard-coded. The test set is used only after selection, to report the
champion once (`--refit`).

Candidate list
--------------
By default the candidates come from the AutoML leaderboard (`reports/automl/leaderboard.json`):
every learner FLAML searched is mapped to its full-data candidate below, and the logistic
regression baseline is always included. `--top-families K` keeps only the K best families
from the AutoML screen; `--models` overrides the list entirely.

    FLAML learner   ->  candidate   family
    lgbm            ->  lgbm        gradient-boosted trees (LightGBM)
    xgboost         ->  xgb         gradient-boosted trees (XGBoost)
    rf              ->  rf          bagged trees
    extra_tree      ->  et          bagged trees
    lrl1            ->  lr          linear (the L2 baseline from train.py stands in)

Boosted-tree candidates pick their number of trees by early stopping on a 10% stratified
slice of train (as in train.py). CV results are cached in
`reports/model_selection/cv_results.json`, keyed by each candidate's settings, so a rerun
only trains candidates that are new or changed.

Usage
-----
    python src/select_model.py                       # candidates from the AutoML leaderboard
    python src/select_model.py --top-families 2      # only the two best AutoML families
    python src/select_model.py --refit --mlflow      # refit + score the champion, log to MLflow
    python src/select_model.py --models xgb,lgbm     # explicit candidate list
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

try:
    from src.preprocessing import build_preprocessor, load_splits
    from src.train import (PARAMS as TRAIN_PARAMS, PROJECT_ROOT, build_pipeline, build_tree_preprocessor,
                           compute_metrics, cross_validate, log_to_mlflow, timer)
except ModuleNotFoundError:
    from preprocessing import build_preprocessor, load_splits
    from train import (PARAMS as TRAIN_PARAMS, PROJECT_ROOT, build_pipeline, build_tree_preprocessor,
                       compute_metrics, cross_validate, log_to_mlflow, timer)

log = logging.getLogger("select_model")

# --------------------------------------------------------------------------- #
# Candidate registry: one entry per model family member. Adding a model = adding an entry.
# --------------------------------------------------------------------------- #
CANDIDATES = {
    "lr": {"label": "Logistic regression", "family": "Linear", "automl": ["lrl1", "lrl2"],
           "params": TRAIN_PARAMS["lr"], "early_stopping": False},
    "xgb": {"label": "XGBoost", "family": "Gradient-boosted trees", "automl": ["xgboost", "xgb_limitdepth"],
            "params": {k: v for k, v in TRAIN_PARAMS["xgb"].items() if k != "early_stopping_rounds"},
            "early_stopping": True},
    "lgbm": {"label": "LightGBM", "family": "Gradient-boosted trees", "automl": ["lgbm"],
             "params": {"n_estimators": 3000, "learning_rate": 0.05, "num_leaves": 31, "max_depth": -1,
                        "min_child_samples": 20, "subsample": 0.8, "subsample_freq": 1,
                        "colsample_bytree": 0.5, "reg_lambda": 5.0, "reg_alpha": 0.0},
             "early_stopping": True},
    "rf": {"label": "Random forest", "family": "Bagged trees", "automl": ["rf"],
           "params": {"n_estimators": 200, "max_features": "sqrt", "min_samples_leaf": 50,
                      "max_samples": 0.5, "bootstrap": True},
           "early_stopping": False},
    "et": {"label": "Extra trees", "family": "Bagged trees", "automl": ["extra_tree"],
           "params": {"n_estimators": 200, "max_features": "sqrt", "min_samples_leaf": 50,
                      "max_samples": 0.5, "bootstrap": True},
           "early_stopping": False},
}
BASELINE = "lr"
EARLY_STOPPING_ROUNDS = 100


def build(name: str, num_cols, cat_cols, seed: int, n_estimators: int | None = None) -> Pipeline:
    """Full sklearn pipeline (preprocessing + model) for one candidate."""
    p = dict(CANDIDATES[name]["params"])
    if n_estimators is not None:
        p["n_estimators"] = n_estimators
    if name in ("lr", "xgb"):  # reuse train.py so these are exactly the deployed definitions
        return build_pipeline(name, num_cols, cat_cols, seed, balanced=False, pos_weight=1.0,
                              xgb_n_estimators=p["n_estimators"] if name == "xgb" else None)
    if name == "lgbm":
        import lightgbm as lgb
        model = lgb.LGBMClassifier(**p, random_state=seed, n_jobs=-1, verbose=-1)
        return Pipeline([("pre", build_tree_preprocessor(num_cols, cat_cols)), ("model", model)])
    if name in ("rf", "et"):  # imputing preprocessor: NaN support in sklearn forests varies by version
        cls = RandomForestClassifier if name == "rf" else ExtraTreesClassifier
        return Pipeline([("pre", build_preprocessor(num_cols, cat_cols)),
                         ("model", cls(**p, random_state=seed, n_jobs=-1))])
    raise ValueError(f"unknown candidate {name!r}")


def best_n_estimators(name, X, y, num_cols, cat_cols, seed) -> int:
    """Early stopping on a 10% stratified slice of TRAIN (the test set is never touched)."""
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.1, stratify=y, random_state=seed)
    pipe = build(name, num_cols, cat_cols, seed)
    pre = pipe.named_steps["pre"].fit(X_tr)
    model = pipe.named_steps["model"]
    Z_tr, Z_val = pre.transform(X_tr), pre.transform(X_val)
    if name == "xgb":
        model.set_params(early_stopping_rounds=EARLY_STOPPING_ROUNDS, eval_metric="auc")
        model.fit(Z_tr, y_tr, eval_set=[(Z_val, y_val)], verbose=False)
        return int(model.best_iteration) + 1
    import lightgbm as lgb
    model.fit(Z_tr, y_tr, eval_set=[(Z_val, y_val)], eval_metric="auc",
              callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
    return int(model.best_iteration_)


def signature(name: str, cv: int, seed: int, n_train: int) -> str:
    blob = json.dumps({"name": name, "params": CANDIDATES[name]["params"], "cv": cv, "seed": seed,
                       "n_train": n_train}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def candidates_from_automl(path: Path, top_families: int | None) -> tuple[list[str], dict]:
    board = json.loads(path.read_text())["leaderboard"]
    learner_to_cand = {a: c for c, spec in CANDIDATES.items() for a in spec["automl"]}
    fam_score = {}
    for row in board:
        cand = learner_to_cand.get(row["learner"])
        if cand:
            fam = CANDIDATES[cand]["family"]
            fam_score[fam] = max(fam_score.get(fam, 0.0), row["best_cv_roc_auc"])
    keep = sorted(fam_score, key=fam_score.get, reverse=True)[:top_families] if top_families else list(fam_score)
    chosen = [learner_to_cand[r["learner"]] for r in board
              if r["learner"] in learner_to_cand and CANDIDATES[learner_to_cand[r["learner"]]]["family"] in keep]
    chosen = list(dict.fromkeys(chosen))  # de-duplicate, keep AutoML order
    if BASELINE not in chosen:
        chosen.append(BASELINE)
    return chosen, {"families_kept": keep, "family_best_automl_auc": fam_score}


def plot_leaderboard(rows: list[dict], champion: str, path: Path):
    rows = sorted(rows, key=lambda r: r["cv_roc_auc_mean"])
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(rows) + 1.2))
    colors = ["#2B1B5A" if r["name"] == champion else "#9AA5C4" for r in rows]
    ax.barh([r["label"] for r in rows], [r["cv_roc_auc_mean"] for r in rows],
            xerr=[r["cv_roc_auc_std"] for r in rows], color=colors, capsize=3)
    for i, r in enumerate(rows):
        ax.text(r["cv_roc_auc_mean"] + r["cv_roc_auc_std"] + 0.0015, i, f"{r['cv_roc_auc_mean']:.4f}",
                va="center", fontsize=9)
    ax.set_xlim(0.70, 0.80)
    ax.set(xlabel="CV ROC-AUC (full training data, same 3 folds)", title="Model selection leaderboard")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    ap.add_argument("--automl-leaderboard", type=Path,
                    default=PROJECT_ROOT / "reports" / "automl" / "leaderboard.json")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports" / "model_selection")
    ap.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    ap.add_argument("--models", default=None, help="explicit comma list, overrides the AutoML leaderboard")
    ap.add_argument("--top-families", type=int, default=None, help="keep the K best AutoML families")
    ap.add_argument("--cv", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--refit", action="store_true", help="refit the champion on full train and score test once")
    ap.add_argument("--mlflow", action="store_true")
    ap.add_argument("--experiment", default="home-credit-training")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)

    if args.models:
        names, screen = [m.strip() for m in args.models.split(",") if m.strip()], {"source": "--models"}
    elif args.automl_leaderboard.exists():
        names, screen = candidates_from_automl(args.automl_leaderboard, args.top_families)
        screen["source"] = str(args.automl_leaderboard.relative_to(PROJECT_ROOT)) \
            if args.automl_leaderboard.is_relative_to(PROJECT_ROOT) else str(args.automl_leaderboard)
    else:
        names, screen = list(CANDIDATES), {"source": "all candidates (no AutoML leaderboard found)"}
    unknown = [n for n in names if n not in CANDIDATES]
    if unknown:
        raise SystemExit(f"unknown candidates: {unknown}; choose from {list(CANDIDATES)}")
    log.info("candidates: %s", names)

    meta = json.loads((args.processed_dir / "feature_metadata.json").read_text())
    num_cols, cat_cols = meta["numeric_features"], meta["categorical_features"]
    with timer("load data"):
        X_train, y_train, X_test, y_test = load_splits(args.processed_dir)
        for df in (X_train, X_test):
            f64 = df.select_dtypes("float64").columns
            df[f64] = df[f64].astype(np.float32)
        gc.collect()

    cache_file = args.out_dir / "cv_results.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    rows = []
    for name in names:
        spec, sig = CANDIDATES[name], signature(name, args.cv, args.seed, len(X_train))
        if cache.get(name, {}).get("signature") == sig:
            log.info("%s: cached CV result (signature %s)", name, sig)
        else:
            log.info("==== %s ====", name)
            n_est = None
            if spec["early_stopping"]:
                with timer(f"{name} early stopping"):
                    n_est = best_n_estimators(name, X_train, y_train, num_cols, cat_cols, args.seed)
                log.info("%s: n_estimators = %d", name, n_est)
            with timer(f"{name} {args.cv}-fold CV"):
                cv_res, _ = cross_validate(build(name, num_cols, cat_cols, args.seed, n_est),
                                           X_train, y_train, args.cv, args.seed)
            cache[name] = {"signature": sig, "n_estimators": n_est, "metrics": cv_res}
            cache_file.write_text(json.dumps(cache, indent=2))  # save after every candidate
            if args.mlflow:
                import mlflow
                mlflow.set_experiment(args.experiment)
                with mlflow.start_run(run_name=f"select-{name}"):
                    mlflow.set_tags({"stage": "model_selection", "model_family": spec["family"]})
                    mlflow.log_params({"model": name, "cv_folds": args.cv, "seed": args.seed,
                                       **spec["params"], "n_estimators": n_est or spec["params"].get("n_estimators")})
                    mlflow.log_metrics(cv_res)
            gc.collect()
        m = cache[name]["metrics"]
        rows.append({"name": name, "label": spec["label"], "family": spec["family"],
                     "cv_roc_auc_mean": m["cv_roc_auc_mean"], "cv_roc_auc_std": m["cv_roc_auc_std"],
                     "n_estimators": cache[name].get("n_estimators")})

    rows.sort(key=lambda r: r["cv_roc_auc_mean"], reverse=True)
    champion = rows[0]["name"]
    for i, r in enumerate(rows, 1):
        r["rank"] = i
        r["gap_to_champion"] = r["cv_roc_auc_mean"] - rows[0]["cv_roc_auc_mean"]
    summary = {"protocol": {"cv_folds": args.cv, "seed": args.seed, "n_train": len(X_train),
                            "selection_metric": "cv_roc_auc_mean", "identical_folds": True},
               "candidate_screen": screen, "leaderboard": rows, "champion": champion}

    if args.refit:
        with timer(f"refit {champion} on full train"):
            pipe = build(champion, num_cols, cat_cols, args.seed, cache[champion].get("n_estimators"))
            pipe.fit(X_train, y_train)
        test = compute_metrics(y_test, pipe.predict_proba(X_test)[:, 1])
        summary["champion_test_metrics"] = test
        joblib.dump(pipe, args.models_dir / f"{champion}.joblib")
        log.info("champion %s TEST AUC %.4f -> %s", champion, test["roc_auc"], args.models_dir / f"{champion}.joblib")
        if args.mlflow:
            log_to_mlflow(f"champion-{champion}", pipe, {"model": champion, **CANDIDATES[champion]["params"]},
                          {**cache[champion]["metrics"], **{f"test_{k}": v for k, v in test.items()}},
                          [args.out_dir / "leaderboard.png"], args.experiment)

    (args.out_dir / "leaderboard.json").write_text(json.dumps(summary, indent=2))
    plot_leaderboard(rows, champion, args.out_dir / "leaderboard.png")

    print(f"\n{'rank':<6}{'model':<22}{'family':<26}{'CV ROC-AUC':>18}")
    for r in rows:
        print(f"{r['rank']:<6}{r['label']:<22}{r['family']:<26}"
              f"{r['cv_roc_auc_mean']:>10.4f} ± {r['cv_roc_auc_std']:.4f}")
    print(f"\nChampion (highest CV ROC-AUC): {CANDIDATES[champion]['label']}")


if __name__ == "__main__":
    main()
