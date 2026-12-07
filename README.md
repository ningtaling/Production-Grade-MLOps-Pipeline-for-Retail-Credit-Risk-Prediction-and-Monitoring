# Production-Grade MLOps Pipeline for Retail Credit Risk Prediction and Monitoring

An end-to-end MLOps pipeline that predicts the **probability of default (PD)** for retail loan applicants
on the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) dataset,
serves the model as a containerised API, and monitors it in production for data drift, data-quality
problems and performance decay.

| Stage | What we built | Tools |
|---|---|---|
| 1. Data engineering & EDA | 7-table join, cleaning, 500+ aggregated features, leakage-safe split and preprocessor | pandas, scikit-learn |
| 2. Model selection & training | AutoML (FLAML) selects the top model family; its models are trained on the full training data with the same CV folds; the best one is compared with a logistic regression baseline; champion by CV ROC-AUC, registered in MLflow | FLAML, scikit-learn, XGBoost, LightGBM, MLflow |
| 3. Deployment & inference | REST prediction service in Docker, client that scores the holdout through it | FastAPI, Docker |
| 4. Monitoring & drift simulation | 5 monitoring signals, 5 failure scenarios, alerts and a dashboard | Evidently AI |

## Architecture

```
 Kaggle raw tables (7)                                                     data/monitoring/<scenario>_test.csv
        │                                                                               ▲
        ▼                                                                               │ drift_test.py
 src/preprocessing.py ──► data/processed/ train.csv · test.csv · preprocessor.joblib ───┤
        │                                   │                                           │
        │                                   ▼                                           ▼
        │                 src/automl.py ──► src/select_model.py                         │
        │                 (FLAML screen,    (top family on full train, same 3 folds,    │
        │                  top family)      best model vs LR baseline)  ─► src/train.py │
        │                                   └─────► models/xgb.joblib ──► Docker: FastAPI /predict_batch
        │                                        (champion)                              ▼
        ▼                                                           deployment/inference.py (scores + metrics)
 notebooks/eda.ipynb ──► reports/figures/                                               │
                                                                                         ▼
                                                     monitoring/monitoring.py ── schema · data quality ·
                                                       feature drift · score PSI · performance vs baseline
                                                                                         │
                                                     reports/monitoring/  index.html · alerts · Evidently UI
```

## Key results

**Model selection (stage 2).** All selection uses 3-fold stratified CV on the training split, with the
preprocessing refit inside every fold; the test set is scored once at the end; ROC-AUC is the selection metric.

1. **AutoML selects the model family** (`src/automl.py`): FLAML searches five learners from three algorithm
   families on the training split (reported run: 50,000-row stratified sample, 10-minute budget). Families are
   ranked by their best learner: gradient-boosted trees 0.7673, linear 0.7584, bagged trees 0.7345. The top
   family, **gradient-boosted trees**, is selected; the others are screened out.
2. **Full-data training of the selected family** (`src/select_model.py`): XGBoost and LightGBM are trained on
   the **full training split with the same 3 CV folds**; the higher CV ROC-AUC is the best model.
3. **Comparison with the baseline:** the logistic regression baseline is trained the same way, on the same
   folds. The best model becomes champion only if it beats the baseline (nothing hard-coded).

| Rank | Model | Family | CV ROC-AUC (full train, same 3 folds) |
|---|---|---|---|
| 1 | **XGBoost (best model → champion)** | Gradient-boosted trees | **0.7903 ± 0.0027** |
| 2 | LightGBM | Gradient-boosted trees | 0.7895 ± 0.0027 |
| 3 | Logistic regression (baseline) | Linear | 0.7740 ± 0.0014 |
| – | Random forest *(screened out, check only)* | Bagged trees | 0.7634 ± 0.0041 |
| – | Extra trees *(screened out, check only)* | Bagged trees | 0.7564 ± 0.0038 |

**Selection metric:** ROC-AUC is the single metric used to choose the model (mean over the CV folds, train
only). Gini, KS, PR-AUC, Brier score and log loss are reported and monitored, but they do not decide the
ranking. XGBoost is the best model of the selected family (LightGBM is within one fold standard deviation)
and beats the baseline by 0.016, so it is the champion and the deployed model. **Screen check:** we also ran the two screened-out bagged-tree models on the full data
once (standard, untuned settings); they are the weakest, which confirms the AutoML screen. Details:
[`reports/automl/`](reports/automl/), [`reports/model_selection/`](reports/model_selection/).

**Champion vs baseline on the 61,502-row stratified holdout** (scored once, never used for selection):

| Model | CV ROC-AUC | Test ROC-AUC | Test Gini | Test KS | Test PR-AUC | Test Brier |
|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.7740 ± 0.0014 | 0.7772 | 0.5544 | 0.4199 | 0.2648 | 0.0667 |
| **XGBoost (champion)** | **0.7903 ± 0.0027** | **0.7939** | **0.5879** | **0.4488** | **0.2973** | **0.0651** |

**Deployment:** the Docker API reproduces the offline scores on all 61,502 test rows
(max |API − offline| = 3e-08, ROC-AUC 0.7939), at about 2,000 rows/s.

**Monitoring (all test rows sent through the deployed API)**

| Scenario | Status | ROC-AUC | What fired |
|---|---|---|---|
| original (baseline) | OK | 0.7939 | nothing (thresholds stay quiet on clean data) |
| economic_shock (income × 0.3, credit × 2) | WARNING | 0.7810 | feature drift 7/29, out-of-range values, score drift |
| ext_source_shuffle (concept drift) | CRITICAL | 0.7061 | performance drop only: feature drift is blind to it |
| out_of_bounds (impossible values) | CRITICAL | 0.7931 | business-rule violations on 20% of rows |
| column_swap (ETL bug) | WARNING | 0.7939 | drift on the 2 swapped columns |
| schema_change (broken contract) | CRITICAL | – | schema check; API rejects the batch with HTTP 422 |

No single signal catches every failure, which is why the monitor combines five of them.

![Monitoring dashboard](reports/monitoring/figures/index_dashboard.png)

## Exploratory data analysis

<p>
  <img src="reports/figures/01_target_distribution.png" width="32%">
  <img src="reports/figures/04_numeric_kde_by_target.png" width="32%">
  <img src="reports/figures/03_days_employed_anomaly.png" width="32%">
</p>

- **Imbalanced target (8.07% default)** → ROC-AUC/KS/PR-AUC instead of accuracy, stratified 80/20 split.
- **Heavy missingness** in building-related columns → drop features > 95% missing (decided on train only),
  impute the rest, keep missing-count features because missingness carries signal.
- **`DAYS_EMPLOYED = 365243` placeholder** (mostly pensioners) → set to NaN plus an anomaly flag.
- **`EXT_SOURCE_*`, age and employment length** are the strongest application-level signals.
- **No out-of-time split is possible:** every date is relative to each applicant's own application day.

Full analysis: [`notebooks/eda.ipynb`](notebooks/eda.ipynb) (executed version: `notebooks/eda_executed.ipynb`).

## Quickstart

Data and model files are not in Git (raw data ≈ 2.5 GB). Everyone regenerates the same splits with the
same script and seed; fitted models are also in the team Drive folder `credit-risk-mlops/models`.

```bash
git clone https://github.com/ningtaling/Production-Grade-MLOps-Pipeline-for-Retail-Credit-Risk-Prediction-and-Monitoring.git
cd Production-Grade-MLOps-Pipeline-for-Retail-Credit-Risk-Prediction-and-Monitoring
pip install -r requirements.txt

# 1. Data: download Kaggle data into data/raw/ (see data/README.md), then
python src/preprocessing.py                  # ~5 min, 8–12 GB RAM (--nrows 50000 for a quick run)

# 2. Model selection & training (add --mlflow to log runs, then `mlflow ui`)
python src/automl.py --mlflow                # AutoML screen; defaults to the full train split, 60-min budget
                                             #   (reported run: --sample 50000 --time-budget 600)
python src/select_model.py --mlflow          # top AutoML family on full train, best model vs baseline
python src/train.py --cv 3                   # fit baseline + champion, test metrics, plots, models/*.joblib
python src/register_model.py                 # register the champion in the MLflow Model Registry

# 3. Deploy
cp models/xgb.joblib deployment/model/model.joblib
cp data/processed/feature_metadata.json models/metrics.json deployment/model/
docker build -f deployment/Dockerfile -t credit-risk-api .
docker run --rm -p 8000:8000 credit-risk-api                     # Swagger UI: http://localhost:8000/docs
python deployment/inference.py --reference-predictions models/test_predictions.csv

# 4. Monitor (separate environment: Evidently needs pandas 2.x)
python -m venv .venv-monitoring && source .venv-monitoring/bin/activate
pip install -r monitoring/requirements.txt
bash monitoring/run_all.sh                   # API must be running; ~6 min
open reports/monitoring/index.html           # or: evidently ui --workspace monitoring/workspace --port 8001
```

No local machine with enough RAM? [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb) runs the
pipeline on Google Colab (use `--cv 3` on the free tier).

### Tests

```bash
pytest tests/ -q        # API contract tests + 14 monitoring tests (run on synthetic data, no Kaggle files needed)
```

## Repository structure

```
├── data/                 # not in Git; README explains download + processing
├── notebooks/            # EDA, Colab runner, preprocessing log
├── src/
│   ├── preprocessing.py  # stage 1: joins, cleaning, feature engineering, split, preprocessor
│   ├── automl.py         # stage 2a: AutoML (FLAML) screen of algorithm families
│   ├── select_model.py   # stage 2b: top family on full train, best model vs baseline -> champion
│   ├── train.py          # stage 2c: fit baseline + champion, test metrics, plots, MLflow logging
│   └── register_model.py # stage 2d: register the champion in the MLflow Model Registry
├── deployment/           # stage 3: FastAPI app, Dockerfile, inference client
├── monitoring/           # stage 4: reference profile, drift scenarios, checks, stream simulation
├── tests/                # pytest suites + synthetic data generator
└── reports/
    ├── figures/          # EDA plots
    ├── automl/           # AutoML leaderboard, best configs, search plots
    ├── model_selection/  # full-data leaderboard, screen check, cached CV results, chart
    ├── inference/        # API metrics per scenario
    └── monitoring/       # summaries, alerts, dashboard, comparison table
```

## Detailed documentation

| Topic | Where |
|---|---|
| Data sources, table grain, processed outputs, leakage safeguards | [`data/README.md`](data/README.md), docstring of [`src/preprocessing.py`](src/preprocessing.py) |
| Model selection & training: AutoML family selection, champion vs baseline, validation design, hyperparameters, CLI options | docstrings of [`src/automl.py`](src/automl.py), [`src/select_model.py`](src/select_model.py), [`src/train.py`](src/train.py); [Model selection and training details](#model-selection-and-training-details) below |
| API contract, configuration, inference results, latency | [`deployment/README.md`](deployment/README.md) |
| Monitoring design, thresholds, scenarios, stream simulation | [`monitoring/README.md`](monitoring/README.md) |

## Model selection and training details

The pipeline runs in four steps; every step uses the training split only, and the 20% holdout is scored once
at the end.

### 1. AutoML screen (`src/automl.py`)

```bash
python src/automl.py --mlflow                          # full train split, 60-minute budget
python src/automl.py --sample 50000 --time-budget 600  # the reported run (fits free Colab)
```

FLAML searches five learners, scored by 3-fold CV ROC-AUC, with the same preprocessing as the LR baseline:
LightGBM and XGBoost (gradient-boosted trees), random forest and extra trees (bagged trees), and L1 logistic
regression (linear). We chose these five to cover the three main families of tabular models; FLAML supports
more (`--estimators`). The family of each learner is a fixed mapping in the code, by how the algorithm works
(boosting, bagging, linear). Outputs in `reports/automl/`: `leaderboard.json` (best CV ROC-AUC, trials and
search time per learner), `family_summary.json`, `best_configs.json`, `search_history.json` and two figures;
with `--mlflow` the search is an MLflow run (experiment `home-credit-automl`). The full FLAML trial log is in
the team Drive folder `credit-risk-mlops/automl/`.

Within the reported budget XGBoost got only 4 trials (vs. 15 for LightGBM), so a single learner's sample
score depends on how much search time it received. That is why the selection is made by family, not by
learner. The search ran 826 s for a 600 s budget because FLAML lets the running trial finish. FLAML is
installed without the `[automl]` extra, because that extra pins `xgboost<3` and would conflict with the
xgboost version the deployed model was trained with.

### 2. Full-data training of the top family, then vs the baseline (`src/select_model.py`)

```bash
python src/select_model.py                   # top AutoML family on full train, then vs the LR baseline
python src/select_model.py --top-families 0  # every family AutoML searched
python src/select_model.py --refit --mlflow  # refit the champion, score the test set once, log to MLflow
```

The script reads the AutoML leaderboard, ranks families by their best learner and keeps the top
`--top-families` (default 1). Every model of the selected family, and the logistic regression baseline, is
trained on the full training split with the same `StratifiedKFold(3, shuffle=True, random_state=42)` folds;
boosted trees pick their tree count by early stopping on a 10% train slice. The best model by mean CV ROC-AUC
becomes champion only if it beats the baseline; otherwise the baseline stays champion. Screened-out models are
never trained by the script; if the CV cache already holds a result for one (here from a single full-data run
of random forest and extra trees), it is reported under `screen_check` and never competes for champion. Adding
a model means adding one entry to the `CANDIDATES` registry. CV results are cached in
`reports/model_selection/cv_results.json`, keyed by each model's settings, so reruns only train new or changed
models. Outputs: `leaderboard.json` (roles, champion, `champion_beats_baseline`), `leaderboard.png`.

### 3. Final fit and test report (`src/train.py`)

```bash
python src/train.py --cv 3                  # LR baseline + XGBoost champion
python src/train.py --models lr,xgb,dt      # also a decision tree
python src/train.py --sample 50000 --cv 3   # quick dev run
```

- Train 246,005 rows / test 61,502 rows; 583 numeric + 14 categorical features (686 after one-hot).
- XGBoost: 656 trees by early stopping on a 10% validation slice (val AUC 0.7919), `learning_rate=0.05`,
  `max_depth=5`, subsample/colsample 0.8/0.5, `reg_lambda=5`. CV, validation and test AUC agree.
- No class re-weighting, and both models are well calibrated on the test set, so scores are used directly as PDs.
- Top XGBoost features (gain): `EXT_SOURCE_MEAN/MAX/MIN`, education, bureau debt-to-credit ratio.
- Outputs in `models/`: `lr.joblib`, `xgb.joblib` (full pipelines on raw `test.csv` columns), `metrics.json`,
  `test_predictions.csv`, `figures/`.

### 4. Model registry (`src/register_model.py`)

```bash
python src/register_model.py                 # registers models/<champion>.joblib as home-credit-pd, alias "champion"
```

The champion is read from `reports/model_selection/leaderboard.json` (fallback: `models/metrics.json`).
The registered model is the same fitted pipeline the API serves (nothing is retrained), with its metrics
attached. The API can load it with `MODEL_URI=models:/home-credit-pd@champion`.

## Limitations and future work

- **Validation:** no out-of-time validation is possible on this dataset; XGBoost's tree count is chosen on a
  train slice and reused in CV, so CV AUC is slightly optimistic (test AUC is unaffected).
- **AutoML:** the reported screen used a 50,000-row sample and a 10-minute budget to fit free Colab; a full-data
  run with a longer budget (the script default) could find better configurations. Shortlisted models use
  fixed, documented settings rather than the AutoML configurations.
- **Serving:** the API takes pre-computed feature rows; computing aggregates from raw tables at request time
  would need a feature store.
- **Monitoring:** batch runs by hand or scheduler (`--fail-on-alert` for cron/CI), alerts go to files and the
  console. In real lending, labels arrive months later, so drift and data-quality checks would be the early
  warning and performance a lagging check. Thresholds are reasoned defaults, not tuned on past incidents.

## Team

| Member | Responsibility |
|---|---|
| **Ning** | Data engineering & EDA (`src/preprocessing.py`, `notebooks/`, `data/`) |
| **Rebecca** | AutoML, model training, experiment tracking & model registry (`src/automl.py`, `src/select_model.py`, `src/train.py`, `src/register_model.py`) |
| **Mike** | Deployment & inference (`deployment/`, `tests/test_api.py`) |
| **Rita** | Production monitoring & drift simulation (`monitoring/`, `tests/test_monitoring.py`) |
