# Production-Grade MLOps Pipeline for Retail Credit Risk Prediction and Monitoring

An end-to-end MLOps pipeline that predicts the **probability of default (PD)** for retail loan applicants
on the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) dataset,
serves the model as a containerised API, and monitors it in production for data drift, data-quality
problems and performance decay.

| Stage | What we built | Tools |
|---|---|---|
| 1. Data engineering & EDA | 7-table join, cleaning, 500+ aggregated features, leakage-safe split and preprocessor | pandas, scikit-learn |
| 2. Model training | Logistic Regression baseline vs. XGBoost challenger, CV-based champion selection | scikit-learn, XGBoost, MLflow |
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
        │                          src/train.py ──► models/xgb.joblib ──► Docker: FastAPI /predict_batch
        │                         (LR vs XGBoost,     (champion)                        │
        │                          5-fold CV, MLflow)                                    ▼
        ▼                                                           deployment/inference.py (scores + metrics)
 notebooks/eda.ipynb ──► reports/figures/                                               │
                                                                                         ▼
                                                     monitoring/monitoring.py ── schema · data quality ·
                                                       feature drift · score PSI · performance vs baseline
                                                                                         │
                                                     reports/monitoring/  index.html · alerts · Evidently UI
```

## Key results

**Model (61,502-row stratified holdout, never used for model selection)**

| Model | CV ROC-AUC | Test ROC-AUC | Test Gini | Test KS | Test PR-AUC | Test Brier |
|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.7740 ± 0.0014 | 0.7772 | 0.5544 | 0.4199 | 0.2648 | 0.0667 |
| **XGBoost (champion)** | **0.7903 ± 0.0027** | **0.7939** | **0.5879** | **0.4488** | **0.2973** | **0.0651** |

**Model selection: AutoML screen, then every candidate on the full training data.** We wanted to compare more
than a baseline and one challenger, so model selection is AutoML-driven. Step 1, FLAML screens five learners on a
50,000-row stratified train sample (3-fold CV):

| Rank | Learner | Family | Best CV ROC-AUC |
|---|---|---|---|
| 1 | LightGBM | Gradient-boosted trees | 0.7673 |
| 2 | L1 logistic regression | Linear | 0.7584 |
| 3 | Random forest | Bagged trees | 0.7345 |
| 4 | Extra trees | Bagged trees | 0.7327 |
| 5 | XGBoost | Gradient-boosted trees | 0.7225 |

Step 2, `src/select_model.py` maps every learner FLAML searched to a full-data candidate, adds the LR baseline,
and evaluates all of them on the **full training split with the same 3 CV folds**. The champion is the highest
CV ROC-AUC, chosen by the script (nothing hard-coded):

| Rank | Model | Family | CV ROC-AUC (full train, same folds) |
|---|---|---|---|
| 1 | **XGBoost (champion)** | Gradient-boosted trees | **0.7903 ± 0.0027** |
| 2 | LightGBM | Gradient-boosted trees | 0.7895 ± 0.0027 |
| 3 | Logistic regression (baseline) | Linear | 0.7740 ± 0.0014 |
| 4 | Random forest | Bagged trees | 0.7634 ± 0.0041 |
| 5 | Extra trees | Bagged trees | 0.7564 ± 0.0038 |

**Selection metric:** ROC-AUC is the single metric used to choose the model (mean over the CV folds, train
only). Gini, KS, PR-AUC, Brier score and log loss are reported and monitored, but they do not decide the
ranking. XGBoost and LightGBM are within one fold standard deviation of each other; XGBoost ranks first and
is the model already deployed. Random forest and extra trees use standard, untuned settings. Details:
[`reports/automl/`](reports/automl/), [`reports/model_selection/`](reports/model_selection/).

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

# 2. Train
python src/automl.py --mlflow                # AutoML (FLAML): compare algorithm families, ~12 min
python src/train.py --cv 3                   # LR + XGBoost; add --mlflow to log runs, then `mlflow ui`
python src/select_model.py --mlflow          # all AutoML candidates on full train, same folds; picks the champion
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
│   ├── automl.py         # stage 2a: FLAML AutoML screen of algorithm families (train sample)
│   ├── train.py          # stage 2b: LR baseline / XGBoost, CV, test metrics, MLflow logging
│   ├── select_model.py   # stage 2c: every AutoML candidate on full train, same folds -> champion
│   └── register_model.py # stage 2d: register the champion in the MLflow Model Registry
├── deployment/           # stage 3: FastAPI app, Dockerfile, inference client
├── monitoring/           # stage 4: reference profile, drift scenarios, checks, stream simulation
├── tests/                # pytest suites + synthetic data generator
└── reports/
    ├── figures/          # EDA plots
    ├── automl/           # AutoML leaderboard, best configs, search plots
    ├── model_selection/  # full-data leaderboard, cached CV results, chart
    ├── inference/        # API metrics per scenario
    └── monitoring/       # summaries, alerts, dashboard, comparison table
```

## Detailed documentation

| Topic | Where |
|---|---|
| Data sources, table grain, processed outputs, leakage safeguards | [`data/README.md`](data/README.md), docstring of [`src/preprocessing.py`](src/preprocessing.py) |
| Model training: validation design, hyperparameters, all CLI options | docstring of [`src/train.py`](src/train.py), [Model training details](#model-training-details) below |
| API contract, configuration, inference results, latency | [`deployment/README.md`](deployment/README.md) |
| Monitoring design, thresholds, scenarios, stream simulation | [`monitoring/README.md`](monitoring/README.md) |

## Model training details

```bash
python src/train.py                         # LR baseline + XGBoost challenger, 5-fold CV on train
python src/train.py --models lr,xgb,dt      # also a decision tree
python src/train.py --mlflow                # log params / metrics / models to MLflow
python src/train.py --sample 50000 --cv 3   # quick dev run
```

- The champion is picked by **CV ROC-AUC on train**; the 20% holdout is scored once at the end.
- Train 246,005 rows / test 61,502 rows; 583 numeric + 14 categorical features (686 after one-hot).
- XGBoost: 656 trees by early stopping on a 10% validation slice (val AUC 0.7919), `learning_rate=0.05`,
  `max_depth=5`, subsample/colsample 0.8/0.5, `reg_lambda=5`. CV, validation and test AUC agree.
- No class re-weighting, and both models are well calibrated on the test set, so scores are used directly as PDs.
- Top XGBoost features (gain): `EXT_SOURCE_MEAN/MAX/MIN`, education, bureau debt-to-credit ratio.
- Outputs in `models/`: `lr.joblib`, `xgb.joblib` (full pipelines on raw `test.csv` columns), `metrics.json`,
  `test_predictions.csv`, `figures/`.

### AutoML: choosing the algorithm family

`src/automl.py` runs FLAML on a 50,000-row stratified sample of the **train** split (the test set is not
used) with the same preprocessing as the LR baseline. It searches five learners under a fixed time budget,
scored by 3-fold CV ROC-AUC: LightGBM and XGBoost (gradient-boosted trees), random forest and extra trees
(bagged trees), and L1 logistic regression (linear). Outputs in `reports/automl/`: `leaderboard.json`
(best CV ROC-AUC, trials and search time per learner), `family_summary.json`, `best_configs.json`,
`search_history.json`, `automl_leaderboard.png`, `automl_search_progress.png`; with `--mlflow` the search
is also an MLflow run. The full FLAML trial log and the MLflow store are in the team Drive folder
`credit-risk-mlops/automl/`.

Within the budget XGBoost got only 4 trials (vs. 15 for LightGBM), so sample scores are only a screen. The
search ran 826 s for a 600 s budget because FLAML lets the running trial finish.

### Model selection on the full training data

```bash
python src/select_model.py                   # candidates from reports/automl/leaderboard.json + LR baseline
python src/select_model.py --top-families 2  # only the two best AutoML families
python src/select_model.py --refit --mlflow  # refit the champion, score the test set once, log to MLflow
```

`src/select_model.py` reads the AutoML leaderboard, maps each FLAML learner to a full-data candidate
(`lgbm`, `xgboost` → boosted trees; `rf`, `extra_tree` → bagged trees; `lrl1` → the LR baseline), and runs
every candidate on the full training split with the same `StratifiedKFold(3, shuffle=True, random_state=42)`
folds. Boosted trees pick their tree count by early stopping on a 10% train slice, as in `train.py`. The
champion is the highest mean CV ROC-AUC; the test set is used only by `--refit`, after selection. Adding a
model means adding one entry to the `CANDIDATES` registry. CV results are cached in
`reports/model_selection/cv_results.json`, keyed by each candidate's settings, so reruns only train new or
changed candidates. Outputs: `leaderboard.json`, `leaderboard.png`.
FLAML is installed without the `[automl]` extra, because that extra pins `xgboost<3` and would conflict with
the xgboost version the deployed model was trained with.

### Model registry

```bash
python src/register_model.py                 # registers models/<champion>.joblib as home-credit-pd, alias "champion"
```

The champion is read from `reports/model_selection/leaderboard.json` (fallback: `models/metrics.json`).
The registered model is the same fitted pipeline the API serves (nothing is retrained), with its test
metrics attached. The API can load it with `MODEL_URI=models:/home-credit-pd@champion`.

## Limitations and future work

- **Validation:** no out-of-time validation is possible on this dataset; XGBoost's tree count is chosen on a
  train slice and reused in CV, so CV AUC is slightly optimistic (test AUC is unaffected).
- **Serving:** the API takes pre-computed feature rows; computing aggregates from raw tables at request time
  would need a feature store.
- **Monitoring:** batch runs by hand or scheduler (`--fail-on-alert` for cron/CI), alerts go to files and the
  console. In real lending, labels arrive months later, so drift and data-quality checks would be the early
  warning and performance a lagging check. Thresholds are reasoned defaults, not tuned on past incidents.

## Team

| Member | Responsibility |
|---|---|
| **Ning** | Data engineering & EDA (`src/preprocessing.py`, `notebooks/`, `data/`) |
| **Rebecca** | AutoML, model training, experiment tracking & model registry (`src/automl.py`, `src/train.py`, `src/select_model.py`, `src/register_model.py`) |
| **Mike** | Deployment & inference (`deployment/`, `tests/test_api.py`) |
| **Rita** | Production monitoring & drift simulation (`monitoring/`, `tests/test_monitoring.py`) |
