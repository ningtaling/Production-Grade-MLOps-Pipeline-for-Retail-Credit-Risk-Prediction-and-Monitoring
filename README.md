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

# 2. Train
python src/train.py --cv 3                   # LR + XGBoost; add --mlflow to log runs, then `mlflow ui`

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
│   └── train.py          # stage 2: LR / XGBoost / DT, CV, test metrics, MLflow logging
├── deployment/           # stage 3: FastAPI app, Dockerfile, inference client
├── monitoring/           # stage 4: reference profile, drift scenarios, checks, stream simulation
├── tests/                # pytest suites + synthetic data generator
└── reports/
    ├── figures/          # EDA plots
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
| **Rebecca** | Model training & experiment tracking (`src/train.py`) |
| **Mike** | Deployment & inference (`deployment/`, `tests/test_api.py`) |
| **Rita** | Production monitoring & drift simulation (`monitoring/`, `tests/test_monitoring.py`) |
