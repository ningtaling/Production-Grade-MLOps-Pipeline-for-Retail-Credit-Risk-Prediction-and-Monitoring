# Production-Grade-MLOps-Pipeline-for-Retail-Credit-Risk-Prediction-and-Monitoring
Production-Grade MLOps Pipeline for Retail Credit Risk Prediction and Monitoring

## Model training

Run after `src/preprocessing.py` has produced `data/processed/`:

```bash
python src/train.py                         # LR baseline + XGBoost challenger, 5-fold CV on train (use --cv 3 on free Colab)
python src/train.py --models lr,xgb,dt      # also a decision tree
python src/train.py --mlflow                # log params / metrics / models to MLflow (then: mlflow ui)
python src/train.py --sample 50000 --cv 3   # quick dev run
```

- Test set (20% holdout) is scored once at the end; the champion is picked by **CV ROC-AUC on train**.
- Outputs in `models/`: `lr.joblib`, `xgb.joblib` (full pipelines: `pipe.predict_proba(test_df)[:, 1]` works on raw `test.csv` columns), `metrics.json`, `test_predictions.csv` (`SK_ID_CURR`, `TARGET`, one score column per model, for monitoring), `figures/`.
- Metrics: ROC-AUC, Gini, KS, PR-AUC, Brier, log loss. No class re-weighting by default, so scores stay usable as PDs (`--balanced` to compare).

### Results (full data, 3-fold CV on train, 20% stratified holdout as test)

| Model | CV ROC-AUC | Test ROC-AUC | Test Gini | Test KS | Test PR-AUC | Test Brier |
|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.7740 ± 0.0014 | 0.7772 | 0.5544 | 0.4199 | 0.2648 | 0.0667 |
| **XGBoost (challenger, champion)** | **0.7903 ± 0.0027** | **0.7939** | **0.5879** | **0.4488** | **0.2973** | **0.0651** |

- Train 246,005 rows / test 61,502 rows, default rate 8.07% in both; 583 numeric + 14 categorical features (686 after one-hot).
- XGBoost: 656 trees chosen by early stopping on a 10% validation slice of train (val AUC 0.7919), `learning_rate=0.05`, `max_depth=5`, subsample/colsample 0.8/0.5, `reg_lambda=5`. CV, validation and test AUC agree, so no sign of overfitting.
- Both models are well calibrated on the test set (calibration curve close to the diagonal), so scores can be used as PDs without re-calibration.
- Top XGBoost features (gain): `EXT_SOURCE_MEAN`, `EXT_SOURCE_MAX`, `EXT_SOURCE_MIN`, education, bureau debt-to-credit ratio.
- Fitted models, `metrics.json`, `test_predictions.csv` and figures are not in Git (size); they are shared in the team Google Drive folder `credit-risk-mlops/models`.

Limitations: no out-of-time validation is possible (dates are relative to each application); LR uses median imputation without missing-value indicators; the XGBoost tree count is selected on a train slice and reused in CV, so CV AUC is slightly optimistic (test AUC is unaffected).

## Deployment & inference

FastAPI + Docker prediction service and the client that scores the test set through it: see [`deployment/README.md`](deployment/README.md).

```bash
docker build -f deployment/Dockerfile -t credit-risk-api .
docker run --rm -p 8000:8000 credit-risk-api                         # API docs at http://localhost:8000/docs
python deployment/inference.py --reference-predictions models/test_predictions.csv
```

## Monitoring & drift simulation

Evidently AI monitoring of the deployed API, five drift / corruption scenarios, alert rules and a
dashboard: see [`monitoring/README.md`](monitoring/README.md).

```bash
pip install -r monitoring/requirements.txt      # separate env: Evidently needs pandas 2.x
bash monitoring/run_all.sh                       # API must be running (see above)
open reports/monitoring/index.html               # or: evidently ui --workspace monitoring/workspace --port 8001
```

| Run (61,502 test rows through the API) | Status | ROC-AUC | What fired |
|---|---|---|---|
| original (baseline) | OK | 0.7939 | nothing |
| economic_shock (income × 0.3, credit × 2) | WARNING | 0.7810 | feature drift 7/29, range, score drift |
| ext_source_shuffle (concept drift) | CRITICAL | 0.7061 | performance drop (feature drift blind) |
| out_of_bounds | CRITICAL | 0.7931 | business-rule violations on 20% of rows |
| column_swap | WARNING | 0.7939 | drift on the 2 swapped columns |
| schema_change | CRITICAL | – | schema check, API answers HTTP 422 |
