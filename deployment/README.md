# Deployment & Inference (Mike)

Assignment steps **#5** (deploy the model for inference) and **#7** (use the test data
with the deployed model and validate the results).

```
models/xgb.joblib ──► deployment/model/ ──► Docker image ──► FastAPI (uvicorn :8000)
(src/train.py champion)                                         ▲        │
                                                                │ JSON   ▼ probabilities
                          data/processed/test.csv ──► deployment/inference.py ──► metrics + predictions
                                                                                    (to Rita)
```

| File | What it does |
|---|---|
| `app.py` | FastAPI service: `/health`, `/model_info`, `/predict`, `/predict_batch` |
| `Dockerfile` | Container image (Python 3.12 slim + model baked in, non-root, health check) |
| `requirements.txt` | Pinned runtime dependencies of the image |
| `inference.py` | Client: sends a test CSV to the deployed API, computes ROC-AUC / KS / Brier, saves results |
| `model/` | Where the model files go before `docker build` (not in Git) |
| `record_demo7.py` | Records the silent demo video of the live API (needs `playwright`, `imageio-ffmpeg`; output `reports/video/`, not in Git) |
| `../tests/test_api.py` | API tests (`pytest tests/test_api.py`) |

## 1. Get the model files

```bash
cp models/xgb.joblib deployment/model/model.joblib
cp data/processed/feature_metadata.json deployment/model/
cp models/metrics.json deployment/model/
```

`models/` comes from `src/train.py` (or the team Drive folder `credit-risk-mlops/models`).
**The scikit-learn version in `requirements.txt` must match the one the model was
trained with.** You don't need to ask: the pickled model records it, and the API
logs a warning at start-up if it differs (`GET /model_info` → `model_trained_with_sklearn`,
`sklearn_version_match`). Pin that version and rebuild.

## 2. Run with Docker

```bash
docker build -f deployment/Dockerfile -t credit-risk-api .     # from the repo root
docker run --rm -p 8000:8000 --name credit-risk-api credit-risk-api
```

Open <http://localhost:8000/docs> for the interactive Swagger UI.

Without Docker (development):

```bash
MODEL_URI=models/xgb.joblib FEATURE_METADATA_PATH=data/processed/feature_metadata.json \
    uvicorn deployment.app:app --port 8000
```

## 3. API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | – | `{"status": "ok", "model_loaded": true, ...}` |
| GET | `/model_info` | – | model version, estimator, feature counts, library versions, training metrics |
| POST | `/predict` | one feature row `{"SK_ID_CURR": 100002, "AMT_CREDIT": 406597.5, ...}` | `{"SK_ID_CURR", "probability_default", "prediction", "model_version", "threshold"}` |
| POST | `/predict_batch` | `{"records": [{...}, {...}]}` (max 5000) | `{"n_records", "predictions": [...]}` in the same order |

**Input contract.** The API accepts **pre-computed feature rows**: one row of
`data/processed/test.csv`. Computing the aggregates from the raw tables at request
time is out of scope.

- All 597 model features from `feature_metadata.json` must be present as keys. Values
  may be `null` (missing, handled by the model); omitting a key returns **HTTP 422**
  with the list of missing columns.
- Extra keys are ignored (`SK_ID_CURR` is echoed back; `TARGET` is never needed).
- Numeric features must be numbers or `null`, otherwise 422.
- `prediction` is `probability_default >= DECISION_THRESHOLD` (default 0.5). The
  evaluation metrics (ROC-AUC, KS, Brier) use the probability, not the label.

Try it from the terminal:

```bash
python deployment/inference.py --write-sample deployment/sample_request.json   # one real test row
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d @deployment/sample_request.json
```

Configuration (env vars, see the top of `app.py`): `MODEL_URI` (joblib file, MLflow
model dir, `models:/name/version` or `runs:/id/model`), `FEATURE_METADATA_PATH`,
`MODEL_METRICS_PATH`, `MODEL_VERSION`, `DECISION_THRESHOLD`, `MAX_BATCH_SIZE`.

## 4. Original test data through the deployed model (#7)

```bash
python deployment/inference.py --reference-predictions models/test_predictions.csv
```

- Sends all 61,502 test rows (without `TARGET`) to `/predict_batch` in batches of 1000.
- Computes ROC-AUC (primary), KS, Brier score, Gini, PR-AUC, log loss, and latency.
- `--reference-predictions` compares the API scores with the offline scores from
  training: a max difference near 0 proves the deployed model is the trained model.
  The API metrics should equal the test metrics in the main README (XGBoost ROC-AUC 0.7939).
- Writes `reports/inference/original_predictions.csv` (`SK_ID_CURR, TARGET, score, prediction`)
  and `reports/inference/original_metrics.json`.

### Results: original test data through the Docker container

Model `xgb-champion-v1` = `models/xgb.joblib` from the training pipeline (XGBoost, 656 trees,
pickled with scikit-learn 1.6.1), served by the `credit-risk-api` container.

| Metric (61,502 test rows, sent without `TARGET`) | Deployed API | Offline (training) |
|---|---|---|
| **ROC-AUC** (primary) | **0.7939** | 0.7939 |
| KS | 0.4488 | 0.4488 |
| Brier score | 0.0651 | 0.0651 |
| Gini / PR-AUC | 0.5879 / 0.2973 | 0.5879 / 0.2973 |
| Mean predicted PD vs. default rate | 0.0800 vs. 0.0807 | |
| Max \|API score − offline score\| | 2.98e-08 over all 61,502 rows | |
| Latency | 29.6 s total, ~2,070 rows/s, batch of 1000: p50 430 ms / p95 872 ms | |

The deployed model reproduces the training results exactly, so the container serves the
same model that was trained and evaluated.

**For Rita (monitoring / #9):** the same script scores the changed data:

```bash
python deployment/inference.py --input data/monitoring/changed_test.csv --tag changed
```

→ `reports/inference/changed_predictions.csv` and `changed_metrics.json`.

## 5. Tests

```bash
pytest tests/test_api.py -q
```

Trains a tiny pipeline on random data and checks: health, single and batch scoring
match `predict_proba` offline, batch order, nulls allowed, extra columns ignored,
missing column / non-numeric value / oversized batch → 422.

## Limitations

- The API accepts pre-computed feature rows; computing the aggregates from raw tables
  at request time (a feature store) is out of scope.
- The model is baked into the image; promoting a new model means rebuilding (or
  mounting a new file / pointing `MODEL_URI` to the MLflow registry).
- Single uvicorn worker, no authentication or rate limiting — fine for the demo, not for production.
