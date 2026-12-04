# Model files for the Docker image

Put the champion model here before `docker build` (these files are not in Git):

| File | From | Required |
|---|---|---|
| `model.joblib` | `models/xgb.joblib` from `src/train.py` (team Drive `credit-risk-mlops/models`) | yes |
| `feature_metadata.json` | `data/processed/feature_metadata.json` from `src/preprocessing.py` | yes (the list of required input columns) |
| `metrics.json` | `models/metrics.json` from `src/train.py` | no (shown in `/model_info`) |

```bash
cp models/xgb.joblib deployment/model/model.joblib
cp data/processed/feature_metadata.json deployment/model/
cp models/metrics.json deployment/model/
```

To serve an MLflow model instead, copy the MLflow model directory (the folder with
the `MLmodel` file) here and build with `MODEL_URI=/app/model/<dir>`, or run the
container with `-e MODEL_URI=models:/<name>/<version> -e MLFLOW_TRACKING_URI=...`.
