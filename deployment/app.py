"""
Prediction API for the Home Credit Default Risk model (deployment & inference: Mike).

The service loads the champion model trained by ``src/train.py`` (a full sklearn
Pipeline: preprocessing + model) and serves default probabilities over HTTP.

Endpoints
---------
- ``GET  /health``         liveness / readiness check
- ``GET  /model_info``     which model is loaded, its input schema and library versions
- ``POST /predict``        score ONE applicant (a JSON object: feature name -> value)
- ``POST /predict_batch``  score MANY applicants (``{"records": [{...}, {...}]}``)

Input contract
--------------
The API accepts **pre-computed feature rows**: one row of ``data/processed/test.csv``
(the engineered features produced by ``src/preprocessing.py``). Computing the
aggregates from the raw Kaggle tables at request time is out of scope.

- Every model feature listed in ``feature_metadata.json`` must be present as a key
  (597 features for the full-data model). A value may be ``null`` (missing), the
  key itself may not be omitted -> otherwise HTTP 422 with the missing column names.
- Extra keys (e.g. ``SK_ID_CURR``, ``TARGET``) are ignored by the model;
  ``SK_ID_CURR`` is echoed back in the response so predictions can be joined.
- Numeric features must be numbers or ``null``; categorical features strings or ``null``.

Configuration (environment variables)
-------------------------------------
- ``MODEL_URI``              joblib file, local MLflow model directory, or an MLflow URI
                             (``models:/<name>/<version>``, ``runs:/<run_id>/model``)
                             default: ``model/model.joblib`` next to this file
- ``FEATURE_METADATA_PATH``  default: ``model/feature_metadata.json``; if the file does
                             not exist, the feature lists are read from the pipeline
- ``MODEL_METRICS_PATH``     optional ``metrics.json`` from training, shown in /model_info
- ``MODEL_VERSION``          label returned with every prediction (default: file name)
- ``DECISION_THRESHOLD``     probability cut-off for the 0/1 label (default 0.5)
- ``MAX_BATCH_SIZE``         max records per /predict_batch call (default 5000)

Run locally
-----------
    MODEL_URI=models/xgb.joblib FEATURE_METADATA_PATH=data/processed/feature_metadata.json \
        uvicorn deployment.app:app --port 8000
"""
from __future__ import annotations

import json
import logging
import os
import platform
import time
import warnings
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from fastapi import Body, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from sklearn.exceptions import InconsistentVersionWarning

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("api")

HERE = Path(__file__).resolve().parent
ID_COL = "SK_ID_CURR"
TARGET = "TARGET"
MAX_ERRORS_SHOWN = 25


# --------------------------------------------------------------------------- #
# Settings + model state
# --------------------------------------------------------------------------- #
class Settings:
    def __init__(self):
        self.model_uri = os.getenv("MODEL_URI", str(HERE / "model" / "model.joblib"))
        self.metadata_path = Path(os.getenv("FEATURE_METADATA_PATH",
                                            str(HERE / "model" / "feature_metadata.json")))
        metrics = os.getenv("MODEL_METRICS_PATH")
        self.metrics_path = Path(metrics) if metrics else None
        self.model_version = os.getenv("MODEL_VERSION") or Path(self.model_uri.rstrip("/")).stem
        self.threshold = float(os.getenv("DECISION_THRESHOLD", "0.5"))
        self.max_batch = int(os.getenv("MAX_BATCH_SIZE", "5000"))


class ModelState:
    """Everything loaded once at start-up."""
    settings: Settings
    model: Any = None
    source: str = ""
    numeric: list[str] = []
    categorical: list[str] = []
    required: list[str] = []
    model_columns: list[str] = []   # exact columns (and order) the pipeline was fitted on
    loaded_at: str = ""
    train_metrics: dict | None = None
    trained_sklearn_version: str = ""


state = ModelState()


def load_model(uri: str):
    """joblib file, or anything MLflow can load (local model dir with an MLmodel file / MLflow URI).

    Returns (model, source, trained_sklearn_version). Every pickled sklearn estimator
    records the scikit-learn version it was saved with; if that differs from the
    installed one, sklearn warns on load and we report the training version.
    """
    path = Path(uri)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InconsistentVersionWarning)
        if uri.startswith(("models:/", "runs:/")) or (path.is_dir() and (path / "MLmodel").exists()):
            import mlflow.sklearn  # imported lazily: only needed for MLflow-hosted models
            model, source = mlflow.sklearn.load_model(uri), "mlflow"
        elif not path.exists():
            raise FileNotFoundError(f"model not found at {uri!r} (set MODEL_URI)")
        else:
            model, source = joblib.load(path), "joblib"
    trained = sorted({w.message.original_sklearn_version for w in caught
                      if issubclass(w.category, InconsistentVersionWarning)})
    if trained:
        log.warning("model was pickled with scikit-learn %s but %s is installed: pin "
                    "scikit-learn==%s in deployment/requirements.txt", ", ".join(trained),
                    sklearn.__version__, trained[0])
    return model, source, (trained[0] if trained else sklearn.__version__)


def first_step(model):
    return model.steps[0][1] if hasattr(model, "steps") else None


def feature_lists(model, metadata_path: Path) -> tuple[list[str], list[str]]:
    """Numeric / categorical model features, from feature_metadata.json or from the fitted pipeline."""
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text())
        return list(meta["numeric_features"]), list(meta["categorical_features"])
    pre = first_step(model)
    num, cat = [], []
    for name, _, cols in getattr(pre, "transformers_", []):
        if name == "num":
            num = list(cols)
        elif name == "cat":
            cat = list(cols)
    if not num and not cat:
        raise RuntimeError(f"{metadata_path} not found and the feature lists could not be read "
                           "from the pipeline; set FEATURE_METADATA_PATH")
    return num, cat


def final_estimator_name(model) -> str:
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    return type(est).__name__


def library_versions() -> dict:
    versions = {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                "pandas": pd.__version__, "numpy": np.__version__}
    try:
        import xgboost
        versions["xgboost"] = xgboost.__version__
    except ImportError:
        pass
    return versions


@asynccontextmanager
async def lifespan(_: FastAPI):
    s = Settings()
    t0 = time.time()
    model, source, trained_sklearn = load_model(s.model_uri)
    if not hasattr(model, "predict_proba"):
        raise TypeError(f"loaded object {type(model).__name__} has no predict_proba")
    num, cat = feature_lists(model, s.metadata_path)

    state.settings, state.model, state.source = s, model, source
    state.trained_sklearn_version = trained_sklearn
    state.numeric, state.categorical = num, cat
    state.required = num + cat
    pre = first_step(model)
    fitted_cols = getattr(pre, "feature_names_in_", None)
    state.model_columns = list(fitted_cols) if fitted_cols is not None else state.required
    state.loaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if s.metrics_path and s.metrics_path.exists():
        state.train_metrics = json.loads(s.metrics_path.read_text())
    log.info("loaded %s model %s (%s) from %s in %.1fs | %d numeric + %d categorical features",
             source, s.model_version, final_estimator_name(model), s.model_uri, time.time() - t0,
             len(num), len(cat))
    yield


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class Prediction(BaseModel):
    SK_ID_CURR: int | None = Field(None, description="echoed from the request, if given")
    probability_default: float = Field(..., description="predicted probability of default (TARGET=1)")
    prediction: int = Field(..., description="1 if probability_default >= threshold else 0")


class PredictResponse(Prediction):
    model_version: str
    threshold: float


class BatchRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., min_length=1,
                                          description="list of feature rows (same format as /predict)")


class BatchResponse(BaseModel):
    model_version: str
    threshold: float
    n_records: int
    predictions: list[Prediction]


RECORD_EXAMPLE = {
    "SK_ID_CURR": 100002, "AMT_INCOME_TOTAL": 202500.0, "AMT_CREDIT": 406597.5,
    "EXT_SOURCE_MEAN": 0.161, "NAME_CONTRACT_TYPE": "Cash loans", "OCCUPATION_TYPE": None,
    "...": "every feature in feature_metadata.json must be present (value may be null)",
}


# --------------------------------------------------------------------------- #
# Validation + scoring
# --------------------------------------------------------------------------- #
def unprocessable(error: str, message: str, **details):
    raise HTTPException(status_code=422, detail={"error": error, "message": message, **details})


def records_to_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Validate the records and build exactly the DataFrame the pipeline was fitted on."""
    required = set(state.required)
    for i, rec in enumerate(records):
        missing = required.difference(rec)
        if missing:
            ordered = [c for c in state.required if c in missing]
            unprocessable("missing_columns",
                          f"record {i} is missing {len(missing)} of {len(required)} required features; "
                          "send every feature in feature_metadata.json (use null for missing values)",
                          record_index=i, n_missing=len(missing), missing=ordered[:MAX_ERRORS_SHOWN])

    df = pd.DataFrame.from_records(records)

    # numeric features: numbers or null only
    raw_num = df[state.numeric]
    num = raw_num.apply(pd.to_numeric, errors="coerce")
    bad = num.isna() & raw_num.notna()
    if bad.to_numpy().any():
        rows, cols = np.nonzero(bad.to_numpy())
        examples = [{"record_index": int(r), "column": state.numeric[c], "value": raw_num.iat[r, c]}
                    for r, c in list(zip(rows, cols))[:MAX_ERRORS_SHOWN]]
        unprocessable("invalid_numeric_value", f"{len(rows)} numeric value(s) are not numbers",
                      examples=examples)
    # same dtype the model was trained on (train.py casts float64 -> float32)
    df[state.numeric] = num.astype(np.float32)

    # categorical features: strings, with None -> NaN so the imputer treats them as missing
    for c in state.categorical:
        col = df[c]
        col = col.where(col.notna(), np.nan).astype(object)
        df[c] = col.map(lambda v: v if isinstance(v, str) or v is np.nan or v != v else str(v))

    # reorder to the fitted column layout; columns the model never uses (e.g. SK_ID_CURR) are kept/added
    return df.reindex(columns=state.model_columns)


def echo_ids(records: list[dict[str, Any]]) -> list[int | None]:
    out = []
    for rec in records:
        v = rec.get(ID_COL)
        try:
            out.append(int(v) if v is not None else None)
        except (TypeError, ValueError):
            out.append(None)
    return out


def score(records: list[dict[str, Any]]) -> list[Prediction]:
    X = records_to_frame(records)
    proba = state.model.predict_proba(X)[:, 1]
    t = state.settings.threshold
    return [Prediction(SK_ID_CURR=i, probability_default=float(p), prediction=int(p >= t))
            for i, p in zip(echo_ids(records), proba)]


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
app = FastAPI(
    title="Home Credit Default Risk API",
    description="Scores loan applicants with the champion model from the training pipeline. "
                "Input: pre-computed feature rows (one row of data/processed/test.csv).",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Process-Time-ms"] = f"{ms:.1f}"
    log.info("%s %s -> %d in %.1f ms", request.method, request.url.path, response.status_code, ms)
    return response


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state.model is not None,
            "model_version": state.settings.model_version, "loaded_at": state.loaded_at}


@app.get("/model_info")
def model_info():
    s = state.settings
    info = {
        "model_version": s.model_version, "model_uri": s.model_uri, "loaded_from": state.source,
        "estimator": final_estimator_name(state.model), "loaded_at": state.loaded_at,
        "threshold": s.threshold, "max_batch_size": s.max_batch,
        "n_required_features": len(state.required), "n_numeric_features": len(state.numeric),
        "n_categorical_features": len(state.categorical),
        "categorical_features": state.categorical, "library_versions": library_versions(),
        "model_trained_with_sklearn": state.trained_sklearn_version,
        "sklearn_version_match": state.trained_sklearn_version == sklearn.__version__,
    }
    if state.train_metrics:
        info["training_metrics"] = state.train_metrics
    return info


@app.post("/predict", response_model=PredictResponse)
def predict(record: dict[str, Any] = Body(..., examples=[RECORD_EXAMPLE],
                                          description="one feature row: feature name -> value")):
    pred = score([record])[0]
    return PredictResponse(**pred.model_dump(), model_version=state.settings.model_version,
                           threshold=state.settings.threshold)


@app.post("/predict_batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    if len(req.records) > state.settings.max_batch:
        unprocessable("batch_too_large",
                      f"{len(req.records)} records > MAX_BATCH_SIZE={state.settings.max_batch}; "
                      "split the request into smaller batches")
    preds = score(req.records)
    return BatchResponse(model_version=state.settings.model_version,
                         threshold=state.settings.threshold, n_records=len(preds), predictions=preds)
