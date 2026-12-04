"""
Tests for the prediction API (deployment/app.py).

They train a tiny pipeline with the same structure as src/train.py on random data,
so they run in a few seconds without the Kaggle data:

    pytest tests/test_api.py -q
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "EXT_SOURCE_MEAN"]
CAT = ["NAME_CONTRACT_TYPE", "OCCUPATION_TYPE"]


def make_frame(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "SK_ID_CURR": np.arange(100000, 100000 + n),
        "AMT_INCOME_TOTAL": rng.lognormal(12, 0.5, n),
        "AMT_CREDIT": rng.lognormal(13, 0.6, n),
        "EXT_SOURCE_MEAN": rng.uniform(0, 1, n),
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n),
        "OCCUPATION_TYPE": rng.choice(["Laborers", "Core staff", None], n),
    })
    df.loc[rng.random(n) < 0.1, "EXT_SOURCE_MEAN"] = np.nan
    df["TARGET"] = (rng.random(n) < 0.6 - 0.5 * df["EXT_SOURCE_MEAN"].fillna(0.5)).astype(int)
    return df


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    train = make_frame(400)
    pre = ColumnTransformer(
        [("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUM),
         ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
                           ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT)],
        remainder="drop")
    pipe = Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=500))])
    pipe.fit(train.drop(columns=["TARGET"]), train["TARGET"])  # SK_ID_CURR is in X, like src/train.py
    joblib.dump(pipe, d / "model.joblib")
    (d / "feature_metadata.json").write_text(json.dumps({"numeric_features": NUM, "categorical_features": CAT}))
    return d, pipe


@pytest.fixture(scope="module")
def client(artifacts):
    d, _ = artifacts
    mp = pytest.MonkeyPatch()
    mp.setenv("MODEL_URI", str(d / "model.joblib"))
    mp.setenv("FEATURE_METADATA_PATH", str(d / "feature_metadata.json"))
    mp.setenv("MAX_BATCH_SIZE", "50")
    from deployment.app import app
    with TestClient(app) as c:
        yield c
    mp.undo()


def records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.drop(columns=["TARGET"]).to_json(orient="records"))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["model_loaded"] is True


def test_model_info(client):
    info = client.get("/model_info").json()
    assert info["n_required_features"] == len(NUM) + len(CAT)
    assert info["estimator"] == "LogisticRegression"


def test_predict_single_matches_offline(client, artifacts):
    _, pipe = artifacts
    test = make_frame(5, seed=1)
    rec = records(test)[0]
    r = client.post("/predict", json=rec)
    assert r.status_code == 200, r.text
    body = r.json()
    expected = pipe.predict_proba(test.drop(columns=["TARGET"]).head(1))[0, 1]
    assert body["SK_ID_CURR"] == rec["SK_ID_CURR"]
    assert body["probability_default"] == pytest.approx(expected, abs=1e-5)
    assert body["prediction"] == int(expected >= body["threshold"])


def test_predict_batch_keeps_order_and_matches_offline(client, artifacts):
    _, pipe = artifacts
    test = make_frame(40, seed=2)
    r = client.post("/predict_batch", json={"records": records(test)})
    assert r.status_code == 200, r.text
    preds = r.json()["predictions"]
    assert [p["SK_ID_CURR"] for p in preds] == test["SK_ID_CURR"].tolist()
    expected = pipe.predict_proba(test.drop(columns=["TARGET"]))[:, 1]
    np.testing.assert_allclose([p["probability_default"] for p in preds], expected, atol=1e-5)


def test_null_values_are_allowed(client):
    rec = records(make_frame(1, seed=3))[0]
    rec["EXT_SOURCE_MEAN"] = None
    rec["OCCUPATION_TYPE"] = None
    assert client.post("/predict", json=rec).status_code == 200


def test_extra_columns_are_ignored(client):
    rec = records(make_frame(1, seed=4))[0]
    rec["SOME_UNUSED_COLUMN"] = 123
    assert client.post("/predict", json=rec).status_code == 200


def test_missing_column_is_rejected(client):
    rec = records(make_frame(1, seed=5))[0]
    del rec["AMT_CREDIT"]
    r = client.post("/predict", json=rec)
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail["error"] == "missing_columns" and detail["missing"] == ["AMT_CREDIT"]


def test_missing_column_in_one_batch_record_is_rejected(client):
    recs = records(make_frame(3, seed=6))
    del recs[2]["OCCUPATION_TYPE"]
    r = client.post("/predict_batch", json={"records": recs})
    assert r.status_code == 422
    assert r.json()["detail"]["record_index"] == 2


def test_non_numeric_value_is_rejected(client):
    rec = records(make_frame(1, seed=7))[0]
    rec["AMT_INCOME_TOTAL"] = "a lot"
    r = client.post("/predict", json=rec)
    assert r.status_code == 422
    assert r.json()["detail"]["error"] == "invalid_numeric_value"


def test_batch_size_limit(client):
    r = client.post("/predict_batch", json={"records": records(make_frame(51, seed=8))})
    assert r.status_code == 422
    assert r.json()["detail"]["error"] == "batch_too_large"


def test_model_info_reports_matching_sklearn_version(client):
    info = client.get("/model_info").json()
    assert info["sklearn_version_match"] is True
    assert info["model_trained_with_sklearn"] == info["library_versions"]["scikit-learn"]


def test_load_model_detects_training_sklearn_version(artifacts, tmp_path, monkeypatch):
    """A model pickled with another scikit-learn version is reported, not silently loaded."""
    import sklearn.base
    from deployment.app import load_model
    _, pipe = artifacts
    monkeypatch.setattr(sklearn.base, "__version__", "1.0.0")  # pretend it was saved by sklearn 1.0.0
    joblib.dump(pipe, tmp_path / "old.joblib")
    monkeypatch.undo()
    _, _, trained = load_model(str(tmp_path / "old.joblib"))
    assert trained == "1.0.0"


def test_empty_batch_is_rejected(client):
    assert client.post("/predict_batch", json={"records": []}).status_code == 422
