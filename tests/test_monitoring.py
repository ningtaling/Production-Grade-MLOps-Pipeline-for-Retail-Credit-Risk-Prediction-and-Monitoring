"""
Tests for the monitoring stage (monitoring/): drift scenarios, checks and alert rules.

Runs on small synthetic data, no API and no real dataset needed:
    pytest tests/test_monitoring.py -q
The end-to-end test at the bottom needs evidently (monitoring/requirements.txt) and is skipped
without it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "monitoring"))
import config as C  # noqa: E402
import drift_test as D  # noqa: E402
import monitoring as M  # noqa: E402


@pytest.fixture
def frame():
    """A small table with the columns the scenarios and checks touch, realistic ranges."""
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame({
        C.ID_COL: np.arange(100000, 100000 + n),
        C.TARGET: (rng.random(n) < 0.08).astype(int),
        "AMT_INCOME_TOTAL": rng.lognormal(12, 0.5, n),
        "AMT_CREDIT": rng.lognormal(13, 0.6, n),
        "AMT_ANNUITY": rng.lognormal(10, 0.4, n),
        "AMT_GOODS_PRICE": rng.lognormal(12.9, 0.6, n),
        "CNT_FAM_MEMBERS": rng.integers(1, 6, n).astype(float),
        "DAYS_BIRTH": -rng.integers(20 * 365, 69 * 365, n).astype(float),
        "DAYS_EMPLOYED": -rng.integers(0, 40 * 365, n).astype(float),
        "EXT_SOURCE_1": rng.random(n), "EXT_SOURCE_2": rng.random(n), "EXT_SOURCE_3": rng.random(n),
        "NAME_EDUCATION_TYPE": rng.choice(["Higher education", "Secondary / secondary special"], n),
        "CODE_GENDER": rng.choice(["F", "M"], n),
    })
    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["EXT_SOURCE_MEAN"], df["EXT_SOURCE_MIN"], df["EXT_SOURCE_MAX"] = ext.mean(1), ext.min(1), ext.max(1)
    df["EXT_SOURCE_STD"], df["EXT_SOURCE_N_MISSING"] = ext.std(1), 0
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df = D.recompute_amount_ratios(df)
    df[C.SCORE] = 1 / (1 + np.exp(4 * df["EXT_SOURCE_MEAN"] - 0.5 + rng.normal(0, 1, n)))
    return df


@pytest.fixture
def meta(frame):
    num = [c for c in frame.columns if c not in (C.ID_COL, C.TARGET, C.SCORE)
           and pd.api.types.is_numeric_dtype(frame[c])]
    cat = ["NAME_EDUCATION_TYPE", "CODE_GENDER"]
    return {"numeric_features": num, "categorical_features": cat,
            "dropped_high_missing": [], "dropped_constant": []}


# ---------------------------------------------------------------- scenarios
@pytest.mark.parametrize("name", list(D.SCENARIOS))
def test_scenarios_never_touch_target(frame, name):
    changed, info = D.make_scenario(name, frame)
    assert changed[C.TARGET].equals(frame[C.TARGET])
    assert len(changed) == len(frame)
    assert info["changes"]


def test_economic_shock_recomputes_ratios(frame):
    changed, _ = D.make_scenario("economic_shock", frame)
    np.testing.assert_allclose(changed["AMT_INCOME_TOTAL"], frame["AMT_INCOME_TOTAL"] * 0.3)
    np.testing.assert_allclose(changed["AMT_CREDIT"], frame["AMT_CREDIT"] * 2)
    np.testing.assert_allclose(changed["CREDIT_INCOME_RATIO"], changed["AMT_CREDIT"] / changed["AMT_INCOME_TOTAL"])
    np.testing.assert_allclose(changed["PAYMENT_RATE"], changed["AMT_ANNUITY"] / changed["AMT_CREDIT"])


def test_ext_source_shuffle_keeps_distributions_and_row_consistency(frame):
    changed, _ = D.make_scenario("ext_source_shuffle", frame)
    for c in D.EXT_COLS:
        np.testing.assert_allclose(np.sort(changed[c]), np.sort(frame[c]))
    assert not changed["EXT_SOURCE_2"].equals(frame["EXT_SOURCE_2"])
    ext = changed[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    np.testing.assert_allclose(changed["EXT_SOURCE_MEAN"], ext.mean(1))


def test_out_of_bounds_corrupts_requested_share(frame):
    changed, info = D.make_scenario("out_of_bounds", frame, frac=0.25)
    assert info["rows_changed"] == 1000
    assert (changed["EXT_SOURCE_2"] > 1).sum() == 1000
    assert (changed["DAYS_BIRTH"] > 0).sum() == 1000
    assert (changed["AMT_INCOME_TOTAL"] < 0).sum() == 1000


def test_schema_change_drops_and_renames(frame):
    changed, _ = D.make_scenario("schema_change", frame)
    assert "EXT_SOURCE_3" not in changed and "AMT_CREDIT" not in changed and "amt_credit" in changed


# ---------------------------------------------------------------- checks
def test_psi_zero_for_same_distribution_and_large_for_shift(frame):
    s = frame[C.SCORE]
    assert M.psi(s, s) < 1e-9
    assert M.psi(s, np.clip(s * 3, 0, 1)) > C.THRESHOLDS["score_psi_critical"]


def test_schema_check(frame, meta):
    assert M.check_schema(frame, meta)["ok"]
    broken, _ = D.make_scenario("schema_change", frame)
    res = M.check_schema(broken, meta)
    assert not res["ok"]
    assert set(res["missing_columns"]) == {"EXT_SOURCE_3", "AMT_CREDIT"}
    assert "amt_credit" in res["unexpected_columns"]


def test_data_quality_flags_rule_violations(frame):
    ref, cur = frame.iloc[:2000], frame.iloc[2000:]
    clean = M.check_data_quality(cur, ref)
    assert all(v["share_rule_violations"] == 0 for v in clean.values())
    bad, _ = D.make_scenario("out_of_bounds", cur.reset_index(drop=True), frac=0.2)
    q = M.check_data_quality(bad, ref)
    assert q["EXT_SOURCE_2"]["share_rule_violations"] == pytest.approx(0.2)
    assert q["DAYS_BIRTH"]["share_rule_violations"] == pytest.approx(0.2)


def _summary(**overrides):
    s = {"schema": {"ok": True, "missing_columns": [], "non_numeric_columns": [], "unexpected_columns": []},
         "data_quality": {},
         "data_drift": {"n_drifted": 0, "n_columns": 29, "share_drifted": 0.0, "drifted_columns": []},
         "prediction_drift": {"score_psi": 0.01, "mean_pd_shift_rel": 0.0,
                              "mean_pd_reference": 0.08, "mean_pd_current": 0.08},
         "performance": {"roc_auc": 0.79, "ks": 0.45, "brier": 0.065},
         "baseline_performance": {"roc_auc": 0.79, "ks": 0.45, "brier": 0.065}}
    s.update(overrides)
    return s


def test_alert_rules():
    assert M.evaluate_alerts(_summary()) == []
    auc = M.evaluate_alerts(_summary(performance={"roc_auc": 0.70, "ks": 0.45, "brier": 0.065}))
    assert [a["check"] for a in auc if a["severity"] == "critical"] == ["performance"]
    drift = M.evaluate_alerts(_summary(data_drift={"n_drifted": 10, "n_columns": 29, "share_drifted": 10 / 29,
                                                   "drifted_columns": ["AMT_CREDIT"]}))
    assert any(a["check"] == "data_drift" and a["severity"] == "critical" for a in drift)
    psi = M.evaluate_alerts(_summary(prediction_drift={"score_psi": 0.3, "mean_pd_shift_rel": 0.0,
                                                       "mean_pd_reference": 0.08, "mean_pd_current": 0.08}))
    assert any(a["check"] == "prediction_drift" and a["severity"] == "critical" for a in psi)


# ---------------------------------------------------------------- end to end (needs evidently)
def test_run_monitoring_end_to_end(frame, meta, tmp_path):
    pytest.importorskip("evidently")
    ref = frame.iloc[:2000].reset_index(drop=True)
    cur = frame.iloc[2000:].reset_index(drop=True)
    preds = cur[[C.ID_COL, C.TARGET, C.SCORE]]
    base = M.performance_metrics(cur[C.TARGET], cur[C.SCORE])

    feats = cur.drop(columns=[C.SCORE])           # production features never contain the score
    s, alerts, _ = M.run_monitoring(feats, preds, ref, meta, base, preds, tag="clean", out_dir=tmp_path / "clean")
    assert s["data_drift"]["n_drifted"] == 0 and s["status"] == "OK", alerts
    assert (tmp_path / "clean" / "data_drift.html").exists()

    shocked, _ = D.make_scenario("economic_shock", feats)
    s2, alerts2, _ = M.run_monitoring(shocked, preds, ref, meta, base, preds, tag="shock",
                                      out_dir=tmp_path / "shock", make_html=False)
    assert {"AMT_INCOME_TOTAL", "AMT_CREDIT"} <= set(s2["data_drift"]["drifted_columns"])
    assert s2["status"] != "OK"
