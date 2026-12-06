"""
Production monitoring for the deployed credit-risk model (assignment steps 4 and 5).

For one batch of production data (the clean test set, or a drifted copy from drift_test.py) and
the scores the DEPLOYED API returned for it (deployment/inference.py), this script runs five
groups of checks and raises alerts:

1. Schema       all 597 model features present, no renamed columns, numeric columns numeric.
                If this fails the data cannot be scored; with --probe-api we also confirm that
                the API refuses it (HTTP 422).
2. Data quality share of values outside the reference range or outside business rules
                (e.g. EXT_SOURCE in [0, 1], DAYS_BIRTH < 0, amounts >= 0), and jumps in missing values.
3. Data drift   Evidently DataDriftPreset on the monitored columns vs the TRAINING reference
                (Wasserstein distance for numeric, Jensen-Shannon for categorical columns).
4. Prediction   PSI and Evidently drift test of the predicted PD vs the reference scores, and the
   drift        shift of the average predicted PD.
5. Performance  ROC-AUC, KS, Brier vs the clean-test baseline from step 4b (labels are available
                in this project; in real life they arrive months later).

Outputs (reports/monitoring/<tag>/):
    data_drift.html      Evidently report: per-column drift, distributions (the dashboard)
    performance.html     Evidently classification report: this batch vs the clean-test baseline
    summary.json         every number computed here
    alerts.json          the alerts that fired (severity, check, message)
and reports/monitoring/index.html + comparison.csv/.md: one table across all runs.

Usage
-----
    # baseline validation: clean test set (scores from `python deployment/inference.py`)
    python monitoring/monitoring.py --tag original
    # a drifted scenario (after drift_test.py + inference.py --tag economic_shock)
    python monitoring/monitoring.py --tag economic_shock
    # schema break: no predictions exist, ask the API directly
    python monitoring/monitoring.py --tag schema_change --probe-api
    # exit code 1 if a critical alert fires (for a scheduler / CI job)
    python monitoring/monitoring.py --tag out_of_bounds --fail-on-alert
"""
from __future__ import annotations

import argparse
import html
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

warnings.filterwarnings("ignore", category=SyntaxWarning)   # noisy regex warnings inside evidently
warnings.filterwarnings("ignore", category=RuntimeWarning)


# --------------------------------------------------------------------------- #
# Metrics (same definitions as src/train.py and deployment/inference.py)
# --------------------------------------------------------------------------- #
def performance_metrics(y, p) -> dict:
    from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
    fpr, tpr, _ = roc_curve(y, p)
    auc = float(roc_auc_score(y, p))
    return {"roc_auc": auc, "ks": float(np.max(tpr - fpr)), "brier": float(brier_score_loss(y, p)),
            "gini": 2 * auc - 1, "mean_pred": float(np.mean(p)), "base_rate": float(np.mean(y)),
            "share_above_threshold": float(np.mean(np.asarray(p) >= C.API_DECISION_THRESHOLD))}


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index with quantile bins of the reference ("expected") scores."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


# --------------------------------------------------------------------------- #
# 1. Schema
# --------------------------------------------------------------------------- #
def check_schema(df: pd.DataFrame, meta: dict) -> dict:
    required = meta["numeric_features"] + meta["categorical_features"]
    cols = set(df.columns)
    missing = [c for c in required if c not in cols]
    # columns that preprocessing produced but the model dropped (> 95% missing / constant) are expected
    known_dropped = set(meta.get("dropped_high_missing", [])) | set(meta.get("dropped_constant", []))
    unexpected = sorted(cols - set(required) - known_dropped - {C.ID_COL, C.TARGET})
    non_numeric = [c for c in meta["numeric_features"]
                   if c in cols and not pd.api.types.is_numeric_dtype(df[c])]
    return {"ok": not missing and not non_numeric, "n_required": len(required),
            "missing_columns": missing, "unexpected_columns": unexpected,
            "non_numeric_columns": non_numeric}


def probe_api(df: pd.DataFrame, url: str, n: int = 5) -> dict:
    """Send a few rows to /predict_batch and record what the deployed API answers."""
    import requests
    body = '{"records":' + df.drop(columns=[C.TARGET], errors="ignore").head(n).to_json(orient="records") + "}"
    try:
        r = requests.post(f"{url.rstrip('/')}/predict_batch", data=body.encode(),
                          headers={"Content-Type": "application/json"}, timeout=30)
    except requests.RequestException as e:
        return {"reachable": False, "error": str(e)[:300]}
    try:
        detail = r.json()
    except ValueError:
        detail = r.text[:1000]
    return {"reachable": True, "status_code": r.status_code, "rejected": r.status_code != 200,
            "detail": detail if r.status_code != 200 else "scored"}


# --------------------------------------------------------------------------- #
# 2. Data quality
# --------------------------------------------------------------------------- #
def check_data_quality(cur: pd.DataFrame, ref: pd.DataFrame) -> dict:
    out = {}
    for c in C.MONITORED_NUMERIC:
        if c not in cur or c not in ref:
            continue
        x = cur[c]
        valid = x.notna()
        lo, hi = ref[c].min(), ref[c].max()
        outside_ref = float(((x < lo) | (x > hi))[valid].mean()) if valid.any() else 0.0
        rule_lo, rule_hi = C.DOMAIN_RULES.get(c, (None, None))
        bad = pd.Series(False, index=x.index)
        if rule_lo is not None:
            bad |= x < rule_lo
        if rule_hi is not None:
            bad |= x > rule_hi
        out[c] = {"reference_min": float(lo), "reference_max": float(hi),
                  "share_outside_reference": outside_ref,
                  "share_rule_violations": float(bad[valid].mean()) if valid.any() else 0.0,
                  "missing_share": float(x.isna().mean()),
                  "missing_share_reference": float(ref[c].isna().mean())}
    return out


# --------------------------------------------------------------------------- #
# 3 + 4. Evidently: data drift (features + score) and classification performance
# --------------------------------------------------------------------------- #
def evidently_data_drift(cur: pd.DataFrame, ref: pd.DataFrame, html_path: Path | None, timestamp=None):
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import RowCount
    from evidently.presets import DataDriftPreset

    num = [c for c in C.MONITORED_NUMERIC if c in cur and c in ref] + [C.SCORE]
    cat = [c for c in C.MONITORED_CATEGORICAL if c in cur and c in ref]
    cols = num + cat
    dd = DataDefinition(numerical_columns=num, categorical_columns=cat)
    report = Report([RowCount(), DataDriftPreset(columns=cols, drift_share=C.THRESHOLDS["drifted_share"])],
                    metadata={"project": "credit-risk-monitoring"})
    snap = report.run(Dataset.from_pandas(cur[cols], data_definition=dd),
                      Dataset.from_pandas(ref[cols], data_definition=dd), timestamp=timestamp)
    if html_path is not None:
        snap.save_html(str(html_path))

    per_column = {}
    for m in snap.dict()["metrics"]:
        cfg = m.get("config", {})
        if cfg.get("type", "").endswith("ValueDrift"):
            thr = cfg.get("threshold", C.THRESHOLDS["drift_column_threshold"])
            val = float(m["value"])
            # Wasserstein / Jensen-Shannon: drift when the distance is ABOVE the threshold;
            # p-value based tests (small samples): drift when p is BELOW it
            is_pvalue = "p_value" in cfg.get("method", "").lower() or "test" in cfg.get("method", "").lower()
            drifted = val < thr if is_pvalue else val > thr
            per_column[cfg["column"]] = {"method": cfg.get("method"), "value": val,
                                         "threshold": thr, "drifted": bool(drifted)}
    features = {k: v for k, v in per_column.items() if k != C.SCORE}
    n_drift = sum(v["drifted"] for v in features.values())
    return snap, {"n_columns": len(features), "n_drifted": n_drift,
                  "share_drifted": n_drift / max(len(features), 1),
                  "drifted_columns": sorted(k for k, v in features.items() if v["drifted"]),
                  "score_drift": per_column.get(C.SCORE), "per_column": per_column}


def evidently_performance(cur_pred: pd.DataFrame, base_pred: pd.DataFrame | None, html_path: Path | None,
                          timestamp=None):
    from evidently import BinaryClassification, DataDefinition, Dataset, Report
    from evidently.presets import ClassificationPreset

    dd = DataDefinition(numerical_columns=[C.SCORE], categorical_columns=[C.TARGET],
                        classification=[BinaryClassification(target=C.TARGET, prediction_probas=C.SCORE)])
    cols = [C.TARGET, C.SCORE]
    ref_ds = Dataset.from_pandas(base_pred[cols], data_definition=dd) if base_pred is not None else None
    snap = Report([ClassificationPreset()]).run(Dataset.from_pandas(cur_pred[cols], data_definition=dd), ref_ds,
                                                timestamp=timestamp)
    if html_path is not None:
        snap.save_html(str(html_path))
    return snap


# --------------------------------------------------------------------------- #
# Alert rules
# --------------------------------------------------------------------------- #
def evaluate_alerts(s: dict) -> list[dict]:
    T = C.THRESHOLDS
    alerts = []

    def add(sev, check, msg):
        alerts.append({"severity": sev, "check": check, "message": msg})

    sch = s["schema"]
    if not sch["ok"]:
        add("critical", "schema", f"{len(sch['missing_columns'])} required column(s) missing "
            f"{sch['missing_columns'][:5]}; non-numeric: {sch['non_numeric_columns'][:5]}")
        api = s.get("api_probe")
        if api and api.get("reachable"):
            add("info" if api["rejected"] else "critical", "api_contract",
                f"deployed API answered HTTP {api['status_code']}"
                + (" (rejected, nothing was scored)" if api["rejected"] else " and SCORED the broken data"))
    if sch.get("unexpected_columns"):
        add("warning", "schema", f"unexpected column(s) {sch['unexpected_columns'][:5]}")

    for c, q in s.get("data_quality", {}).items():
        if q["share_rule_violations"] > 0:
            add("critical", "data_quality", f"{c}: {q['share_rule_violations']:.1%} of rows violate the "
                f"business rule {C.DOMAIN_RULES[c]}")
        elif q["share_outside_reference"] > T["out_of_range_share"]:
            add("warning", "data_quality", f"{c}: {q['share_outside_reference']:.1%} of rows outside the "
                f"reference range [{q['reference_min']:.4g}, {q['reference_max']:.4g}]")
        if q["missing_share"] - q["missing_share_reference"] > T["missing_share_increase"]:
            add("warning", "data_quality", f"{c}: missing share {q['missing_share']:.1%} "
                f"(reference {q['missing_share_reference']:.1%})")

    d = s.get("data_drift")
    if d:
        if d["share_drifted"] >= T["drifted_share"]:
            add("critical", "data_drift", f"dataset drift: {d['n_drifted']}/{d['n_columns']} monitored "
                f"columns drifted ({d['share_drifted']:.0%} >= {T['drifted_share']:.0%})")
        elif d["n_drifted"]:
            add("warning", "data_drift", f"{d['n_drifted']}/{d['n_columns']} columns drifted: "
                f"{', '.join(d['drifted_columns'][:8])}")

    p = s.get("prediction_drift")
    if p:
        if p["score_psi"] >= T["score_psi_critical"]:
            add("critical", "prediction_drift", f"score PSI {p['score_psi']:.3f} >= {T['score_psi_critical']}")
        elif p["score_psi"] >= T["score_psi_warning"]:
            add("warning", "prediction_drift", f"score PSI {p['score_psi']:.3f} >= {T['score_psi_warning']}")
        ev = p.get("evidently_score_drift") or {}
        if ev.get("drifted") and p["score_psi"] < T["score_psi_warning"]:
            add("warning", "prediction_drift", f"Evidently drift test on the score: {ev['method']} "
                f"{ev['value']:.3f} > {ev['threshold']}")
        if abs(p["mean_pd_shift_rel"]) > T["mean_pd_shift_rel"]:
            add("warning", "prediction_drift", f"mean predicted PD moved {p['mean_pd_shift_rel']:+.0%} "
                f"({p['mean_pd_reference']:.4f} -> {p['mean_pd_current']:.4f})")

    perf, base = s.get("performance"), s.get("baseline_performance")
    if perf and base:
        if base["roc_auc"] - perf["roc_auc"] > T["roc_auc_drop"]:
            add("critical", "performance", f"ROC-AUC {perf['roc_auc']:.4f} vs baseline {base['roc_auc']:.4f} "
                f"(drop {base['roc_auc'] - perf['roc_auc']:.4f} > {T['roc_auc_drop']})")
        if base["ks"] - perf["ks"] > T["ks_drop"]:
            add("warning", "performance", f"KS {perf['ks']:.4f} vs baseline {base['ks']:.4f}")
        if perf["brier"] > base["brier"] * (1 + T["brier_increase_rel"]):
            add("warning", "performance", f"Brier {perf['brier']:.4f} vs baseline {base['brier']:.4f} "
                f"(+{perf['brier'] / base['brier'] - 1:.0%})")
    return alerts


# --------------------------------------------------------------------------- #
# One monitoring run
# --------------------------------------------------------------------------- #
def run_monitoring(current: pd.DataFrame, predictions: pd.DataFrame | None, reference: pd.DataFrame,
                   meta: dict, baseline_metrics: dict | None = None, baseline_predictions: pd.DataFrame | None = None,
                   tag: str = "batch", out_dir: Path | None = None, api_url: str | None = None,
                   make_html: bool = True, timestamp: datetime | None = None) -> tuple[dict, list[dict], dict]:
    """Run all checks on one batch. Returns (summary, alerts, evidently snapshots by name)."""
    snaps = {}
    s = {"tag": tag, "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "n_rows": int(len(current)), "n_reference_rows": int(len(reference)), "thresholds": C.THRESHOLDS}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    s["schema"] = check_schema(current, meta)
    if not s["schema"]["ok"] and api_url:
        s["api_probe"] = probe_api(current, api_url)

    s["data_quality"] = check_data_quality(current, reference)

    if predictions is not None:
        cur = current.drop(columns=[C.SCORE], errors="ignore").merge(
            predictions[[C.ID_COL, C.SCORE]], on=C.ID_COL, how="inner")
        snap, s["data_drift"] = evidently_data_drift(
            cur, reference, out_dir / "data_drift.html" if (out_dir and make_html) else None, timestamp)
        snaps["data_drift"] = snap
        ref_mean, cur_mean = float(reference[C.SCORE].mean()), float(cur[C.SCORE].mean())
        s["prediction_drift"] = {"score_psi": psi(reference[C.SCORE], cur[C.SCORE]),
                                 "mean_pd_reference": ref_mean, "mean_pd_current": cur_mean,
                                 "mean_pd_shift_rel": cur_mean / ref_mean - 1,
                                 "evidently_score_drift": s["data_drift"]["score_drift"]}
        if C.TARGET in predictions:
            s["performance"] = performance_metrics(predictions[C.TARGET], predictions[C.SCORE])
            if baseline_metrics:
                s["baseline_performance"] = {k: baseline_metrics[k] for k in ("roc_auc", "ks", "brier")}
            snaps["performance"] = evidently_performance(
                predictions, baseline_predictions,
                out_dir / "performance.html" if (out_dir and make_html) else None, timestamp)
    else:
        s["note"] = "no API predictions for this batch: only schema and data-quality checks ran"

    alerts = evaluate_alerts(s)
    s["status"] = ("CRITICAL" if any(a["severity"] == "critical" for a in alerts)
                   else "WARNING" if any(a["severity"] == "warning" for a in alerts) else "OK")
    s["n_alerts"] = {sev: sum(a["severity"] == sev for a in alerts) for sev in ("critical", "warning", "info")}
    if out_dir is not None:
        (out_dir / "summary.json").write_text(json.dumps(s, indent=2, default=float))
        (out_dir / "alerts.json").write_text(json.dumps(alerts, indent=2))
    return s, alerts, snaps


# --------------------------------------------------------------------------- #
# Cross-run comparison table + static index dashboard
# --------------------------------------------------------------------------- #
def write_comparison(reports_dir: Path = C.REPORTS_DIR) -> pd.DataFrame:
    rows = []
    for f in sorted(reports_dir.glob("*/summary.json")):
        if f.parent.name == "stream":
            continue
        s = json.loads(f.read_text())
        perf = s.get("performance", {})
        rows.append({
            "run": s["tag"], "status": s["status"], "critical": s["n_alerts"]["critical"],
            "warnings": s["n_alerts"]["warning"], "schema_ok": s["schema"]["ok"],
            "api_http": s.get("api_probe", {}).get("status_code", ""),
            "drifted_cols": (f"{s['data_drift']['n_drifted']}/{s['data_drift']['n_columns']}"
                             if "data_drift" in s else ""),
            "score_psi": round(s["prediction_drift"]["score_psi"], 4) if "prediction_drift" in s else None,
            "mean_pd": round(perf["mean_pred"], 4) if perf else None,
            "roc_auc": round(perf["roc_auc"], 4) if perf else None,
            "ks": round(perf["ks"], 4) if perf else None,
            "brier": round(perf["brier"], 4) if perf else None,
        })
    if not rows:
        return pd.DataFrame()
    order = {"original": 0}
    df = pd.DataFrame(rows).sort_values("run", key=lambda r: r.map(lambda x: order.get(x, 1)))
    df.to_csv(reports_dir / "comparison.csv", index=False)
    md = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    md += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    (reports_dir / "comparison.md").write_text("\n".join(md) + "\n")

    color = {"OK": "#1a7f37", "WARNING": "#9a6700", "CRITICAL": "#cf222e"}
    trs = []
    for r in df.to_dict("records"):
        links = " · ".join(f'<a href="{r["run"]}/{n}.html">{n.replace("_", " ")}</a>'
                           for n in ("data_drift", "performance") if (reports_dir / r["run"] / f"{n}.html").exists())
        alerts = json.loads((reports_dir / r["run"] / "alerts.json").read_text())
        alert_txt = "<br>".join(f"<b>{a['severity'].upper()}</b> [{a['check']}] {html.escape(a['message'])}"
                                for a in alerts if a["severity"] != "info" or a["check"] == "api_contract") or "none"
        cells = "".join(f"<td>{'' if v is None or (isinstance(v, float) and np.isnan(v)) else v}</td>"
                        for k, v in r.items() if k not in ("run", "status"))
        trs.append(f'<tr><td><b>{r["run"]}</b></td><td style="color:{color[r["status"]]};font-weight:700">'
                   f'{r["status"]}</td>{cells}<td>{links}</td><td class="a">{alert_txt}</td></tr>')
    head = "".join(f"<th>{c}</th>" for c in df.columns) + "<th>Evidently reports</th><th>alerts</th>"
    (reports_dir / "index.html").write_text(f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Credit risk model monitoring</title><style>
body{{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:2rem;color:#1f2328}}
table{{border-collapse:collapse;font-size:14px}}th,td{{border:1px solid #d0d7de;padding:6px 10px;vertical-align:top}}
th{{background:#f6f8fa}}td.a{{font-size:12px;max-width:520px}}</style></head><body>
<h1>Credit risk model monitoring</h1>
<p>Each row is one batch sent to the deployed API. Reference = training sample; performance baseline =
clean test set through the API. Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by monitoring/monitoring.py.</p>
<table><tr>{head}</tr>{''.join(trs)}</table>
<p><a href="stream/timeline.png">Streaming simulation timeline</a> (monitoring/simulate_stream.py)</p>
</body></html>""")
    return df


def print_summary(s: dict, alerts: list[dict]):
    print("\n" + "=" * 70)
    print(f" Monitoring run '{s['tag']}': {s['n_rows']:,} rows  ->  STATUS {s['status']}")
    print("=" * 70)
    print(f"  schema ok: {s['schema']['ok']}" + (f" | API probe: HTTP {s['api_probe'].get('status_code')}"
                                                 if "api_probe" in s else ""))
    if "data_drift" in s:
        d = s["data_drift"]
        print(f"  data drift: {d['n_drifted']}/{d['n_columns']} monitored columns drifted "
              f"{d['drifted_columns'][:6]}")
    if "prediction_drift" in s:
        p = s["prediction_drift"]
        print(f"  prediction drift: PSI {p['score_psi']:.4f} | mean PD {p['mean_pd_reference']:.4f} -> "
              f"{p['mean_pd_current']:.4f}")
    if "performance" in s:
        p, b = s["performance"], s.get("baseline_performance", {})
        print(f"  performance: ROC-AUC {p['roc_auc']:.4f} (baseline {b.get('roc_auc', float('nan')):.4f}) | "
              f"KS {p['ks']:.4f} | Brier {p['brier']:.4f}")
    for a in alerts:
        print(f"  ALERT [{a['severity'].upper():8s}] {a['check']}: {a['message']}")
    if not alerts:
        print("  no alerts: production data looks like the reference")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="original / economic_shock / out_of_bounds / ...")
    ap.add_argument("--current", type=Path, default=None,
                    help="feature CSV of this batch (default: test.csv for 'original', "
                         "data/monitoring/<tag>_test.csv otherwise)")
    ap.add_argument("--predictions", type=Path, default=None,
                    help="API scores from deployment/inference.py (default: reports/inference/<tag>_predictions.csv)")
    ap.add_argument("--reference", type=Path, default=C.REFERENCE_CSV)
    ap.add_argument("--baseline-metrics", type=Path, default=C.BASELINE_METRICS)
    ap.add_argument("--baseline-predictions", type=Path, default=C.BASELINE_PREDICTIONS)
    ap.add_argument("--metadata", type=Path, default=C.FEATURE_METADATA)
    ap.add_argument("--out-dir", type=Path, default=C.REPORTS_DIR)
    ap.add_argument("--probe-api", action="store_true", help="on a schema failure, send 5 rows to the API")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--fail-on-alert", action="store_true", help="exit 1 when a critical alert fires")
    args = ap.parse_args()

    current_path = args.current or (C.TEST_CSV if args.tag == "original"
                                    else C.MONITORING_DATA_DIR / f"{args.tag}_test.csv")
    pred_path = args.predictions or (C.INFERENCE_DIR / f"{args.tag}_predictions.csv")

    meta = json.loads(args.metadata.read_text())
    reference = pd.read_csv(args.reference)
    current = pd.read_csv(current_path, low_memory=False)
    predictions = pd.read_csv(pred_path) if pred_path.exists() else None
    if predictions is None:
        print(f"note: {pred_path} not found -> no prediction / performance checks for '{args.tag}'")
    baseline_metrics = (json.loads(args.baseline_metrics.read_text())["metrics"]
                        if args.baseline_metrics.exists() else None)
    baseline_pred = pd.read_csv(args.baseline_predictions) if args.baseline_predictions.exists() else None

    s, alerts, _ = run_monitoring(current, predictions, reference, meta, baseline_metrics, baseline_pred,
                                  tag=args.tag, out_dir=args.out_dir / args.tag,
                                  api_url=args.url if args.probe_api else None)
    print_summary(s, alerts)
    write_comparison(args.out_dir)
    print(f"\nreports: {args.out_dir / args.tag}/  |  dashboard: {args.out_dir / 'index.html'}")
    if args.fail_on_alert and s["status"] == "CRITICAL":
        sys.exit(1)


if __name__ == "__main__":
    main()
