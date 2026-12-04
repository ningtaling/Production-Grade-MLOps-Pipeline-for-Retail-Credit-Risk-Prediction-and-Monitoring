"""
Send a test dataset to the DEPLOYED prediction API and validate the results.

This is the client for assignment step #7 (original test data) and is reused by
Rita for step #9 (changed test data). It never loads the model itself: every
score comes back from the running API (local uvicorn or the Docker container).

Steps
-----
1. Wait for ``GET /health`` and read ``GET /model_info``.
2. Read the dataset (rows of ``data/processed/test.csv``), drop ``TARGET`` and send
   the feature rows to ``POST /predict_batch`` in batches.
3. Compute ROC-AUC (primary), KS and Brier score (plus Gini, PR-AUC, log loss)
   against the true ``TARGET``, and the API latency / throughput.
4. Optionally compare the API scores with the offline scores from training
   (``models/test_predictions.csv``) to prove the deployed model is the same model.
5. Save ``<tag>_predictions.csv`` (SK_ID_CURR, TARGET, score) and ``<tag>_metrics.json``.

Usage
-----
    python deployment/inference.py                                   # original test set -> reports/inference/
    python deployment/inference.py --reference-predictions models/test_predictions.csv
    python deployment/inference.py --input data/monitoring/changed_test.csv --tag changed   # Rita (monitoring)
    python deployment/inference.py --write-sample deployment/sample_request.json           # one record for /docs
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             roc_auc_score, roc_curve)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def display_path(path: Path) -> str:
    """Path relative to the repo root when possible, so saved reports don't contain local home directories."""
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)
ID_COL = "SK_ID_CURR"
TARGET = "TARGET"


# --------------------------------------------------------------------------- #
# Metrics (same definitions as src/train.py)
# --------------------------------------------------------------------------- #
def ks_stat(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def compute_metrics(y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {"roc_auc": float(auc), "ks": ks_stat(y, p), "brier": float(brier_score_loss(y, p)),
            "gini": float(2 * auc - 1), "pr_auc": float(average_precision_score(y, p)),
            "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))),
            "mean_pred": float(np.mean(p)), "base_rate": float(np.mean(y))}


# --------------------------------------------------------------------------- #
# API helpers
# --------------------------------------------------------------------------- #
def wait_for_api(url: str, timeout: float) -> dict:
    t_end = time.time() + timeout
    while True:
        try:
            r = requests.get(f"{url}/health", timeout=5)
            if r.ok:
                return r.json()
        except requests.ConnectionError:
            pass
        if time.time() > t_end:
            sys.exit(f"API at {url} is not reachable after {timeout:.0f}s "
                     "(is the container / uvicorn running?)")
        time.sleep(1)


def post_batch(session: requests.Session, url: str, chunk: pd.DataFrame, timeout: float) -> list[dict]:
    # to_json turns NaN into null and handles numpy dtypes; much faster than json.dumps on dicts
    body = '{"records":' + chunk.to_json(orient="records", double_precision=15) + "}"
    r = session.post(f"{url}/predict_batch", data=body.encode(),
                     headers={"Content-Type": "application/json"}, timeout=timeout)
    if r.status_code != 200:
        try:
            detail = json.dumps(r.json(), indent=2)[:3000]
        except ValueError:
            detail = r.text[:3000]
        sys.exit(f"API returned HTTP {r.status_code}:\n{detail}")
    return r.json()["predictions"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=PROJECT_ROOT / "data" / "processed" / "test.csv")
    ap.add_argument("--url", default="http://localhost:8000", help="base URL of the deployed API")
    ap.add_argument("--tag", default="original", help="name of this run: original / changed / ...")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports" / "inference")
    ap.add_argument("--batch-size", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=None, help="only send the first N rows (quick check)")
    ap.add_argument("--reference-predictions", type=Path, default=None,
                    help="offline scores from training (models/test_predictions.csv) to compare against")
    ap.add_argument("--reference-column", default="score_xgb")
    ap.add_argument("--wait", type=float, default=60, help="seconds to wait for /health")
    ap.add_argument("--timeout", type=float, default=300, help="seconds per HTTP request")
    ap.add_argument("--write-sample", type=Path, default=None,
                    help="write the first row as a JSON request body for /predict and exit")
    args = ap.parse_args()
    url = args.url.rstrip("/")

    df = pd.read_csv(args.input, nrows=args.limit)
    has_target = TARGET in df.columns
    features = df.drop(columns=[TARGET]) if has_target else df  # the API never sees the label

    if args.write_sample:
        args.write_sample.parent.mkdir(parents=True, exist_ok=True)
        args.write_sample.write_text(json.dumps(json.loads(features.head(1).to_json(orient="records"))[0],
                                                indent=2))
        print(f"wrote one {len(features.columns)}-column record to {args.write_sample}")
        return

    health = wait_for_api(url, args.wait)
    info = requests.get(f"{url}/model_info", timeout=10).json()
    print(f"API {url} is up | model {info['model_version']} ({info['estimator']}, "
          f"{info['n_required_features']} features, loaded from {info['loaded_from']})")
    print(f"sending {len(df):,} rows from {display_path(args.input)} in batches of {args.batch_size} ...")

    session = requests.Session()
    preds, latencies = [], []
    t0 = time.perf_counter()
    n_batches = (len(features) + args.batch_size - 1) // args.batch_size
    for b, start in enumerate(range(0, len(features), args.batch_size), 1):
        chunk = features.iloc[start:start + args.batch_size]
        t = time.perf_counter()
        preds += post_batch(session, url, chunk, args.timeout)
        latencies.append(time.perf_counter() - t)
        if b == 1 or b % 10 == 0 or b == n_batches:
            print(f"  batch {b}/{n_batches}: {len(preds):,} rows scored")
    total_s = time.perf_counter() - t0

    scores = np.array([p["probability_default"] for p in preds])
    out = pd.DataFrame({ID_COL: df[ID_COL].values if ID_COL in df else np.arange(len(df))})
    if ID_COL in df:
        returned = [p["SK_ID_CURR"] for p in preds]
        assert returned == df[ID_COL].tolist(), "API returned predictions in a different order"
    if has_target:
        out[TARGET] = df[TARGET].values
    out["score"] = scores
    out["prediction"] = [p["prediction"] for p in preds]

    lat_ms = np.array(latencies) * 1000
    summary = {
        "tag": args.tag, "input": display_path(args.input), "api_url": url, "n_rows": int(len(df)),
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {k: info.get(k) for k in ("model_version", "estimator", "loaded_from", "model_uri",
                                           "threshold", "n_required_features", "library_versions")},
        "latency": {"total_seconds": round(total_s, 2), "rows_per_second": round(len(df) / total_s, 1),
                    "batch_size": args.batch_size, "n_batches": n_batches,
                    "batch_ms_p50": round(float(np.percentile(lat_ms, 50)), 1),
                    "batch_ms_p95": round(float(np.percentile(lat_ms, 95)), 1)},
    }
    if has_target:
        summary["metrics"] = compute_metrics(out[TARGET].values, scores)

    if args.reference_predictions:
        ref = pd.read_csv(args.reference_predictions, usecols=[ID_COL, args.reference_column])
        m = out.merge(ref, on=ID_COL, how="inner")
        diff = (m["score"] - m[args.reference_column]).abs()
        summary["reference_check"] = {"file": str(args.reference_predictions), "column": args.reference_column,
                                      "n_matched": int(len(m)), "max_abs_diff": float(diff.max()),
                                      "mean_abs_diff": float(diff.mean())}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = args.out_dir / f"{args.tag}_predictions.csv"
    metrics_path = args.out_dir / f"{args.tag}_metrics.json"
    out.to_csv(pred_path, index=False)
    metrics_path.write_text(json.dumps(summary, indent=2))

    # console summary (this is what the demo video shows)
    print("\n" + "=" * 60)
    print(f" Deployed-model results on '{args.tag}' data ({len(df):,} rows)")
    print("=" * 60)
    if has_target:
        mt = summary["metrics"]
        print(f"  ROC-AUC      {mt['roc_auc']:.4f}   (primary metric)")
        print(f"  KS           {mt['ks']:.4f}")
        print(f"  Brier score  {mt['brier']:.4f}")
        print(f"  Gini {mt['gini']:.4f} | PR-AUC {mt['pr_auc']:.4f} | "
              f"mean PD {mt['mean_pred']:.4f} vs default rate {mt['base_rate']:.4f}")
    else:
        print("  no TARGET column -> scores only, no metrics")
    lt = summary["latency"]
    print(f"  latency: {lt['total_seconds']}s total, {lt['rows_per_second']:,} rows/s, "
          f"batch p50 {lt['batch_ms_p50']} ms / p95 {lt['batch_ms_p95']} ms")
    if "reference_check" in summary:
        rc = summary["reference_check"]
        print(f"  vs offline scores: {rc['n_matched']:,} matched, max |diff| {rc['max_abs_diff']:.2e}")
    print(f"\nsaved {pred_path}\n      {metrics_path}")


if __name__ == "__main__":
    main()
