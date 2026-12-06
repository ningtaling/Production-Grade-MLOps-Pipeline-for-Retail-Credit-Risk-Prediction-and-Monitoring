"""
Build the monitoring REFERENCE dataset (assignment step 4a): what "normal" data looks like.

The reference is a random sample of the TRAINING set (the data the model learned from), scored by
the DEPLOYED API so the reference prediction distribution comes from the same service that is
monitored. Only the monitored columns, TARGET and the score are kept.

    data/processed/train.csv --sample--> /predict_batch --> data/monitoring/reference.csv

Why train and not test: the test set is what we validate in production (step 4b), so it must not
also be the yardstick. Model PERFORMANCE is compared to the clean-test run instead
(reports/inference/original_metrics.json), because in-sample train scores are optimistic.

Usage
-----
    python monitoring/build_reference.py                      # 50,000 rows, seed 42
    python monitoring/build_reference.py --n 20000 --url http://localhost:8000
    python monitoring/build_reference.py --input data/monitoring/train_sample_50k.csv.gz
"""
from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deployment"))
import config as C  # noqa: E402
from inference import post_batch, wait_for_api  # noqa: E402  (Mike's API client, reused)


def sample_csv(path: Path, n: int, seed: int, total_rows: int | None = None) -> pd.DataFrame:
    """Random sample of ~n rows read in chunks, so the 550 MB train.csv never has to fit in memory."""
    if total_rows is None:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as f:
            total_rows = sum(1 for _ in f) - 1
    p = min(1.0, n / total_rows)
    rng = np.random.default_rng(seed)
    parts = [ch[rng.random(len(ch)) < p] for ch in pd.read_csv(path, chunksize=20_000, low_memory=False)]
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=C.TRAIN_CSV)
    ap.add_argument("--out", type=Path, default=C.REFERENCE_CSV)
    ap.add_argument("--n", type=int, default=50_000, help="reference sample size")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--batch-size", type=int, default=1000)
    args = ap.parse_args()
    url = args.url.rstrip("/")

    print(f"sampling ~{args.n:,} rows from {args.input} ...")
    df = sample_csv(args.input, args.n, args.seed)
    print(f"  {len(df):,} rows, default rate {df[C.TARGET].mean():.4f}")

    wait_for_api(url, 60)
    features = df.drop(columns=[C.TARGET])
    session = requests.Session()
    preds = []
    for start in range(0, len(features), args.batch_size):
        preds += post_batch(session, url, features.iloc[start:start + args.batch_size], 300)
    print(f"  scored {len(preds):,} rows through {url}/predict_batch")

    keep = [C.ID_COL, C.TARGET] + [c for c in C.MONITORED_COLUMNS if c in df]
    ref = df[keep].copy()
    ref[C.SCORE] = [p["probability_default"] for p in preds]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ref.to_csv(args.out, index=False)
    print(f"wrote {args.out}  ({len(ref):,} rows, {len(keep) - 2} monitored columns + score, "
          f"mean score {ref[C.SCORE].mean():.4f})")


if __name__ == "__main__":
    main()
