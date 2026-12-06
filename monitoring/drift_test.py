"""
Create "drifted" / corrupted copies of the test set (assignment step 5: stress test / drift simulation).

Each scenario starts from the clean, isolated test set (data/processed/test.csv), changes it in
one well-defined way and writes ``data/monitoring/<scenario>_test.csv``. TARGET is never changed,
so the model performance on the changed data can still be measured.

Scenarios
---------
economic_shock      Covariate drift. Income x 0.3 and loan amount x 2 (a recession: lower income,
                    bigger loans). The engineered ratios that depend on them (CREDIT_INCOME_RATIO,
                    ANNUITY_INCOME_RATIO, PAYMENT_RATE, GOODS_CREDIT_RATIO, INCOME_PER_PERSON) are
                    recomputed with the same formulas as src/preprocessing.py, otherwise the rows
                    would contradict themselves.
ext_source_shuffle  Concept-drift style failure. The external credit scores (the model's strongest
                    features) are shuffled between applicants, e.g. the bureau feed is joined on the
                    wrong key. Every column keeps exactly the same distribution, so feature drift
                    tests should NOT fire; only performance monitoring (labels) can catch it.
out_of_bounds       Data-quality failure. A share of rows (default 20%) gets impossible values:
                    EXT_SOURCE_2 in [1.5, 5] (valid range 0-1), positive DAYS_BIRTH (sign bug),
                    negative AMT_INCOME_TOTAL.
column_swap         Pipeline bug. AMT_INCOME_TOTAL and AMT_CREDIT are swapped for every row
                    (a wrong column mapping in an upstream ETL job).
schema_change       Contract break. EXT_SOURCE_3 is dropped and AMT_CREDIT is renamed to
                    ``amt_credit``. The API must reject this with HTTP 422 instead of scoring it.

Usage
-----
    python monitoring/drift_test.py                          # all scenarios
    python monitoring/drift_test.py --scenario economic_shock --scenario out_of_bounds
    python monitoring/drift_test.py --frac 0.3 --seed 7      # stronger corruption, other seed
    python monitoring/drift_test.py --list
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402


def safe_div(a, b):
    """Same helper as src/preprocessing.py: division with NaN where the denominator is 0."""
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b == 0, np.nan, a / b)


def recompute_amount_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute the engineered ratios that use income / credit (formulas from src/preprocessing.py)."""
    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"} <= set(df):
        df["CREDIT_INCOME_RATIO"] = safe_div(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"])
    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"} <= set(df):
        df["ANNUITY_INCOME_RATIO"] = safe_div(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"])
    if {"AMT_ANNUITY", "AMT_CREDIT"} <= set(df):
        df["PAYMENT_RATE"] = safe_div(df["AMT_ANNUITY"], df["AMT_CREDIT"])
    if {"AMT_GOODS_PRICE", "AMT_CREDIT"} <= set(df):
        df["GOODS_CREDIT_RATIO"] = safe_div(df["AMT_GOODS_PRICE"], df["AMT_CREDIT"])
    if {"AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"} <= set(df):
        df["INCOME_PER_PERSON"] = safe_div(df["AMT_INCOME_TOTAL"], df["CNT_FAM_MEMBERS"])
    return df


# --------------------------------------------------------------------------- #
# Scenarios: each takes (clean test df, rng, frac) and returns (changed df, description dict)
# --------------------------------------------------------------------------- #
def economic_shock(df: pd.DataFrame, rng: np.random.Generator, frac: float):
    df = df.copy()
    df["AMT_INCOME_TOTAL"] = df["AMT_INCOME_TOTAL"] * 0.3
    df["AMT_CREDIT"] = df["AMT_CREDIT"] * 2
    df = recompute_amount_ratios(df)
    return df, {
        "type": "covariate drift",
        "changes": ["AMT_INCOME_TOTAL x 0.3", "AMT_CREDIT x 2",
                    "recomputed CREDIT_INCOME_RATIO, ANNUITY_INCOME_RATIO, PAYMENT_RATE, "
                    "GOODS_CREDIT_RATIO, INCOME_PER_PERSON"],
        "rows_changed": int(len(df)),
        "expected_detection": "feature drift on the amount columns and ratios",
    }


EXT_COLS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_MEAN", "EXT_SOURCE_STD",
            "EXT_SOURCE_MIN", "EXT_SOURCE_MAX", "EXT_SOURCE_N_MISSING"]


def ext_source_shuffle(df: pd.DataFrame, rng: np.random.Generator, frac: float):
    df = df.copy()
    cols = [c for c in EXT_COLS if c in df]
    perm = rng.permutation(len(df))
    # the whole block moves together, so each row stays internally consistent (MEAN = mean of 1-3)
    df[cols] = df[cols].to_numpy()[perm]
    return df, {
        "type": "concept drift (relationship between features and target broken)",
        "changes": [f"rows of {', '.join(cols)} shuffled between applicants"],
        "rows_changed": int(len(df)),
        "expected_detection": "no feature drift (same distributions); ROC-AUC drop needs labels",
    }


def out_of_bounds(df: pd.DataFrame, rng: np.random.Generator, frac: float):
    df = df.copy()
    n = len(df)
    idx = rng.choice(n, size=int(round(frac * n)), replace=False)
    pos = df.index[idx]
    df.loc[pos, "EXT_SOURCE_2"] = rng.uniform(1.5, 5.0, size=len(pos))
    df.loc[pos, "DAYS_BIRTH"] = df.loc[pos, "DAYS_BIRTH"].abs()
    df.loc[pos, "AMT_INCOME_TOTAL"] = -df.loc[pos, "AMT_INCOME_TOTAL"].abs()
    return df, {
        "type": "data quality (out-of-bounds values)",
        "changes": [f"{frac:.0%} of rows: EXT_SOURCE_2 ~ U(1.5, 5)", "DAYS_BIRTH sign flipped (positive)",
                    "AMT_INCOME_TOTAL negative"],
        "rows_changed": int(len(pos)),
        "note": "derived columns (EXT_SOURCE_MEAN, AGE_YEARS, ratios) are left as they were: the bug "
                "is in the raw feed",
        "expected_detection": "range checks + drift on EXT_SOURCE_2, DAYS_BIRTH, AMT_INCOME_TOTAL",
    }


def column_swap(df: pd.DataFrame, rng: np.random.Generator, frac: float):
    df = df.copy()
    df[["AMT_INCOME_TOTAL", "AMT_CREDIT"]] = df[["AMT_CREDIT", "AMT_INCOME_TOTAL"]].to_numpy()
    return df, {
        "type": "pipeline bug (swapped columns)",
        "changes": ["AMT_INCOME_TOTAL <-> AMT_CREDIT for every row (ratios not recomputed)"],
        "rows_changed": int(len(df)),
        "expected_detection": "feature drift on both swapped columns",
    }


def schema_change(df: pd.DataFrame, rng: np.random.Generator, frac: float):
    df = df.drop(columns=["EXT_SOURCE_3"]).rename(columns={"AMT_CREDIT": "amt_credit"})
    return df, {
        "type": "schema / contract break",
        "changes": ["EXT_SOURCE_3 dropped", "AMT_CREDIT renamed to amt_credit"],
        "rows_changed": int(len(df)),
        "expected_detection": "schema check fails; API answers HTTP 422 and scores nothing",
    }


SCENARIOS: dict[str, Callable] = {
    "economic_shock": economic_shock,
    "ext_source_shuffle": ext_source_shuffle,
    "out_of_bounds": out_of_bounds,
    "column_swap": column_swap,
    "schema_change": schema_change,
}


def make_scenario(name: str, df: pd.DataFrame, seed: int = 42, frac: float = 0.2):
    """Return (changed df, description) for one scenario. Used by the CLI and the tests."""
    rng = np.random.default_rng(seed)
    return SCENARIOS[name](df, rng, frac)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=C.TEST_CSV, help="clean test set")
    ap.add_argument("--out-dir", type=Path, default=C.MONITORING_DATA_DIR)
    ap.add_argument("--scenario", action="append", choices=list(SCENARIOS),
                    help="scenario to build (repeatable); default: all")
    ap.add_argument("--frac", type=float, default=0.2, help="share of rows corrupted in out_of_bounds")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--list", action="store_true", help="list the scenarios and exit")
    args = ap.parse_args()

    if args.list:
        for name, fn in SCENARIOS.items():
            print(f"{name:20s} {fn.__name__}")
        return

    names = args.scenario or list(SCENARIOS)
    print(f"reading {args.input} ...")
    clean = pd.read_csv(args.input, low_memory=False)
    print(f"  {len(clean):,} rows x {clean.shape[1]} columns, default rate {clean[C.TARGET].mean():.4f}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source": str(args.input.name), "seed": args.seed, "scenarios": {}}
    for name in names:
        changed, info = make_scenario(name, clean, seed=args.seed, frac=args.frac)
        assert changed[C.TARGET].equals(clean[C.TARGET]), "TARGET must never change"
        path = args.out_dir / f"{name}_test.csv"
        changed.to_csv(path, index=False)
        info["file"] = path.name
        manifest["scenarios"][name] = info
        print(f"  {name:20s} -> {path}  ({info['type']})")

    # changed_test.csv = the headline scenario from the task split (income x 0.3, credit x 2)
    if "economic_shock" in names:
        (args.out_dir / "changed_test.csv").write_bytes((args.out_dir / "economic_shock_test.csv").read_bytes())
        print(f"  changed_test.csv     = copy of economic_shock_test.csv")

    mpath = args.out_dir / "scenarios.json"
    if mpath.exists():  # keep scenarios built in earlier runs
        old = json.loads(mpath.read_text())
        old.get("scenarios", {}).update(manifest["scenarios"])
        manifest["scenarios"] = old["scenarios"]
    mpath.write_text(json.dumps(manifest, indent=2))
    print(f"wrote {mpath}")


if __name__ == "__main__":
    main()
