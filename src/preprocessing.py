"""
Data engineering for the Home Credit Default Risk project.

Pipeline
--------
1. Load the Kaggle tables from ``data/raw/``.
2. Clean ``application_train`` and add applicant-level engineered features.
3. Aggregate the historical tables (bureau, bureau_balance, previous_application,
   POS_CASH_balance, installments_payments, credit_card_balance) to one row per
   ``SK_ID_CURR`` and left-join them onto the applications.
4. 80/20 stratified train/test split on ``TARGET``.
5. Fit the preprocessor (column drop rules, imputation, scaling, one-hot) on the
   TRAIN split only and save it, so the training and inference stages reuse exactly the same object.

Outputs (``data/processed/``)
-----------------------------
- ``train.csv`` / ``test.csv``   : SK_ID_CURR, TARGET + engineered features
                                   (NOT imputed / encoded -> raw-ish model input)
- ``preprocessor.joblib``        : sklearn ColumnTransformer fitted on train only
- ``feature_metadata.json``      : column lists, dropped columns, split summary

Data-leakage safeguards
-----------------------
- Historical-table aggregates are computed per applicant from that applicant's
  own records and never use TARGET, so they do not mix information across rows.
- Every statistic that is learned from data (missing-rate drop rule, constant
  columns, medians, scaler means, one-hot categories) is computed on the train
  split only. The test split is only ever *transformed*.
- Kaggle's ``application_test.csv`` has no labels and is not used here.

Usage
-----
    python src/preprocessing.py                      # full run
    python src/preprocessing.py --nrows 20000        # quick dev run
    python src/preprocessing.py --app-only           # skip historical tables
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("preprocessing")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ID_COL = "SK_ID_CURR"
TARGET = "TARGET"
DAYS_ANOMALY = 365243  # Home Credit placeholder for "not applicable" in DAYS_* columns

RAW_FILES = {
    "application": "application_train.csv",
    "bureau": "bureau.csv",
    "bureau_balance": "bureau_balance.csv",
    "previous": "previous_application.csv",
    "pos": "POS_CASH_balance.csv",
    "installments": "installments_payments.csv",
    "credit_card": "credit_card_balance.csv",
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
@contextmanager
def timer(name: str):
    t0 = time.time()
    yield
    log.info("%s done in %.1fs", name, time.time() - t0)


def categorical_columns(df: pd.DataFrame) -> list[str]:
    """Non-numeric columns (works for object, str and category dtypes, pandas 2 & 3)."""
    return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]


def numeric_columns(df: pd.DataFrame, exclude: tuple[str, ...] = ()) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in exclude]


def downcast(df: pd.DataFrame) -> pd.DataFrame:
    """float64 -> float32 and int64 -> smallest int, to keep the big tables in memory."""
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].astype(np.float32)
        elif pd.api.types.is_integer_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], downcast="integer")
    return df


def read_table(raw_dir: Path, key: str, nrows: int | None = None) -> pd.DataFrame:
    path = raw_dir / RAW_FILES[key]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the Kaggle data first (see data/README.md)."
        )
    return downcast(pd.read_csv(path, nrows=nrows))


def one_hot(df: pd.DataFrame, cols: list[str], min_freq: float = 0.01) -> tuple[pd.DataFrame, list[str]]:
    """One-hot encode selected categorical columns of a historical table.

    Categories rarer than ``min_freq`` are grouped into ``OTHER`` to stop the
    aggregated feature count from exploding. These tables are historical records
    (not split into train/test), and the grouping uses no target information.
    """
    cols = [c for c in cols if c in df.columns]
    for c in cols:
        s = df[c].astype("object").fillna("MISSING")
        freq = s.value_counts(normalize=True)
        rare = freq[freq < min_freq].index
        df[c] = s.where(~s.isin(rare), "OTHER")
    before = set(df.columns)
    df = pd.get_dummies(df, columns=cols, dtype=np.uint8)
    new_cols = [c for c in df.columns if c not in before]
    return df, new_cols


def aggregate(df: pd.DataFrame, group_col: str, prefix: str,
              num_aggs: dict[str, list[str]], cat_cols: list[str]) -> pd.DataFrame:
    """Group by ``group_col`` and flatten the column MultiIndex as PREFIX_COL_AGG."""
    agg_spec = {c: a for c, a in num_aggs.items() if c in df.columns}
    agg_spec.update({c: ["mean"] for c in cat_cols if c in df.columns})
    out = df.groupby(group_col).agg(agg_spec)
    out.columns = [f"{prefix}_{c}_{a}".upper() for c, a in out.columns]
    return out


def default_num_aggs(df: pd.DataFrame, exclude: tuple[str, ...]) -> dict[str, list[str]]:
    """min/max/mean for every numeric column, plus sum for money (AMT_*) columns."""
    aggs = {}
    for c in numeric_columns(df, exclude):
        aggs[c] = ["min", "max", "mean"] + (["sum"] if c.startswith("AMT_") else [])
    return aggs


def safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b == 0, np.nan, a / b)


# --------------------------------------------------------------------------- #
# Application table
# --------------------------------------------------------------------------- #
def clean_application(app: pd.DataFrame) -> pd.DataFrame:
    # 4 rows in the real data have CODE_GENDER == "XNA"
    if "CODE_GENDER" in app:
        app = app[app["CODE_GENDER"] != "XNA"].copy()

    # DAYS_EMPLOYED = 365243 means "not employed / pensioner"; keep the signal as a flag
    if "DAYS_EMPLOYED" in app:
        app["DAYS_EMPLOYED_ANOM"] = (app["DAYS_EMPLOYED"] == DAYS_ANOMALY).astype(np.uint8)
        app["DAYS_EMPLOYED"] = app["DAYS_EMPLOYED"].replace(DAYS_ANOMALY, np.nan)

    # Binary Y/N flags -> 0/1
    for c in ("FLAG_OWN_CAR", "FLAG_OWN_REALTY"):
        if c in app:
            app[c] = app[c].map({"Y": 1, "N": 0}).astype(np.float32)
    return app


def engineer_application(app: pd.DataFrame) -> pd.DataFrame:
    def has(*cols):
        return all(c in app for c in cols)

    if has("AMT_CREDIT", "AMT_INCOME_TOTAL"):
        app["CREDIT_INCOME_RATIO"] = safe_div(app["AMT_CREDIT"], app["AMT_INCOME_TOTAL"])
    if has("AMT_ANNUITY", "AMT_INCOME_TOTAL"):
        app["ANNUITY_INCOME_RATIO"] = safe_div(app["AMT_ANNUITY"], app["AMT_INCOME_TOTAL"])
    if has("AMT_ANNUITY", "AMT_CREDIT"):
        # ~ 1 / loan term in months
        app["PAYMENT_RATE"] = safe_div(app["AMT_ANNUITY"], app["AMT_CREDIT"])
    if has("AMT_GOODS_PRICE", "AMT_CREDIT"):
        app["GOODS_CREDIT_RATIO"] = safe_div(app["AMT_GOODS_PRICE"], app["AMT_CREDIT"])
    if has("AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"):
        app["INCOME_PER_PERSON"] = safe_div(app["AMT_INCOME_TOTAL"], app["CNT_FAM_MEMBERS"])
    if has("DAYS_BIRTH"):
        app["AGE_YEARS"] = -app["DAYS_BIRTH"] / 365.25
    if has("DAYS_EMPLOYED", "DAYS_BIRTH"):
        app["EMPLOYED_TO_AGE_RATIO"] = safe_div(app["DAYS_EMPLOYED"], app["DAYS_BIRTH"])
    if has("DAYS_LAST_PHONE_CHANGE", "DAYS_BIRTH"):
        app["PHONE_CHANGE_TO_AGE_RATIO"] = safe_div(app["DAYS_LAST_PHONE_CHANGE"], app["DAYS_BIRTH"])

    ext = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in app]
    if ext:
        app["EXT_SOURCE_MEAN"] = app[ext].mean(axis=1)
        app["EXT_SOURCE_STD"] = app[ext].std(axis=1)
        app["EXT_SOURCE_MIN"] = app[ext].min(axis=1)
        app["EXT_SOURCE_MAX"] = app[ext].max(axis=1)
        app["EXT_SOURCE_N_MISSING"] = app[ext].isna().sum(axis=1)

    docs = [c for c in app.columns if c.startswith("FLAG_DOCUMENT_")]
    if docs:
        app["DOCUMENT_COUNT"] = app[docs].sum(axis=1)

    app["N_MISSING_APP"] = app.isna().sum(axis=1)
    return app


# --------------------------------------------------------------------------- #
# Historical tables -> one row per SK_ID_CURR
# --------------------------------------------------------------------------- #
def bureau_features(raw_dir: Path, nrows: int | None) -> pd.DataFrame:
    bureau = read_table(raw_dir, "bureau", nrows)
    bb = read_table(raw_dir, "bureau_balance", nrows)

    # bureau_balance -> one row per SK_ID_BUREAU
    bb, bb_cat = one_hot(bb, ["STATUS"])
    bb_agg = aggregate(bb, "SK_ID_BUREAU", "BB",
                       {"MONTHS_BALANCE": ["min", "max", "size"]}, bb_cat)
    bureau = bureau.join(bb_agg, on="SK_ID_BUREAU")
    del bb, bb_agg
    gc.collect()

    if {"AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM"} <= set(bureau.columns):
        bureau["DEBT_CREDIT_RATIO"] = safe_div(bureau["AMT_CREDIT_SUM_DEBT"], bureau["AMT_CREDIT_SUM"])
    if {"AMT_CREDIT_SUM_OVERDUE", "AMT_CREDIT_SUM"} <= set(bureau.columns):
        bureau["OVERDUE_CREDIT_RATIO"] = safe_div(bureau["AMT_CREDIT_SUM_OVERDUE"], bureau["AMT_CREDIT_SUM"])

    status = bureau["CREDIT_ACTIVE"].copy() if "CREDIT_ACTIVE" in bureau else None
    bureau, cat = one_hot(bureau, ["CREDIT_ACTIVE", "CREDIT_TYPE", "CREDIT_CURRENCY"])
    num = default_num_aggs(bureau, exclude=(ID_COL, "SK_ID_BUREAU", *cat))

    out = aggregate(bureau, ID_COL, "BURO", num, cat)
    out["BURO_COUNT"] = bureau.groupby(ID_COL).size()

    # Separate views of currently active and closed credits
    if status is not None:
        core = {c: a for c, a in num.items() if not c.startswith("BB_")}
        for label in ("Active", "Closed"):
            sub = bureau[status.values == label]
            if len(sub):
                out = out.join(aggregate(sub, ID_COL, f"BURO_{label}", core, []))
    return out


def previous_features(raw_dir: Path, nrows: int | None) -> pd.DataFrame:
    prev = read_table(raw_dir, "previous", nrows)
    for c in [c for c in prev.columns if c.startswith("DAYS_")]:
        prev[c] = prev[c].replace(DAYS_ANOMALY, np.nan)

    if {"AMT_APPLICATION", "AMT_CREDIT"} <= set(prev.columns):
        prev["APP_CREDIT_RATIO"] = safe_div(prev["AMT_APPLICATION"], prev["AMT_CREDIT"])

    status = prev["NAME_CONTRACT_STATUS"].copy() if "NAME_CONTRACT_STATUS" in prev else None
    prev, cat = one_hot(prev, ["NAME_CONTRACT_STATUS", "NAME_CONTRACT_TYPE", "NAME_CLIENT_TYPE",
                               "NAME_YIELD_GROUP", "CODE_REJECT_REASON", "NAME_PRODUCT_TYPE"])
    # drop remaining free-text-ish categoricals
    prev = prev.drop(columns=categorical_columns(prev))
    num = default_num_aggs(prev, exclude=(ID_COL, "SK_ID_PREV", *cat))

    out = aggregate(prev, ID_COL, "PREV", num, cat)
    out["PREV_COUNT"] = prev.groupby(ID_COL).size()
    if status is not None:
        for label in ("Approved", "Refused"):
            sub = prev[status.values == label]
            if len(sub):
                out = out.join(aggregate(sub, ID_COL, f"PREV_{label}", num, []))
    return out


def pos_features(raw_dir: Path, nrows: int | None) -> pd.DataFrame:
    pos = read_table(raw_dir, "pos", nrows)
    pos, cat = one_hot(pos, ["NAME_CONTRACT_STATUS"])
    num = {"MONTHS_BALANCE": ["max", "mean", "size"], "CNT_INSTALMENT_FUTURE": ["mean", "min"],
           "SK_DPD": ["max", "mean"], "SK_DPD_DEF": ["max", "mean"]}
    out = aggregate(pos, ID_COL, "POS", num, cat)
    out["POS_COUNT"] = pos.groupby(ID_COL).size()
    return out


def installments_features(raw_dir: Path, nrows: int | None) -> pd.DataFrame:
    ins = read_table(raw_dir, "installments", nrows)
    ins["PAYMENT_PERC"] = safe_div(ins["AMT_PAYMENT"], ins["AMT_INSTALMENT"])
    ins["PAYMENT_DIFF"] = ins["AMT_INSTALMENT"] - ins["AMT_PAYMENT"]
    ins["DPD"] = (ins["DAYS_ENTRY_PAYMENT"] - ins["DAYS_INSTALMENT"]).clip(lower=0)  # days past due
    ins["DBD"] = (ins["DAYS_INSTALMENT"] - ins["DAYS_ENTRY_PAYMENT"]).clip(lower=0)  # days before due
    ins["LATE_FLAG"] = (ins["DPD"] > 0).astype(np.uint8)
    num = {"NUM_INSTALMENT_VERSION": ["nunique"], "DPD": ["max", "mean", "sum"],
           "DBD": ["max", "mean", "sum"], "LATE_FLAG": ["mean"],
           "PAYMENT_PERC": ["min", "max", "mean"], "PAYMENT_DIFF": ["max", "mean", "sum"],
           "AMT_INSTALMENT": ["max", "mean", "sum"], "AMT_PAYMENT": ["min", "max", "mean", "sum"],
           "DAYS_ENTRY_PAYMENT": ["max", "mean"]}
    out = aggregate(ins, ID_COL, "INSTAL", num, [])
    out["INSTAL_COUNT"] = ins.groupby(ID_COL).size()
    return out


def credit_card_features(raw_dir: Path, nrows: int | None) -> pd.DataFrame:
    cc = read_table(raw_dir, "credit_card", nrows)
    if {"AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL"} <= set(cc.columns):
        cc["UTILIZATION"] = safe_div(cc["AMT_BALANCE"], cc["AMT_CREDIT_LIMIT_ACTUAL"])
    cc, cat = one_hot(cc, ["NAME_CONTRACT_STATUS"])
    num = {c: ["min", "max", "mean"] for c in numeric_columns(cc, (ID_COL, "SK_ID_PREV", *cat))}
    out = aggregate(cc, ID_COL, "CC", num, cat)
    out["CC_COUNT"] = cc.groupby(ID_COL).size()
    return out


HISTORY_BUILDERS = {
    "bureau": bureau_features,
    "previous": previous_features,
    "pos": pos_features,
    "installments": installments_features,
    "credit_card": credit_card_features,
}


# --------------------------------------------------------------------------- #
# Full feature table
# --------------------------------------------------------------------------- #
def build_feature_table(raw_dir: Path, nrows: int | None = None, app_only: bool = False) -> pd.DataFrame:
    with timer("application"):
        df = read_table(raw_dir, "application", nrows)
        df = engineer_application(clean_application(df))
        log.info("application: %s", df.shape)

    if not app_only:
        for name, builder in HISTORY_BUILDERS.items():
            with timer(name):
                feats = builder(raw_dir, nrows)
                df = df.join(feats, on=ID_COL)
                log.info("%s: +%d features -> %s", name, feats.shape[1], df.shape)
                del feats
                gc.collect()

    num = numeric_columns(df)
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    return downcast(df)


# --------------------------------------------------------------------------- #
# Split + preprocessor
# --------------------------------------------------------------------------- #
def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    train, test = train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=seed)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def select_feature_columns(train: pd.DataFrame, max_missing: float = 0.95):
    """Decide which columns the model uses. Uses the TRAIN split only."""
    features = [c for c in train.columns if c not in (ID_COL, TARGET)]
    miss = train[features].isna().mean()
    nunique = train[features].nunique(dropna=True)
    dropped_missing = sorted(miss[miss > max_missing].index)
    dropped_constant = sorted(set(nunique[nunique <= 1].index) - set(dropped_missing))
    keep = [c for c in features if c not in set(dropped_missing) | set(dropped_constant)]
    cat = [c for c in keep if c in categorical_columns(train)]
    num = [c for c in keep if c not in cat]
    return num, cat, dropped_missing, dropped_constant


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Unfitted preprocessor. The training stage can wrap it in a Pipeline with any model."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),  # needed by Logistic Regression; harmless for trees
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005,
                                 sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numeric, num_cols), ("cat", categorical, cat_cols)],
        remainder="drop", verbose_feature_names_out=False,
    )


def load_splits(processed_dir: Path | str = PROJECT_ROOT / "data" / "processed"):
    """Convenience loader for other members: returns X_train, y_train, X_test, y_test."""
    processed_dir = Path(processed_dir)
    train = pd.read_csv(processed_dir / "train.csv")
    test = pd.read_csv(processed_dir / "test.csv")
    return (train.drop(columns=[TARGET]), train[TARGET],
            test.drop(columns=[TARGET]), test[TARGET])


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-missing", type=float, default=0.95,
                   help="drop features whose TRAIN missing rate is above this")
    p.add_argument("--nrows", type=int, default=None, help="read only the first N rows of each table (dev)")
    p.add_argument("--app-only", action="store_true", help="skip the historical tables")
    p.add_argument("--parquet", action="store_true", help="also write .parquet copies (smaller, faster)")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = build_feature_table(args.raw_dir, args.nrows, args.app_only)

    with timer("split"):
        train, test = split(df, args.test_size, args.seed)
        del df
        gc.collect()
        log.info("train %s (default rate %.4f) | test %s (default rate %.4f)",
                 train.shape, train[TARGET].mean(), test.shape, test[TARGET].mean())
        overlap = set(train[ID_COL]) & set(test[ID_COL])
        assert not overlap, f"{len(overlap)} applicants appear in both splits"

    with timer("fit preprocessor on train"):
        num_cols, cat_cols, drop_miss, drop_const = select_feature_columns(train, args.max_missing)
        pre = build_preprocessor(num_cols, cat_cols)
        pre.fit(train[num_cols + cat_cols])
        joblib.dump(pre, args.out_dir / "preprocessor.joblib")
        n_out = len(pre.get_feature_names_out())
        log.info("model features: %d numeric + %d categorical -> %d after encoding "
                 "(dropped %d high-missing, %d constant)",
                 len(num_cols), len(cat_cols), n_out, len(drop_miss), len(drop_const))

    with timer("write outputs"):
        for name, part in (("train", train), ("test", test)):
            part.to_csv(args.out_dir / f"{name}.csv", index=False, float_format="%.6g")
            if args.parquet:
                part.to_parquet(args.out_dir / f"{name}.parquet", index=False)

        meta = {
            "id_col": ID_COL,
            "target": TARGET,
            "seed": args.seed,
            "test_size": args.test_size,
            "nrows": args.nrows,
            "app_only": args.app_only,
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "train_default_rate": float(train[TARGET].mean()),
            "test_default_rate": float(test[TARGET].mean()),
            "numeric_features": num_cols,
            "categorical_features": cat_cols,
            "dropped_high_missing": drop_miss,
            "dropped_constant": drop_const,
            "n_features_after_encoding": int(n_out),
        }
        (args.out_dir / "feature_metadata.json").write_text(json.dumps(meta, indent=2))
    log.info("Saved outputs to %s", args.out_dir)


if __name__ == "__main__":
    main()
