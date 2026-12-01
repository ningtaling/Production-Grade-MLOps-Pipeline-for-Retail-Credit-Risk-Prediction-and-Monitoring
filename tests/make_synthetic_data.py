"""
Generate a small fake copy of the Home Credit tables (same file names and the key
columns of the real schema) so the pipeline can be smoke-tested without the
2.5 GB Kaggle download. The numbers are random: never use them for results.

    python tests/make_synthetic_data.py --out data/synthetic --n 5000
    python src/preprocessing.py --raw-dir data/synthetic --out-dir data/synthetic_processed
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make(out: Path, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    ids = np.arange(100001, 100001 + n)

    def miss(x, p):
        x = np.asarray(x, dtype=object if np.asarray(x).dtype.kind in "OUS" else float)
        x[rng.random(len(x)) < p] = None if x.dtype == object else np.nan
        return x

    ext2 = rng.beta(4, 3, n)
    logit = -2.6 - 3.0 * (ext2 - 0.55) + rng.normal(0, 0.8, n)
    target = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    income = rng.lognormal(11.9, 0.5, n).round(-2)
    credit = (income * rng.uniform(1, 6, n)).round(-2)
    days_emp = -rng.integers(100, 12000, n)
    days_emp[rng.random(n) < 0.18] = 365243
    app = pd.DataFrame({
        "SK_ID_CURR": ids,
        "TARGET": target,
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1]),
        "CODE_GENDER": rng.choice(["F", "M", "XNA"], n, p=[0.65, 0.3499, 0.0001]),
        "FLAG_OWN_CAR": rng.choice(["Y", "N"], n),
        "FLAG_OWN_REALTY": rng.choice(["Y", "N"], n),
        "CNT_CHILDREN": rng.poisson(0.4, n),
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": miss(credit / rng.uniform(10, 60, n), 0.001),
        "AMT_GOODS_PRICE": miss(credit * rng.uniform(0.8, 1.0, n), 0.001),
        "NAME_INCOME_TYPE": rng.choice(["Working", "Commercial associate", "Pensioner", "State servant"], n),
        "NAME_EDUCATION_TYPE": rng.choice(["Secondary / secondary special", "Higher education",
                                           "Incomplete higher", "Lower secondary"], n, p=[.7, .24, .04, .02]),
        "NAME_FAMILY_STATUS": rng.choice(["Married", "Single / not married", "Civil marriage", "Widow"], n),
        "OCCUPATION_TYPE": miss(rng.choice(["Laborers", "Sales staff", "Core staff", "Managers", "Drivers"], n), 0.31),
        "ORGANIZATION_TYPE": rng.choice(["Business Entity Type 3", "XNA", "Self-employed", "Other"], n),
        "REGION_RATING_CLIENT": rng.choice([1, 2, 3], n, p=[.1, .75, .15]),
        "DAYS_BIRTH": -rng.integers(7500, 25000, n),
        "DAYS_EMPLOYED": days_emp,
        "DAYS_REGISTRATION": -rng.integers(0, 20000, n).astype(float),
        "DAYS_ID_PUBLISH": -rng.integers(0, 7000, n),
        "DAYS_LAST_PHONE_CHANGE": miss(-rng.integers(0, 4000, n), 0.0001),
        "CNT_FAM_MEMBERS": rng.integers(1, 6, n).astype(float),
        "OWN_CAR_AGE": miss(rng.integers(0, 30, n), 0.66),
        "EXT_SOURCE_1": miss(rng.beta(3, 3, n), 0.56),
        "EXT_SOURCE_2": miss(ext2, 0.002),
        "EXT_SOURCE_3": miss(rng.beta(4, 3, n), 0.2),
        "APARTMENTS_AVG": miss(rng.uniform(0, 1, n), 0.51),
        "COMMONAREA_MODE": miss(rng.uniform(0, 1, n), 0.98),  # tests the high-missing drop rule
        "FLAG_DOCUMENT_3": rng.integers(0, 2, n),
        "FLAG_DOCUMENT_6": rng.integers(0, 2, n),
        "FLAG_MOBIL": np.ones(n, dtype=int),  # constant -> dropped
    })
    app.to_csv(out / "application_train.csv", index=False)

    # bureau + bureau_balance
    nb = n * 5
    bureau = pd.DataFrame({
        "SK_ID_CURR": rng.choice(ids, nb),
        "SK_ID_BUREAU": np.arange(5000000, 5000000 + nb),
        "CREDIT_ACTIVE": rng.choice(["Closed", "Active", "Sold"], nb, p=[.62, .37, .01]),
        "CREDIT_CURRENCY": rng.choice(["currency 1", "currency 2"], nb, p=[.999, .001]),
        "DAYS_CREDIT": -rng.integers(0, 2900, nb),
        "CREDIT_DAY_OVERDUE": rng.choice([0, 0, 0, 0, 30], nb),
        "DAYS_CREDIT_ENDDATE": miss(rng.integers(-2900, 3000, nb), 0.06),
        "AMT_CREDIT_SUM": rng.lognormal(12, 1, nb),
        "AMT_CREDIT_SUM_DEBT": miss(rng.lognormal(10, 2, nb), 0.15),
        "AMT_CREDIT_SUM_OVERDUE": rng.choice([0.0, 0.0, 0.0, 500.0], nb),
        "CNT_CREDIT_PROLONG": rng.choice([0, 0, 0, 1], nb),
        "CREDIT_TYPE": rng.choice(["Consumer credit", "Credit card", "Car loan", "Mortgage"], nb, p=[.73, .23, .02, .02]),
    })
    bureau.to_csv(out / "bureau.csv", index=False)
    nbb = nb * 4
    pd.DataFrame({
        "SK_ID_BUREAU": rng.choice(bureau["SK_ID_BUREAU"], nbb),
        "MONTHS_BALANCE": -rng.integers(0, 96, nbb),
        "STATUS": rng.choice(["C", "0", "X", "1", "5"], nbb, p=[.5, .3, .15, .04, .01]),
    }).to_csv(out / "bureau_balance.csv", index=False)

    # previous applications
    npv = n * 4
    prev_ids = np.arange(2000000, 2000000 + npv)
    prev_curr = rng.choice(ids, npv)
    days_first = -rng.integers(0, 2900, npv).astype(float)
    days_first[rng.random(npv) < 0.4] = 365243
    pd.DataFrame({
        "SK_ID_PREV": prev_ids, "SK_ID_CURR": prev_curr,
        "NAME_CONTRACT_TYPE": rng.choice(["Consumer loans", "Cash loans", "Revolving loans"], npv),
        "AMT_ANNUITY": miss(rng.lognormal(9, 0.8, npv), 0.2),
        "AMT_APPLICATION": rng.lognormal(11, 1, npv),
        "AMT_CREDIT": rng.lognormal(11, 1, npv),
        "NAME_CONTRACT_STATUS": rng.choice(["Approved", "Canceled", "Refused", "Unused offer"], npv, p=[.62, .19, .17, .02]),
        "DAYS_DECISION": -rng.integers(1, 2900, npv),
        "CODE_REJECT_REASON": rng.choice(["XAP", "HC", "LIMIT", "SCO"], npv, p=[.8, .1, .05, .05]),
        "NAME_CLIENT_TYPE": rng.choice(["Repeater", "New", "Refreshed"], npv),
        "NAME_YIELD_GROUP": rng.choice(["XNA", "middle", "high", "low_normal"], npv),
        "NAME_PRODUCT_TYPE": rng.choice(["XNA", "x-sell", "walk-in"], npv),
        "NAME_GOODS_CATEGORY": rng.choice(["XNA", "Mobile", "Audio/Video"], npv),
        "CNT_PAYMENT": miss(rng.choice([6, 12, 24, 36], npv).astype(float), 0.2),
        "DAYS_FIRST_DUE": days_first,
        "DAYS_TERMINATION": days_first,
    }).to_csv(out / "previous_application.csv", index=False)

    # POS / installments / credit card
    npos = npv * 5
    pos_prev = rng.choice(npv, npos)
    pd.DataFrame({
        "SK_ID_PREV": prev_ids[pos_prev], "SK_ID_CURR": prev_curr[pos_prev],
        "MONTHS_BALANCE": -rng.integers(1, 96, npos),
        "CNT_INSTALMENT": rng.choice([6, 12, 24], npos).astype(float),
        "CNT_INSTALMENT_FUTURE": rng.integers(0, 24, npos).astype(float),
        "NAME_CONTRACT_STATUS": rng.choice(["Active", "Completed", "Signed"], npos, p=[.91, .08, .01]),
        "SK_DPD": rng.choice([0] * 30 + [5, 40], npos),
        "SK_DPD_DEF": rng.choice([0] * 60 + [3], npos),
    }).to_csv(out / "POS_CASH_balance.csv", index=False)

    nins = npv * 6
    ins_prev = rng.choice(npv, nins)
    d_inst = -rng.integers(1, 2900, nins).astype(float)
    pay_amt = rng.lognormal(9, 1, nins)
    pd.DataFrame({
        "SK_ID_PREV": prev_ids[ins_prev], "SK_ID_CURR": prev_curr[ins_prev],
        "NUM_INSTALMENT_VERSION": rng.choice([0, 1, 2], nins).astype(float),
        "NUM_INSTALMENT_NUMBER": rng.integers(1, 30, nins),
        "DAYS_INSTALMENT": d_inst,
        "DAYS_ENTRY_PAYMENT": miss(d_inst + rng.integers(-20, 15, nins), 0.001),
        "AMT_INSTALMENT": pay_amt,
        "AMT_PAYMENT": miss(pay_amt * rng.choice([1, 1, 1, 0.5, 0], nins), 0.001),
    }).to_csv(out / "installments_payments.csv", index=False)

    ncc = n * 2
    cc_prev = rng.choice(npv, ncc)
    limit = rng.choice([0, 45000, 90000, 135000], ncc).astype(float)
    pd.DataFrame({
        "SK_ID_PREV": prev_ids[cc_prev], "SK_ID_CURR": prev_curr[cc_prev],
        "MONTHS_BALANCE": -rng.integers(1, 96, ncc),
        "AMT_BALANCE": limit * rng.uniform(0, 1, ncc),
        "AMT_CREDIT_LIMIT_ACTUAL": limit,
        "AMT_DRAWINGS_CURRENT": rng.exponential(5000, ncc),
        "CNT_DRAWINGS_CURRENT": rng.poisson(1, ncc),
        "SK_DPD": rng.choice([0] * 50 + [10], ncc),
        "NAME_CONTRACT_STATUS": rng.choice(["Active", "Completed"], ncc, p=[.96, .04]),
    }).to_csv(out / "credit_card_balance.csv", index=False)
    print(f"wrote synthetic Home Credit tables ({n} applicants) to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--n", type=int, default=5000)
    args = ap.parse_args()
    make(args.out, args.n)
