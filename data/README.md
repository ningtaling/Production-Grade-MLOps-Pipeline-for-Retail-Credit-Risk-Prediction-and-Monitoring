# Data — Home Credit Default Risk (Kaggle)

Raw and processed data are **not committed to Git** (the raw tables are about 2.5 GB and the processed CSVs are over 1 GB; GitHub rejects files over 100 MB).
Every member regenerates them with the same script and seed, so everyone gets identical splits.

## 1. Download the raw data

Accept the competition rules once at <https://www.kaggle.com/competitions/home-credit-default-risk/rules>, then:

```bash
pip install kaggle                     # needs ~/.kaggle/kaggle.json (Kaggle > Settings > API > Create New Token)
kaggle competitions download -c home-credit-default-risk -p data/raw
unzip data/raw/home-credit-default-risk.zip -d data/raw
```

Or download the zip from the competition's Data tab and unzip it into `data/raw/`.

Expected files in `data/raw/`:

| File | Rows (approx.) | Grain | Join key |
|---|---|---|---|
| `application_train.csv` | 307 K | one loan application, has `TARGET` | `SK_ID_CURR` |
| `bureau.csv` | 1.7 M | credit at another institution | `SK_ID_CURR`, `SK_ID_BUREAU` |
| `bureau_balance.csv` | 27 M | monthly status of a bureau credit | `SK_ID_BUREAU` |
| `previous_application.csv` | 1.7 M | earlier Home Credit application | `SK_ID_CURR`, `SK_ID_PREV` |
| `POS_CASH_balance.csv` | 10 M | monthly POS / cash loan snapshot | `SK_ID_PREV` |
| `installments_payments.csv` | 13.6 M | one installment payment | `SK_ID_PREV` |
| `credit_card_balance.csv` | 3.8 M | monthly credit card snapshot | `SK_ID_PREV` |

`application_test.csv` (no labels) is not used. Our test set is a held-out 20% of `application_train.csv`.

## 2. Build the processed data

```bash
python src/preprocessing.py                 # full run, takes a few minutes and about 8–12 GB RAM
python src/preprocessing.py --nrows 50000   # quick dev run
python src/preprocessing.py --parquet       # also write smaller, faster .parquet copies
```

Outputs in `data/processed/`:

| File | Content | Used by |
|---|---|---|
| `train.csv` | 80% stratified split: `SK_ID_CURR`, `TARGET`, engineered features (not imputed or encoded) | model training, monitoring (reference data) |
| `test.csv` | 20% stratified split, same columns | model inference (holdout scoring), monitoring (drift test) |
| `preprocessor.joblib` | sklearn `ColumnTransformer` (impute, scale, one-hot) **fitted on train only** | model training / inference |
| `feature_metadata.json` | numeric and categorical feature lists, dropped columns, split summary | everyone |

Split: `train_test_split(test_size=0.2, stratify=TARGET, random_state=42)`.

## 3. Using it (training / inference / monitoring)

```python
import joblib
from sklearn.pipeline import Pipeline
from src.preprocessing import load_splits

X_train, y_train, X_test, y_test = load_splits()           # reads data/processed/
pre = joblib.load("data/processed/preprocessor.joblib")    # already fitted on train

X_train_enc = pre.transform(X_train)   # the preprocessor selects its own columns; extra columns are ignored
X_test_enc = pre.transform(X_test)
```

To tune the preprocessing together with the model (e.g. inside cross-validation), build a fresh, unfitted copy and put it in a Pipeline:

```python
import json
from src.preprocessing import build_preprocessor

meta = json.load(open("data/processed/feature_metadata.json"))
pipe = Pipeline([("pre", build_preprocessor(meta["numeric_features"], meta["categorical_features"])),
                 ("model", your_model)])
```

## 4. Smoke test without the Kaggle data

```bash
python tests/make_synthetic_data.py --out data/synthetic --n 5000
python src/preprocessing.py --raw-dir data/synthetic --out-dir data/synthetic_processed
```

The synthetic tables share the real file names and key columns, but the values are random. Use them only to check that the code runs.
