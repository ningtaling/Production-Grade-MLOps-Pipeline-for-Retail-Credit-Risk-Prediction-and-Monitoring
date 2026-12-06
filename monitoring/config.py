"""
Shared settings for the monitoring stage (Rita): paths, monitored columns and alert thresholds.

Everything that decides "is this an alert?" lives here, so the thresholds are easy to find,
explain in the presentation and tune in one place.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------- #
# Paths (data and reports are not in Git; see monitoring/README.md)
# --------------------------------------------------------------------------- #
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MONITORING_DATA_DIR = PROJECT_ROOT / "data" / "monitoring"      # reference + drifted test sets
INFERENCE_DIR = PROJECT_ROOT / "reports" / "inference"          # API scores from deployment/inference.py
REPORTS_DIR = PROJECT_ROOT / "reports" / "monitoring"           # Evidently HTML, summaries, alerts
WORKSPACE_DIR = PROJECT_ROOT / "monitoring" / "workspace"        # Evidently UI workspace (not in Git)

TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
FEATURE_METADATA = PROCESSED_DIR / "feature_metadata.json"
REFERENCE_CSV = MONITORING_DATA_DIR / "reference.csv"
BASELINE_METRICS = INFERENCE_DIR / "original_metrics.json"
BASELINE_PREDICTIONS = INFERENCE_DIR / "original_predictions.csv"

ID_COL = "SK_ID_CURR"
TARGET = "TARGET"
SCORE = "score"            # probability of default returned by the deployed API

# --------------------------------------------------------------------------- #
# Columns to monitor
# --------------------------------------------------------------------------- #
# The model uses 597 features. Running drift tests on all of them makes the dashboard
# unreadable and almost guarantees false alarms, so we monitor the features that matter:
# the top features of the XGBoost champion (models/xgb_feature_importance.csv, gain;
# one-hot columns mapped back to their raw categorical column) plus the raw inputs and
# engineered ratios used in the drift scenarios.
MONITORED_NUMERIC = [
    # top XGBoost features
    "EXT_SOURCE_MEAN", "EXT_SOURCE_MAX", "EXT_SOURCE_MIN",
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "BURO_DEBT_CREDIT_RATIO_MAX", "BURO_DEBT_CREDIT_RATIO_MEAN",
    "CC_CNT_DRAWINGS_ATM_CURRENT_MEAN", "GOODS_CREDIT_RATIO",
    "PREV_NAME_CONTRACT_STATUS_REFUSED_MEAN", "PREV_APPROVED_AMT_DOWN_PAYMENT_SUM",
    "INSTAL_LATE_FLAG_MEAN", "CC_UTILIZATION_MEAN",
    # applicant profile, raw amounts and engineered ratios
    "DAYS_BIRTH", "AGE_YEARS", "DAYS_EMPLOYED",
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "PAYMENT_RATE", "INCOME_PER_PERSON",
]
MONITORED_CATEGORICAL = ["NAME_EDUCATION_TYPE", "CODE_GENDER", "NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE"]
MONITORED_COLUMNS = MONITORED_NUMERIC + MONITORED_CATEGORICAL

# Business rules: values outside these ranges are impossible, whatever the reference says.
DOMAIN_RULES = {
    "EXT_SOURCE_1": (0.0, 1.0), "EXT_SOURCE_2": (0.0, 1.0), "EXT_SOURCE_3": (0.0, 1.0),
    "EXT_SOURCE_MEAN": (0.0, 1.0), "EXT_SOURCE_MAX": (0.0, 1.0), "EXT_SOURCE_MIN": (0.0, 1.0),
    "DAYS_BIRTH": (-36500.0, 0.0),        # days relative to the application: always negative
    "AGE_YEARS": (18.0, 100.0),
    "DAYS_EMPLOYED": (-36500.0, 0.0),     # the 365243 placeholder was turned into NaN upstream
    "AMT_INCOME_TOTAL": (0.0, None), "AMT_CREDIT": (0.0, None),
    "AMT_ANNUITY": (0.0, None), "AMT_GOODS_PRICE": (0.0, None),
}

# --------------------------------------------------------------------------- #
# Alert thresholds
# --------------------------------------------------------------------------- #
THRESHOLDS = {
    # Evidently per-column drift test (Wasserstein distance for numeric, Jensen-Shannon
    # for categorical, both 0.1 by default for > 1000 rows)
    "drift_column_threshold": 0.1,
    # dataset drift: alert when this share of the monitored columns has drifted
    "drifted_share": 0.30,
    # prediction drift: Population Stability Index of the score vs the reference
    # (industry convention in credit risk: < 0.1 stable, 0.1-0.25 moderate, > 0.25 major shift)
    "score_psi_warning": 0.10,
    "score_psi_critical": 0.25,
    # data quality
    "out_of_range_share": 0.01,           # > 1% of rows outside the reference / domain range
    "missing_share_increase": 0.10,        # missing rate up by more than 10 percentage points
    # model performance vs the clean-test baseline (needs labels)
    "roc_auc_drop": 0.02,
    "ks_drop": 0.03,
    "brier_increase_rel": 0.10,           # Brier score more than 10% worse
    "mean_pd_shift_rel": 0.25,            # average predicted PD moves by more than 25%
}

# Decision threshold of the API (DECISION_THRESHOLD, default 0.5). With an 8% default rate
# almost nobody is above 0.5, so the monitoring uses probabilities, not 0/1 labels.
API_DECISION_THRESHOLD = 0.5
