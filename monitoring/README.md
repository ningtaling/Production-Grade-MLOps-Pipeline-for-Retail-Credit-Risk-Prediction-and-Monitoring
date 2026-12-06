# Production Monitoring & Drift Simulation (Rita)

Assignment stages **4** (monitoring framework + baseline validation) and **5** (stress test / drift
simulation and verification), team task split **#6, #8, #9**.

```
 data/processed/train.csv ──sample──► build_reference.py ──► /predict_batch ──► reference.csv
                                                                                  (what "normal" looks like)
 data/processed/test.csv ─────────────────────────────────┐
        │                                                  ▼
        └──► drift_test.py ──► data/monitoring/<scenario>_test.csv
                                                           │
                                     deployment/inference.py (Mike's client, real Docker API)
                                                           │  scores + ROC-AUC / KS / Brier
                                                           ▼
                         monitoring.py  ── schema · data quality · Evidently data drift ·
                                           prediction drift (PSI) · performance vs baseline
                                                           │
                         reports/monitoring/<run>/  data_drift.html, performance.html,
                                                    summary.json, alerts.json
                         reports/monitoring/index.html + comparison.md  (all runs, one table)
                                                           │
                         simulate_stream.py ──► Evidently UI workspace (dashboard over time)
                                               + stream/timeline.png + alerts.jsonl
```

| File | What it does |
|---|---|
| `config.py` | Monitored columns, business rules and **all alert thresholds** in one place |
| `build_reference.py` | Samples 50k training rows, scores them through the API → `data/monitoring/reference.csv` |
| `drift_test.py` | Builds 5 corrupted copies of the test set (below) + `changed_test.csv` |
| `monitoring.py` | Runs all checks on one batch, writes Evidently HTML reports, `summary.json`, `alerts.json`, the cross-run `index.html` / `comparison.md`; `--fail-on-alert` exits 1 on a critical alert |
| `simulate_stream.py` | Replays the test set as 10 daily batches (clean → drifted) into an Evidently workspace with a dashboard |
| `run_all.sh` | The whole stage end to end against the running API |
| `requirements.txt` | Monitoring environment (Evidently 0.7.23 needs pandas 2.x) |
| `../tests/test_monitoring.py` | 14 tests: scenarios, PSI, schema / range checks, alert rules, end-to-end run |

## How to run

```bash
# 0. monitoring environment (separate from the API image: Evidently does not support pandas 3 yet)
python -m venv .venv-monitoring && source .venv-monitoring/bin/activate
pip install -r monitoring/requirements.txt

# 1. data + model files (not in Git): team Drive / local `mlops/` folder
#    data/processed/train.csv, test.csv, feature_metadata.json   deployment/model/ (see deployment/README.md)

# 2. start the prediction API (deployment/README.md)
docker build -f deployment/Dockerfile -t credit-risk-api . && docker run --rm -p 8000:8000 credit-risk-api

# 3. everything (about 6 minutes)
bash monitoring/run_all.sh

# 4. look at the results
open reports/monitoring/index.html                               # all runs, status, alerts, links to reports
evidently ui --workspace monitoring/workspace --port 8001         # dashboard over time -> http://localhost:8001
pytest tests/test_monitoring.py -q
```

Step by step instead of `run_all.sh`:

```bash
python monitoring/build_reference.py                                             # reference profile
python deployment/inference.py --tag original && python monitoring/monitoring.py --tag original   # baseline (4b)
python monitoring/drift_test.py                                                  # corrupted test sets
python deployment/inference.py --input data/monitoring/economic_shock_test.csv --tag economic_shock
python monitoring/monitoring.py --tag economic_shock
python monitoring/monitoring.py --tag schema_change --probe-api                  # API must answer 422
python monitoring/simulate_stream.py --phases original:4,economic_shock:3,ext_source_shuffle:3
```

## Design decisions

- **Reference = training data, performance baseline = clean test set.** Data drift is measured
  against what the model learned from (50k-row sample of `train.csv`, scored by the API). Model
  performance is compared with the clean test set through the API (step 4b, ROC-AUC 0.7939),
  because in-sample training scores are optimistic.
- **29 monitored columns, not 597.** The top XGBoost features (`EXT_SOURCE_*`, bureau debt ratio,
  education, gender, ...) plus the raw amounts and engineered ratios used in the scenarios.
  Testing all 597 makes the dashboard unreadable and creates false alarms.
- **Five independent signals**, because no single one catches every failure (see results):
  schema, data quality (business rules + reference range), feature drift (Evidently:
  Wasserstein distance for numeric, Jensen-Shannon for categorical, threshold 0.1), prediction
  drift (PSI of the score: 0.1 warning / 0.25 critical, credit-risk convention, plus Evidently's
  drift test on the score) and performance (ROC-AUC drop > 0.02 is critical).
- **Probabilities, not labels.** The API labels `probability >= 0.5` as default, but with an 8%
  default rate only 0.8% of test applicants pass 0.5, so all checks use the predicted PD.

## Drift scenarios (`drift_test.py`)

| Scenario | What changes | Failure it simulates |
|---|---|---|
| `economic_shock` (= `changed_test.csv`) | `AMT_INCOME_TOTAL` × 0.3, `AMT_CREDIT` × 2, dependent ratios recomputed with the `src/preprocessing.py` formulas | covariate drift (recession) |
| `ext_source_shuffle` | `EXT_SOURCE_*` block shuffled between applicants | concept drift: bureau feed joined on the wrong key |
| `out_of_bounds` | 20% of rows: `EXT_SOURCE_2` in [1.5, 5], positive `DAYS_BIRTH`, negative income | corrupted / out-of-range inputs |
| `column_swap` | `AMT_INCOME_TOTAL` ↔ `AMT_CREDIT` | upstream ETL column-mapping bug |
| `schema_change` | `EXT_SOURCE_3` dropped, `AMT_CREDIT` renamed | broken data contract |

`TARGET` is never modified, so performance can still be measured.

## Results (full test set, 61,502 rows, through the deployed API)

| Run | Status | Schema | API | Drifted cols | Score PSI | Mean PD | ROC-AUC | KS | Brier |
|---|---|---|---|---|---|---|---|---|---|
| **original** (baseline 4b) | **OK** | ok | 200 | 0/29 | 0.0002 | 0.0800 | **0.7939** | 0.4488 | 0.0651 |
| economic_shock | WARNING | ok | 200 | 7/29 | 0.049 | 0.0916 | 0.7810 | 0.4292 | 0.0663 |
| ext_source_shuffle | **CRITICAL** | ok | 200 | 0/29 | 0.038 | 0.0734 | **0.7061** | 0.3007 | 0.0708 |
| out_of_bounds | **CRITICAL** | ok | 200 | 3/29 | 0.0006 | 0.0781 | 0.7931 | 0.4499 | 0.0652 |
| column_swap | WARNING | ok | 200 | 2/29 | 0.0002 | 0.0804 | 0.7939 | 0.4487 | 0.0651 |
| schema_change | **CRITICAL** | 2 missing | **422** | – | – | – | – | – | – |

Reference: 49,950 training rows, mean score 0.0808. Full numbers: `reports/monitoring/*/summary.json`,
alerts: `*/alerts.json`, table: `reports/monitoring/comparison.md`.

What the monitoring caught, and how:

- **Clean test set: no alert.** 0/29 columns drift, PSI 0.0002, ROC-AUC equals the offline 0.7939,
  so the baseline is validated and the thresholds do not fire on normal data.
- **economic_shock**: 7 columns drift (amounts and every ratio built from them), 5 columns have
  1–38% of rows outside the training range, Evidently flags the score distribution (mean PD
  0.080 → 0.092). ROC-AUC only falls 0.013: income ranks ~333rd of 686 features in the model, so
  ranking survives but the PD level moves. A WARNING, not a CRITICAL, because 24% < 30% of
  columns drifted; we report the real result instead of tuning thresholds to it.
- **ext_source_shuffle**: every feature keeps its distribution, so **feature drift is blind**
  (0/29). Only the performance check catches it: ROC-AUC 0.794 → 0.706. This is why monitoring
  needs labels (or proxies) and not only input drift.
- **out_of_bounds**: the model **silently scores impossible values** (ROC-AUC still 0.793, PSI
  0.0006). Only the business-rule checks raise CRITICAL (20% of rows violate them).
- **column_swap**: performance unchanged (the model barely uses the raw amounts), but drift on the
  two swapped columns flags the bug.
- **schema_change**: the schema check fails and the deployed API refuses the batch with HTTP 422
  (missing `AMT_CREDIT`, `EXT_SOURCE_3`): nothing wrong gets scored.

Streaming simulation (`simulate_stream.py`, 10 batches of ~6,150 rows):

![timeline](../reports/monitoring/figures/stream_timeline.png)

Days 1–4 clean, 5–7 economic shock (24% drifted columns from day 5), 8–10 shuffled bureau scores
(ROC-AUC 0.68–0.71, CRITICAL every day). Day 1 has one false WARNING on
`BURO_DEBT_CREDIT_RATIO_*`, a heavy-tailed column that is noisy on small batches.

Evidently UI dashboard (`evidently ui --workspace monitoring/workspace`):

![Evidently dashboard](../reports/monitoring/figures/evidently_ui_dashboard.png)

Evidently data-drift report for `economic_shock` (`reports/monitoring/economic_shock/data_drift.html`):

![drift report](../reports/monitoring/figures/economic_shock_data_drift.png)

The Evidently HTML reports are ~5 MB each, so they are not committed; `run_all.sh` regenerates
them and `index.html` links to them.

## Video demo #9 (suggested script)

1. `docker run` the API, show `/health`.
2. `python deployment/inference.py --tag original` + `python monitoring/monitoring.py --tag original` → STATUS OK.
3. `python monitoring/drift_test.py`, then the same two commands with `--tag out_of_bounds` and
   `--tag ext_source_shuffle` → CRITICAL alerts in the terminal.
4. `python monitoring/monitoring.py --tag schema_change --probe-api` → API answers 422.
5. Open `reports/monitoring/index.html`, one Evidently report, and the Evidently UI dashboard.

## Limitations and future work

- Batch monitoring run by hand or a scheduler (`--fail-on-alert` gives a non-zero exit code for
  cron / CI); no live request logging inside the API yet. Next step: log every request from
  `/predict_batch` and run `monitoring.py` on a schedule, or export metrics to Prometheus/Grafana.
- Labels are available immediately here; in real lending defaults are known months later, so
  prediction drift and data quality would be the early warning and performance a lagging check.
- Alerts are written to files and the console; a real setup would send them to Slack / e-mail.
- Thresholds (`config.py`) are reasoned defaults, not tuned on historical incidents; heavy-tailed
  columns can raise false warnings on small batches.
