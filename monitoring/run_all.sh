#!/usr/bin/env bash
# End-to-end monitoring stage (assignment steps 4 + 5) against the RUNNING prediction API.
#
#   1. reference profile from the training data, scored by the API
#   2. baseline validation: clean test set through the API + monitoring (expect: no drift alerts)
#   3. drifted test sets, each sent through the API and monitored (expect: alerts)
#   4. streaming simulation + Evidently UI workspace
#
# Prerequisites: the API is up (see deployment/README.md), data/processed/{train,test}.csv and
# feature_metadata.json exist, and `pip install -r monitoring/requirements.txt` was run.
#
#   bash monitoring/run_all.sh                    # API on http://localhost:8000
#   API_URL=http://localhost:9000 bash monitoring/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

API_URL="${API_URL:-http://localhost:8000}"
PY="${PYTHON:-python}"
SCENARIOS="economic_shock ext_source_shuffle out_of_bounds column_swap"

echo "== 1/4 reference profile (training sample scored by the API)"
[ -f data/monitoring/reference.csv ] || $PY monitoring/build_reference.py --url "$API_URL"

echo "== 2/4 baseline validation: clean test set"
$PY deployment/inference.py --url "$API_URL" --tag original
$PY monitoring/monitoring.py --tag original

echo "== 3/4 drift simulation"
$PY monitoring/drift_test.py
for s in $SCENARIOS; do
  $PY deployment/inference.py --url "$API_URL" --input "data/monitoring/${s}_test.csv" --tag "$s"
  $PY monitoring/monitoring.py --tag "$s"
done
# schema break: the API must refuse it, so there is nothing to score -> probe the API instead
$PY monitoring/monitoring.py --tag schema_change --probe-api --url "$API_URL"

echo "== 4/4 streaming simulation + Evidently workspace"
$PY monitoring/simulate_stream.py

echo
echo "done. Open reports/monitoring/index.html, or the Evidently UI:"
echo "    evidently ui --workspace monitoring/workspace --port 8001   ->  http://localhost:8001"
