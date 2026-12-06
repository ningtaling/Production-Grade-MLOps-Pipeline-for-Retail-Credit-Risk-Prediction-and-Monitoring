"""
Continuous-monitoring simulation: replay the test set as daily production batches.

The test set is split into N disjoint batches ("days"). The first days are clean, later days come
from a drifted scenario, e.g. ``original:5,economic_shock:5`` = 5 clean days then 5 drifted days.
Every batch goes through the same checks as monitoring.py, and:

* each Evidently snapshot is stored in a local Evidently workspace with a dashboard
  (drift share, score drift, ROC-AUC over time)  ->  ``evidently ui --workspace monitoring/workspace``
* reports/monitoring/stream/timeline.csv + timeline.png show the day the alerts start firing
* reports/monitoring/stream/alerts.jsonl is the alert log (one JSON line per alert)

Prerequisites: data/monitoring/reference.csv (build_reference.py), the scenario CSVs
(drift_test.py) and the API scores for each phase (deployment/inference.py --tag <scenario>).

Usage
-----
    python monitoring/simulate_stream.py
    python monitoring/simulate_stream.py --phases original:4,economic_shock:3,ext_source_shuffle:3
    python monitoring/simulate_stream.py --no-workspace          # only timeline.csv / .png
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from monitoring import run_monitoring  # noqa: E402


def parse_phases(text: str) -> list[str]:
    days = []
    for part in text.split(","):
        name, n = part.split(":")
        days += [name.strip()] * int(n)
    return days


def load_phase(name: str):
    feats = C.TEST_CSV if name == "original" else C.MONITORING_DATA_DIR / f"{name}_test.csv"
    preds = C.INFERENCE_DIR / f"{name}_predictions.csv"
    if not preds.exists():
        sys.exit(f"missing {preds}: run `python deployment/inference.py "
                 f"--input {feats} --tag {name}` first")
    return pd.read_csv(feats, low_memory=False), pd.read_csv(preds)


def setup_workspace(path: Path, project_name: str):
    """Local Evidently workspace + a project dashboard (recreated on every run)."""
    from evidently.sdk.models import PanelMetric
    from evidently.sdk.panels import counter_panel, line_plot_panel, text_panel
    from evidently.ui.workspace import Workspace

    ws = Workspace.create(str(path))
    for p in ws.search_project(project_name):
        ws.delete_project(p.id)
    project = ws.create_project(project_name, description="Home Credit default model: daily batches through the API")
    d = project.dashboard
    d.add_panel(text_panel(title="Credit risk model monitoring (simulated daily batches)"))
    d.add_panel(counter_panel(title="Rows scored", size="half", aggregation="sum",
                              values=[PanelMetric(legend="rows", metric="evidently:metric_v2:RowCount")]))
    d.add_panel(counter_panel(title="Share of drifted monitored columns (last batch)", size="half",
                              values=[PanelMetric(legend="share", metric="evidently:metric_v2:DriftedColumnsCount",
                                                  metric_labels={"value_type": "share"})]))
    d.add_panel(line_plot_panel(title="Share of drifted columns per day", size="half",
                                values=[PanelMetric(legend="drifted share",
                                                    metric="evidently:metric_v2:DriftedColumnsCount",
                                                    metric_labels={"value_type": "share"})]))
    d.add_panel(line_plot_panel(title="ROC-AUC per day", size="half",
                                values=[PanelMetric(legend="ROC-AUC", metric="evidently:metric_v2:RocAuc")]))
    d.add_panel(line_plot_panel(title="Drift distance per column (Wasserstein, alert > 0.1)",
                                values=[PanelMetric(legend=c, metric="evidently:metric_v2:ValueDrift",
                                                    metric_labels={"column": c})
                                        for c in (C.SCORE, "AMT_INCOME_TOTAL", "AMT_CREDIT",
                                                  "CREDIT_INCOME_RATIO", "EXT_SOURCE_2", "EXT_SOURCE_MEAN")]))
    project.save()
    return ws, project


def plot_timeline(tl: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = C.THRESHOLDS
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    panels = [("share_drifted", "Share of drifted columns", T["drifted_share"]),
              ("score_psi", "Score PSI", T["score_psi_warning"]),
              ("roc_auc", "ROC-AUC", tl["roc_auc"].iloc[0] - T["roc_auc_drop"])]
    color = {"OK": "#1a7f37", "WARNING": "#d4a72c", "CRITICAL": "#cf222e"}
    for ax, (col, title, thr) in zip(axes, panels):
        ax.plot(tl["day"], tl[col], color="#0969da", marker="o", zorder=2)
        ax.scatter(tl["day"], tl[col], c=[color[s] for s in tl["status"]], s=70, zorder=3)
        ax.axhline(thr, color="#cf222e", ls="--", lw=1, label=f"alert threshold {thr:.3g}")
        ax.set_title(title, loc="left", fontsize=11)
        ax.legend(loc="best", fontsize=8, frameon=False)
        ax.grid(alpha=0.3)
    first = tl.index[tl["phase"] != "original"]
    if len(first):
        for ax in axes:
            ax.axvline(tl.loc[first[0], "day"] - 0.5, color="grey", lw=1)
        axes[0].annotate("drift injected", (tl.loc[first[0], "day"] - 0.45, axes[0].get_ylim()[1] * 0.9),
                         fontsize=9, color="grey")
    axes[-1].set_xlabel("day (batch)  -  dot colour = monitoring status (green OK, yellow WARNING, red CRITICAL)")
    axes[-1].set_xticks(tl["day"])
    fig.suptitle("Simulated production stream: " + " -> ".join(dict.fromkeys(tl["phase"])), fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phases", default="original:4,economic_shock:3,ext_source_shuffle:3",
                    help="comma list of scenario:days (scenario 'original' = clean test data)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=C.REPORTS_DIR / "stream")
    ap.add_argument("--workspace", type=Path, default=C.WORKSPACE_DIR)
    ap.add_argument("--project", default="credit-risk-monitoring")
    ap.add_argument("--no-workspace", action="store_true")
    args = ap.parse_args()

    days = parse_phases(args.phases)
    meta = json.loads(C.FEATURE_METADATA.read_text())
    reference = pd.read_csv(C.REFERENCE_CSV)
    baseline = json.loads(C.BASELINE_METRICS.read_text())["metrics"] if C.BASELINE_METRICS.exists() else None
    phases = {name: load_phase(name) for name in dict.fromkeys(days)}

    ids = phases[days[0]][1][C.ID_COL].to_numpy()
    rng = np.random.default_rng(args.seed)
    batches = np.array_split(rng.permutation(ids), len(days))

    ws = project = None
    if not args.no_workspace:
        ws, project = setup_workspace(args.workspace, args.project)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    alert_log = (args.out_dir / "alerts.jsonl").open("w")
    start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=len(days))
    rows = []
    for i, (phase, batch_ids) in enumerate(zip(days, batches), 1):
        feats, preds = phases[phase]
        keep = set(batch_ids)
        cur = feats[feats[C.ID_COL].isin(keep)]
        pr = preds[preds[C.ID_COL].isin(keep)]
        ts = start + timedelta(days=i)
        s, alerts, snaps = run_monitoring(cur, pr, reference, meta, baseline, None, tag=f"day{i:02d}",
                                          out_dir=None, make_html=False, timestamp=ts)
        if project is not None:
            for snap in snaps.values():
                ws.add_run(project.id, snap)
        for a in alerts:
            alert_log.write(json.dumps({"day": i, "date": ts.date().isoformat(), "phase": phase, **a}) + "\n")
        rows.append({"day": i, "date": ts.date().isoformat(), "phase": phase, "n_rows": len(cur),
                     "status": s["status"], "n_critical": s["n_alerts"]["critical"],
                     "n_warning": s["n_alerts"]["warning"], "share_drifted": s["data_drift"]["share_drifted"],
                     "drifted_columns": ";".join(s["data_drift"]["drifted_columns"]),
                     "score_psi": s["prediction_drift"]["score_psi"],
                     "mean_pd": s["performance"]["mean_pred"], "roc_auc": s["performance"]["roc_auc"],
                     "ks": s["performance"]["ks"], "brier": s["performance"]["brier"]})
        r = rows[-1]
        print(f"day {i:2d} [{phase:18s}] {r['status']:8s} drifted {r['share_drifted']:.0%}  "
              f"PSI {r['score_psi']:.3f}  AUC {r['roc_auc']:.4f}  "
              + (" | ".join(a["message"][:60] for a in alerts if a["severity"] == "critical")[:150]))
    alert_log.close()

    tl = pd.DataFrame(rows)
    tl.to_csv(args.out_dir / "timeline.csv", index=False)
    plot_timeline(tl, args.out_dir / "timeline.png")
    print(f"\nwrote {args.out_dir / 'timeline.csv'}, timeline.png, alerts.jsonl")
    if project is not None:
        print(f"Evidently dashboard: evidently ui --workspace {args.workspace}  ->  http://localhost:8000"
              " (use --port 8001 if the API is already on 8000)")


if __name__ == "__main__":
    main()
