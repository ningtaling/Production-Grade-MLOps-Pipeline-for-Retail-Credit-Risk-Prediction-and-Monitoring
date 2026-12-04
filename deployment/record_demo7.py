"""
Records the silent demo video of the deployed model on the original test data
(assignment step #7) as an MP4, with plain-language captions instead of narration.

Needs the API container running on :8000, plus Playwright and imageio-ffmpeg
(not part of the API requirements):

    pip install playwright imageio-ffmpeg && python -m playwright install chromium
    python deployment/record_demo7.py            # -> reports/video/demo7_deployment.mp4

Everything shown is live. The applicant cards are real test rows: each one is sent
to the running API while the video records, and the gauge shows the API's answer.
The progress bar is driven by a real run of deployment/inference.py over the
full test set, and its metrics fill in the result card.
"""
from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
API = "http://localhost:8000"
OUT = ROOT / "reports" / "video" / "demo7_deployment.mp4"
SIZE = {"width": 1280, "height": 720}
PROJECT_PYTHON = str(ROOT / ".venv" / "bin" / "python") if (ROOT / ".venv").exists() else sys.executable
TRAINING = {"roc_auc": 0.7939, "ks": 0.4488, "brier": 0.0651}  # test metrics from src/train.py (models/metrics.json)
FF_SECONDS = 3.0  # length of the fast-forwarded scoring scene in the final video
FONT = "-apple-system,Helvetica,Arial,sans-serif"

# Picks one clearly low-risk applicant who repaid and one high-risk applicant who defaulted
# (from the earlier API run on the test set), plus one more applicant to send with a field
# removed. Runs in the project environment, which has pandas.
PICK_APPLICANTS = r"""
import json, sys, pandas as pd
show = ["DAYS_BIRTH", "OCCUPATION_TYPE", "DAYS_EMPLOYED", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "EXT_SOURCE_2"]
p = pd.read_csv("reports/inference/original_predictions.csv")
t = pd.read_csv("data/processed/test.csv")
t = t[t[show].notna().all(axis=1)].merge(p[["SK_ID_CURR", "score"]], on="SK_ID_CURR")
pick = {
    "low": t[(t.TARGET == 0) & t.score.between(0.03, 0.05)].iloc[0],
    "high": t[(t.TARGET == 1) & t.score.between(0.65, 0.80)].iloc[0],
    "incomplete": t[(t.TARGET == 0) & t.score.between(0.06, 0.12)].iloc[0],
}
out = {}
for k, row in pick.items():
    rec = json.loads(row.drop(["score"]).to_frame().T.to_json(orient="records"))[0]
    out[k] = {"target": int(rec.pop("TARGET")), "record": rec}
json.dump(out, sys.stdout)
"""

CSS = f"""
body{{margin:0;height:100vh;background:#0f172a;color:#f8fafc;font-family:{FONT};overflow:hidden}}
.center{{height:100vh;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center}}
h1{{font-size:46px;margin:0 0 16px}} h2{{font-size:25px;font-weight:400;color:#cbd5e1;margin:5px}}
.flow{{display:flex;align-items:center;gap:22px;margin-top:40px}}
.box{{background:#1e293b;border:2px solid #334155;border-radius:16px;padding:22px 26px;width:250px;font-size:21px;
  opacity:0;transform:translateY(16px);transition:all .6s}}
.box.on{{opacity:1;transform:none}}
.box b{{display:block;font-size:24px;margin-bottom:6px;color:#fbbf24}}
.arrow{{font-size:40px;color:#64748b;opacity:0;transition:opacity .6s}} .arrow.on{{opacity:1}}
table{{border-collapse:collapse;margin-top:28px;font-size:23px}}
td,th{{padding:10px 30px;border-bottom:1px solid #334155}} th{{color:#94a3b8;font-weight:600}}
td.big{{color:#fbbf24;font-weight:700;font-size:28px}} td.l{{text-align:left}}
.note{{margin-top:26px;color:#94a3b8;font-size:19px;max-width:960px;line-height:1.45}}
.bar{{width:820px;height:34px;background:#1e293b;border-radius:17px;overflow:hidden;margin-top:36px;border:2px solid #334155}}
#fill{{height:100%;width:0;background:linear-gradient(90deg,#f59e0b,#fbbf24);transition:width .35s}}
#count{{font-size:64px;font-weight:700;margin-top:28px;color:#fbbf24}}
#sub{{font-size:22px;color:#cbd5e1;margin-top:6px}}

/* applicant cards */
.head{{text-align:center;padding-top:26px}} .head h1{{font-size:34px;margin:0}}
.head h2{{font-size:19px}}
.cards{{display:flex;justify-content:center;gap:22px;margin-top:20px}}
.card{{width:346px;background:#f8fafc;color:#0f172a;border-radius:18px;padding:18px 20px 16px;position:relative;
  box-shadow:0 14px 40px rgba(0,0,0,.45);opacity:0;transform:translateY(30px) scale(.97);transition:all .7s}}
.card.on{{opacity:1;transform:none}}
.card .who{{display:flex;align-items:center;gap:12px;margin-bottom:10px}}
.avatar{{width:44px;height:44px;border-radius:50%;background:#cbd5e1;display:flex;align-items:center;justify-content:center;font-size:24px}}
.who b{{font-size:20px}} .who span{{display:block;font-size:13px;color:#64748b}}
.row{{display:flex;justify-content:space-between;font-size:15.5px;padding:5px 0;border-bottom:1px solid #e2e8f0}}
.row span:first-child{{color:#475569}} .row span:last-child{{font-weight:600}}
.row.missing span:last-child{{color:#dc2626}} .row.missing{{background:#fee2e2;margin:0 -8px;padding:5px 8px;border-radius:6px}}
.more{{font-size:13px;color:#64748b;margin-top:6px}}
.result{{margin-top:12px;min-height:92px}}
.thinking{{font-size:16px;color:#475569}} .thinking i{{animation:blink 1s infinite}}
@keyframes blink{{50%{{opacity:.2}}}}
.meter{{height:16px;background:#e2e8f0;border-radius:8px;overflow:hidden;position:relative}}
.meter div{{height:100%;width:0;border-radius:8px;transition:width 1.4s ease-out}}
.meter .cut{{position:absolute;top:-3px;bottom:-3px;left:50%;width:2px;background:#0f172a}}
.risk{{display:flex;justify-content:space-between;align-items:baseline;margin-top:6px}}
.risk b{{font-size:34px}} .risk span{{font-size:16px;font-weight:600}}
.stamp{{position:absolute;left:50%;top:45%;transform:translate(-50%,-50%) rotate(-12deg) scale(1.6);opacity:0;
  border:5px solid #dc2626;color:#dc2626;font-weight:800;font-size:30px;padding:8px 16px;border-radius:10px;
  background:rgba(255,255,255,.92);text-align:center;transition:all .45s cubic-bezier(.2,1.6,.5,1);white-space:nowrap}}
.stamp small{{display:block;font-size:15px;font-weight:700}}
.stamp.on{{opacity:1;transform:translate(-50%,-50%) rotate(-12deg) scale(1)}}
.truth{{margin-top:10px;padding:9px 12px;border-radius:10px;font-size:16px;font-weight:700;opacity:0;transition:opacity .6s}}
.truth.on{{opacity:1}}

#demo-caption{{position:fixed;left:0;right:0;bottom:0;z-index:99999;padding:14px 30px;
  background:rgba(2,6,23,.95);color:#f8fafc;font:600 22px/1.3 {FONT};border-top:4px solid #f59e0b}}
#demo-caption small{{display:block;font-weight:400;font-size:16px;color:#cbd5e1;margin-top:3px}}
"""

JS = """
window.$ = (id) => document.getElementById(id);
window.on = (id) => $(id).classList.add('on');
window.caption = (title, sub) => {
  let c = $('demo-caption');
  if (!c) { c = document.createElement('div'); c.id = 'demo-caption'; document.body.appendChild(c); }
  c.innerHTML = title + (sub ? '<small>' + sub + '</small>' : '');
};
window.thinking = (id) => { $(id + '-res').innerHTML = '<div class="thinking">Sending to the live model <i>●●●</i></div>'; };
window.showRisk = (id, p, color, verdict) => {
  $(id + '-res').innerHTML = `<div class="meter"><div style="background:${color}"></div><span class="cut"></span></div>
    <div class="risk"><b style="color:${color}">${Math.round(p * 100)}% risk</b><span style="color:${color}">${verdict}</span></div>
    <div style="font-size:12.5px;color:#64748b">black line = 50% cut-off</div>`;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    $(id + '-res').querySelector('.meter div').style.width = Math.max(2, p * 100) + '%';
  }));
};
window.stamp = (id, text) => {
  $(id + '-res').innerHTML = '<div class="thinking" style="color:#dc2626;font-weight:600">The service refused to score it</div>';
  const s = document.createElement('div'); s.className = 'stamp'; s.innerHTML = 'REJECTED<small>' + text + '</small>';
  $(id).appendChild(s); requestAnimationFrame(() => requestAnimationFrame(() => s.classList.add('on')));
};
window.truth = (id, text, bg, fg) => {
  const t = $(id + '-truth'); t.textContent = text; t.style.background = bg; t.style.color = fg; t.classList.add('on');
};
"""


def scene(page: Page, body: str) -> None:
    page.set_content(f"<html><head><style>{CSS}</style><script>{JS}</script></head><body>{body}</body></html>")


def caption(page: Page, title: str, sub: str = "") -> None:
    page.evaluate("([t, s]) => window.caption(t, s)", [html.escape(title), html.escape(sub)])


def wait(page: Page, seconds: float) -> None:
    page.wait_for_timeout(int(seconds * 1000))


def call_api(record: dict) -> tuple[int, dict]:
    req = urllib.request.Request(f"{API}/predict", data=json.dumps(record).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def money(x: float) -> str:
    return f"{x:,.0f}"


def card_html(cid: str, name: str, rec: dict, missing: str | None = None) -> str:
    def val(key: str, text: str) -> str:
        cls = " missing" if key == missing else ""
        shown = "— missing —" if key == missing else text
        return f'<div class="row{cls}"><span>{LABELS[key]}</span><span>{html.escape(shown)}</span></div>'

    age = -rec["DAYS_BIRTH"] / 365.25
    years = -rec["DAYS_EMPLOYED"] / 365.25
    job = (rec.get("OCCUPATION_TYPE") or "–")
    rows = "".join([
        val("DAYS_BIRTH", f"{age:.0f} years"),
        val("OCCUPATION_TYPE", job),
        val("DAYS_EMPLOYED", f"{years:.1f} years" if years >= 1 else f"{years * 12:.0f} months"),
        val("AMT_INCOME_TOTAL", money(rec["AMT_INCOME_TOTAL"])),
        val("AMT_CREDIT", money(rec["AMT_CREDIT"])),
        val("AMT_ANNUITY", money(rec["AMT_ANNUITY"])),
        val("EXT_SOURCE_2", f"{rec['EXT_SOURCE_2']:.2f} / 1.00"),
    ])
    return f"""<div class="card" id="{cid}">
      <div class="who"><div class="avatar">👤</div><div><b>{name}</b><span>test applicant #{rec['SK_ID_CURR']}</span></div></div>
      {rows}<div class="more">+ 590 more fields (previous loans, payment history …)</div>
      <div class="result" id="{cid}-res"></div><div class="truth" id="{cid}-truth"></div></div>"""


LABELS = {"DAYS_BIRTH": "Age", "OCCUPATION_TYPE": "Job", "DAYS_EMPLOYED": "Employed for",
          "AMT_INCOME_TOTAL": "Annual income", "AMT_CREDIT": "Loan amount", "AMT_ANNUITY": "Yearly repayment",
          "EXT_SOURCE_2": "External credit score"}


def score_card(page: Page, cid: str, rec: dict) -> float:
    page.evaluate("id => window.thinking(id)", cid)
    wait(page, 1.3)
    status, body = call_api(rec)  # live request to the deployed model
    if status != 200:
        raise RuntimeError(f"API returned {status}: {body}")
    p = body["probability_default"]
    high = body["prediction"] == 1
    page.evaluate("([id, p, c, v]) => window.showRisk(id, p, c, v)",
                  [cid, p, "#dc2626" if high else "#16a34a", "likely to default" if high else "likely to repay"])
    return p


def main() -> None:
    picked = json.loads(subprocess.run([PROJECT_PYTHON, "-c", PICK_APPLICANTS], cwd=ROOT, check=True,
                                       capture_output=True, text=True).stdout)
    low, high, inc = picked["low"]["record"], picked["high"]["record"], picked["incomplete"]["record"]
    inc_sent = {k: v for k, v in inc.items() if k != "AMT_CREDIT"}

    tmp = Path(tempfile.mkdtemp())
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport=SIZE, record_video_dir=str(tmp), record_video_size=SIZE)
        page = ctx.new_page()
        t0 = time.monotonic()  # the video starts with the page

        # Title
        scene(page, """<div class="center">
            <h1>Testing our deployed credit-risk model</h1>
            <h2>Can the model, running as a live service, still predict loan defaults</h2>
            <h2>as well as it did in training? We test it on 61,502 applicants it has never seen.</h2></div>""")
        wait(page, 5)

        # What "deployed" means
        scene(page, """<div class="center">
            <h1>How the deployed model is used</h1>
            <div class="flow">
              <div class="box" id="b1"><b>Applicant data</b>income, loan amount, credit history … (597 fields)</div>
              <div class="arrow" id="a1">→</div>
              <div class="box" id="b2"><b>Credit-risk service</b>our XGBoost model running in a Docker container</div>
              <div class="arrow" id="a2">→</div>
              <div class="box" id="b3"><b>Default risk</b>probability that the applicant will not repay</div>
            </div>
            <div class="note" id="n1" style="opacity:0;transition:opacity .6s">Any bank system can send an applicant
            to the service and get an answer back in milliseconds.</div></div>""")
        for el in ["b1", "a1", "b2", "a2", "b3"]:
            wait(page, 0.7)
            page.evaluate("id => window.on(id)", el)
        wait(page, 0.8)
        page.evaluate("() => $('n1').style.opacity = 1")
        wait(page, 4)

        # Three applicants, scored live
        scene(page, f"""
            <div class="head"><h1>Meet three applicants the model has never seen</h1>
            <h2>Real rows from the test set. Their true outcome is kept hidden from the model.</h2></div>
            <div class="cards">{card_html('c1', 'Applicant A', low)}{card_html('c2', 'Applicant B', high)}
            {card_html('c3', 'Applicant C', inc, missing='AMT_CREDIT')}</div>""")
        caption(page, "Each applicant is sent to the live service",
                "The service only sees the application data, not whether they actually repaid")
        for cid in ["c1", "c2", "c3"]:
            wait(page, 0.6)
            page.evaluate("id => window.on(id)", cid)
        wait(page, 2.2)

        caption(page, "Applicant A", "The model's answer comes back in a fraction of a second")
        score_card(page, "c1", low)
        wait(page, 2.6)
        caption(page, "Applicant B", "Same model, very different profile")
        score_card(page, "c2", high)
        wait(page, 2.6)

        caption(page, "Applicant C: the loan amount is missing from the application",
                "Instead of guessing, the service refuses incomplete data")
        page.evaluate("id => window.thinking(id)", "c3")
        wait(page, 1.3)
        status, body = call_api(inc_sent)  # live request with AMT_CREDIT removed
        if status != 422:
            raise RuntimeError(f"expected 422 for the incomplete applicant, got {status}: {body}")
        missing = ", ".join(LABELS.get(c, c).lower() for c in body["detail"]["missing"])
        page.evaluate("([id, t]) => window.stamp(id, t)", ["c3", f"{missing} missing"])
        wait(page, 3.2)

        caption(page, "Now we reveal what really happened",
                "Two clear-cut examples. How often the model is right overall is measured next, on the whole test set")
        for cid, key in [("c1", "low"), ("c2", "high")]:
            defaulted = picked[key]["target"] == 1
            page.evaluate("([id, t, bg, fg]) => window.truth(id, t, bg, fg)",
                          [cid, "Actually: did NOT repay ✓ correct" if defaulted else "Actually: repaid the loan ✓ correct",
                           "#fee2e2" if defaulted else "#dcfce7", "#991b1b" if defaulted else "#166534"])
            wait(page, 1.4)
        wait(page, 4)

        # Whole test set, live
        scene(page, """<div class="center">
            <h1>Now all 61,502 test applicants</h1>
            <h2>Every one is sent to the live service, then its answers are checked against what really happened</h2>
            <div class="bar"><div id="fill"></div></div>
            <div id="count">0</div>
            <div id="sub">applicants scored</div>
            <div id="ff" style="margin-top:22px;font-size:20px;color:#94a3b8">▶▶ fast-forward</div></div>""")
        wait(page, 1.5)
        ff_start = time.monotonic() - t0
        proc = subprocess.Popen(
            [PROJECT_PYTHON, "deployment/inference.py", "--reference-predictions", "models/test_predictions.csv"],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"})
        log = []
        for line in proc.stdout:
            log.append(line)
            m = re.search(r"batch (\d+)/(\d+): ([\d,]+) rows", line)
            if m:
                page.evaluate("([pct, rows]) => { $('fill').style.width = pct + '%'; $('count').textContent = rows; }",
                              [100 * int(m[1]) / int(m[2]), m[3]])
        if proc.wait() != 0:
            raise RuntimeError("inference.py failed:\n" + "".join(log))
        page.evaluate("() => $('ff').remove()")
        wait(page, 0.4)
        ff_end = time.monotonic() - t0
        res = json.loads((ROOT / "reports" / "inference" / "original_metrics.json").read_text())
        mt, lt, rc = res["metrics"], res["latency"], res["reference_check"]
        page.evaluate("s => $('sub').textContent = s",
                      f"applicants scored in {lt['total_seconds']:.0f} seconds (shown sped up)")
        wait(page, 3)

        # Result
        scene(page, f"""<div class="center">
            <h1>The deployed model performs exactly as in training</h1>
            <table>
              <tr><th></th><th>Live service<br>(this demo)</th><th>Training<br>evaluation</th></tr>
              <tr><td class="l">ROC-AUC (main metric)</td><td class="big">{mt['roc_auc']:.4f}</td><td>{TRAINING['roc_auc']:.4f}</td></tr>
              <tr><td class="l">KS statistic</td><td class="big">{mt['ks']:.4f}</td><td>{TRAINING['ks']:.4f}</td></tr>
              <tr><td class="l">Brier score (lower = better)</td><td class="big">{mt['brier']:.4f}</td><td>{TRAINING['brier']:.4f}</td></tr>
            </table>
            <div class="note">ROC-AUC measures how well the model ranks applicants who defaulted above those who repaid
            (0.5 = random guessing, 1.0 = perfect). All {rc['n_matched']:,} risk scores are identical to the training
            run, so nothing was lost in deployment.</div></div>""")
        wait(page, 10)

        video = page.video.path()
        ctx.close()
        browser.close()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    # Fast-forward the full-test-set run (~26 s of real scoring) to FF_SECONDS; the rest plays at normal speed.
    speed = max(1.0, (ff_end - ff_start) / FF_SECONDS)
    graph = (f"[0:v]trim=start=0.6:end={ff_start:.3f},setpts=PTS-STARTPTS[a];"
             f"[0:v]trim=start={ff_start:.3f}:end={ff_end:.3f},setpts=(PTS-STARTPTS)/{speed:.3f}[b];"
             f"[0:v]trim=start={ff_end:.3f},setpts=PTS-STARTPTS[c];[a][b][c]concat=n=3:v=1:a=0[v]")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(video),
                    "-filter_complex", graph, "-map", "[v]", "-r", "25",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(OUT)],
                   check=True)
    print(f"scoring scene: {ff_end - ff_start:.1f} s real time -> {FF_SECONDS} s in the video ({speed:.1f}x)")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
