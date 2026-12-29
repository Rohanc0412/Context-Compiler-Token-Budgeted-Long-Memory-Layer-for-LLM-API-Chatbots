"""Render only allowlisted aggregate fields. No dataset examples enter this report."""

from scripts.comparison_html import interval, num, pct, table
from scripts.experiments import ROOT, read
from scripts.study_files import publish


def render(study, load):
    g = study["groups"]
    short = g["real_short"]
    fixture = g["controlled"]
    a, b = "recent_", "adaptive_v2_"

    def line(title, arm):
        m = arm["metrics"]
        proxy = "proxy" if arm is short else "evidence"
        return [
            title,
            arm["n"],
            pct(m[a + proxy]["mean"]),
            pct(m[b + proxy]["mean"]),
            pct(arm["savings_recent"]),
            num(m[b + "compile_ms"]["p95"]),
        ]

    entries = [line("Short · reference F1", short), line("Controlled · evidence", fixture)]
    families = []
    for key, name in [
        ("distant", "Distant facts"),
        ("correction", "Corrections"),
        ("owners", "Ownership"),
        ("tasks", "Task completion"),
        ("reference", "Previous reply"),
        ("unknown", "Missing information"),
    ]:
        r = g["fixture_" + key]["phrase"]
        families.append([name, r["n"], pct(r["recent"]), pct(r["challenger"]), r["wins"], r["losses"]])
    rows = []
    bars = []
    overload = []
    scales = []
    for method in ("current", "adaptive_v2"):
        case = load[method]
        overload.append(
            [
                method,
                case["peak_waiting"],
                case["overload"]["completed"],
                case["overload"]["status"].get("503", 0),
                case["recovery"]["completed"],
            ]
        )
        for length in ("20", "100", "1000"):
            r = case["scaling"][length]
            scales.append([method, length, r["n"], num(r["median"]), num(r["p95"])])
        for level in load["levels"]:
            d = case["load"][str(level)]
            t = d["times"]
            rows.append(
                [
                    method,
                    level,
                    d["completed"],
                    d["attempts"] - d["completed"],
                    num(d["successes_per_minute"]),
                    num(t["queue_ms"]["median"]),
                    num(t["elapsed_ms"]["median"]),
                    num(t["elapsed_ms"]["p95"]),
                ]
            )
            bars.append((method, level, d["successes_per_minute"], t["elapsed_ms"]["p95"]))

    def chart(title, col):
        high = max([s[col] or 0 for s in bars] + [1])
        return (
            "<article><h3>"
            + title
            + "</h3>"
            + "".join(
                f'<div class="bar"><b>{name.replace("adaptive_v2", "v2")} × {n}</b><meter min="0" max="{high}" value="{s[col] or 0}"></meter> {num(s[col])}</div>'
                for s in bars
                for name, n in [s[:2]]
            )
            + "</article>"
        )

    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ContextCompiler · Local engineering study</title>
<style>
*{{box-sizing:border-box}}body{{margin:auto;max-width:1170px;padding:32px;background:#f6f7f2;color:#173a34;font:16px/1.55 "Segoe UI",sans-serif}}
header,article,.scroll{{border-radius:18px;background:white;border:1px solid #d6e5dc}}header{{padding:40px;background:#103c34;color:white}}small{{font-size:12px;font-weight:bold;letter-spacing:2px}}h1,h2{{line-height:1.06;letter-spacing:-.04em}}h1{{font-size:clamp(34px,5vw,58px);margin:16px 0}}h2{{font-size:32px;margin:38px 0 16px}}h3{{margin:0 0 12px}}p{{max-width:85ch}}a{{color:#086f56}}header a{{color:#b5f7d5}}section{{scroll-margin:16px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:14px;margin:16px 0}}
article{{padding:22px}}.metric{{font-size:34px;display:block;color:#06664f;font-weight:650}}.scroll{{overflow:auto;margin:14px 0}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font-size:15px}}td,th{{padding:12px;text-align:right;font-variant-numeric:tabular-nums;border-bottom:1px solid #e4ebe7}}th{{background:#dfede6}}td:first-child,th:first-child{{text-align:left;font-weight:600}}.bar{{display:grid;grid-template-columns:86px 1fr 64px;align-items:center;gap:10px;font-size:14px;margin-top:10px}}meter{{width:100%;height:20px;accent-color:#008564}}
video{{width:100%;border-radius:14px;max-height:70vh;background:#11372d}}footer{{margin-top:38px;font-size:14px;overflow-wrap:anywhere}}@media(max-width:650px){{body{{padding:14px}}header{{padding:22px}}}}
</style>
<header><small>CONTEXTCOMPILER &nbsp; / &nbsp; LOCAL STUDY 02</small>
<h1>What should a chatbot remember?</h1>
<p>Two strategies see the same conversation. Recent history keeps the newest messages that fit. Adaptive v2 can recover an older fact, drop obsolete information or protect a reply that needs editing.</p>
<a href="#answers">Answer study</a> &nbsp; · &nbsp; <a href="#fixtures">Controlled tests</a> &nbsp; · &nbsp; <a href="#load">Load test</a> &nbsp; · &nbsp; <a href="#demo">Demo</a></header>
<div class="grid"><article><small>REAL FOLLOW-UPS</small><span class="metric">{short["n"]}</span>One prior exchange per case</article><article><small>FICTIONAL CASES</small><span class="metric">{fixture["n"]}</span>4 to 64 prior exchanges</article><article><small>PAIRED MODEL CALLS</small><span class="metric">{2 * (short["n"] + fixture["n"])}</span>512 input · 192 output limit</article></div>
<section id="answers"><h2>Does the reply improve?</h2>
<p>On short OpenAssistant follow-ups, v2 changed mean reference token F1 by <b>{interval(short["proxy_delta"])} percentage points</b> (95% paired bootstrap interval). The selection screen used wording cues. Valid paraphrases and unsupported statements can both mislead this score.</p>
{table(["Cohort · measure", "Cases", "Recent", "V2", "V2 input savings", "V2 p95 compile ms"], entries)}
<p><b>Where selection lost information.</b> On the original 100 development replays, v2 kept 72 previous replies intact. Recent kept 89. A topical excerpt can omit details that a rewrite needs.</p>
<p>{short["independent"]["n"]} real pairs have an independent primary judgment. Keep the current chat policy until the grounded-answer criteria are met. A negative input saving means v2 consumed more tokens. Retained source evidence and reference overlap measure different things.</p></section>
<section id="fixtures"><h2>What breaks under pressure?</h2>
<p>Scripted phrase checks use known values, forbidden alternatives and abstention cues. They cannot assess full answer quality. Wins and losses count cases where only one strategy passed. These conversations were written for the test.</p>
{table(["Family", "Cases", "Recent pass", "V2 pass", "V2 wins", "V2 losses"], families)}
<p>Across fictional cases the paired difference was {interval(fixture["phrase"]["delta"])} points. Evidence coverage requires the original source and its content. Missing-information cases have no required evidence.</p></section>
<section id="load"><h2>How long does a user wait?</h2>
<p>Each local HTTP client submitted a short 16-output-token workload. The queue allows one active CPU request and four waiting. Times include HTTP and SQLite writes. Latency percentiles use successful model calls and require at least 100 for p95.</p>
<div class="grid">{chart("Completed requests per minute", 2)}{chart("p95 round trip · ms", 3)}</div>
{table(["Policy", "Clients", "OK", "Errors", "OK/min", "Queue p50 ms", "HTTP p50 ms", "HTTP p95 ms"], rows)}
<h3>Eight simultaneous requests</h3>
{table(["Policy", "Peak waiting", "OK of 8", "Busy (503)", "Next request OK"], overload)}
<h3>Compilation endpoint with trace persistence</h3>
{table(["Policy", "Prior pairs", "Requests", "Median ms", "p95 ms"], scales)}
<p>Single machine · i9-14900HX · 32 GiB · local Qwen 2.5 1.5B Q4_K_M. The chat serving comparison uses the original current policy and v2. The answer study uses recent history and v2. Neither benchmark predicts hosted capacity.</p></section>
<section id="demo"><h2>See the evidence</h2><video controls preload="none" poster="compare.png" src="walkthrough.mp4"></video>
<p><a href="walkthrough.md">Transcript</a> · <a href="compare.png">Static screenshot</a> · <a href="local-comparison.html">Original benchmark</a> · <a href="studies/v2/protocol.md">Protocol</a></p></section>
<footer>Study source digest · {study["source"]}</footer></html>"""


def main():
    docs = ROOT / "docs"
    study = read(docs / "studies/frozen-v2/results.json")
    load = read(docs / "studies/local-load-v2/load.json")
    publish(docs, {"portfolio.html": render(study, load)})


if __name__ == "__main__":
    main()
