"""Self-contained, aggregate-only benchmark reader."""

from html import escape


def pct(value):
    return "—" if value is None else f"{value * 100:.1f}%"


def num(value):
    return "—" if value is None else f"{value:,.1f}"


def interval(change):
    bounds = change["ci95"]
    if not bounds:
        return "—"
    return f"{change['mean'] * 100:+.1f} [{bounds[0] * 100:+.1f}, {bounds[1] * 100:+.1f}]"


def table(head, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{escape(s)}</th>" for s in head)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + escape(str(value)) + "</td>" for value in r) + "</tr>" for r in rows
        )
        + "</tbody></table></div>"
    )


def bars(rows, field, digits=1):
    largest = max([max(a, b) for _, a, b in rows] + [0.01])
    s = "<figure><figcaption>" + field + "</figcaption>"
    for label, a, b in rows:
        s += f'<div class="bar"><b>{escape(label)}</b><div>'
        for v, k in [(a, "recent"), (b, "adaptive")]:
            s += f'<div><i class="{k}" style="width:{v / largest * 66:.2f}%"></i>{v:.{digits}f}</div>'
        s += "</div></div>"
    return s + "</figure>"


def tradeoff(budgets):
    points = []
    for limit, sources in budgets.items():
        for method in ("recent", "adaptive"):
            arm = sources["all"]["arms"][method]
            x, y = arm["scored_mean_input"], arm["successful_score"]
            if x is not None and y is not None and int(limit) <= 1024:
                points.append((int(limit), method, x, 100 * y))
    if not points:
        return ""
    max_x = max(100, 100 * int(max(x for _, _, x, _ in points) / 100 + 1))
    svg = [
        "<figure><figcaption>Average input vs source word retention</figcaption>",
        '<svg viewBox="0 0 480 290" role="img" aria-label="Mean input tokens on scored cases versus retained words in percent. Labels give input limits.">',
    ]
    for i in range(5):
        x, y = 52 + 94 * i, 239 - 54 * i
        svg.append(
            f'<path d="M52 {y}H428 M{x} 23V239" stroke="#e0e8e4"/><text x="43" y="{y + 5}" text-anchor="end">{25 * i}%</text><text x="{x}" y="259" text-anchor="middle">{max_x * i / 4:g}</text>'
        )
    for label, method, x, y in points:
        cx = 52 + 376 * x / max_x
        cy = 239 - 2.16 * y
        color = "#08795f" if method == "adaptive" else "#566e8a"
        offset = 20 if y > 90 else -12 if method == "recent" else 21
        svg.append(
            f'<g fill="{color}"><title>{method}, {x:.1f} tokens, {y:.1f}%</title><circle cx="{cx}" cy="{cy}" r="5"/><text x="{cx}" y="{cy + offset}" text-anchor="middle">{label}</text></g>'
        )
    return (
        "".join(svg)
        + '<text x="240" y="283" text-anchor="middle">Mean input tokens</text></svg><p>Labels show the input limit. Each point uses cases with scorable source words and a successful prompt.</p></figure>'
    )


def distribution(budgets):
    if "512" not in budgets:
        return ""
    a, b = [budgets["512"]["all"]["arms"][m]["compile_histogram"] for m in ("recent", "adaptive")]
    edges = a["edges_ms"]
    labels = [f"<{edges[0]}"] + [f"{lo}–{hi}" for lo, hi in zip(edges, edges[1:])] + [f"≥{edges[-1]}"]
    return bars(
        list(zip(labels, a["counts"], b["counts"])),
        "Compile time at 512 tokens · counts per ms range",
        digits=0,
    )


def render(data):
    env = data["environment"]
    budgets = data["budgets"]
    rows = []
    latency = []
    quality = []
    for key, results in budgets.items():
        group = results["all"]
        a = group["arms"]["adaptive"]
        b = group["arms"]["recent"]
        ref = group["comparison"]["recent"]
        full = group["comparison"]["full"]
        timings = a["timings"]["compile_ms"]
        rows.append(
            (
                key,
                a["n"],
                num(b["timings"]["input"]["mean"]),
                num(a["timings"]["input"]["mean"]),
                pct(ref["savings"]),
                pct(full["savings"]),
                full["pairs"],
                num(timings["median"]),
                num(timings["p95"]),
            )
        )
        if timings["p95"] is not None:
            latency.append((key, b["timings"]["compile_ms"]["p95"], timings["p95"]))
        if a["score"] is not None:
            quality.append((key, b["score"] * 100, a["score"] * 100))
    compiled = table(
        [
            "Limit",
            "Cases",
            "Recent tokens",
            "Adaptive tokens",
            "Saved vs recent",
            "Saved vs full",
            "Full fits",
            "Median ms",
            "p95 ms",
        ],
        rows,
    )
    answers = ""
    if "answers" in data:
        gen = data["generation"]
        review = data["review"]
        blocks = []
        opponent = gen["opponent"]
        for name, metrics in data["answers"].items():
            group = metrics["proxy_f1"]
            a = group["arms"][opponent]
            b = group["arms"]["recent"]
            delta = group["comparison"].get("recent", {}).get("delta", {"ci95": None})
            blocks.append(
                (
                    name,
                    a["n"],
                    pct(b["score"]),
                    pct(a["score"]),
                    interval(delta),
                    num(b["timings"]["input"]["mean"]),
                    num(a["timings"]["input"]["mean"]),
                    num(b["timings"]["generation_ms"]["median"]),
                    num(a["timings"]["generation_ms"]["median"]),
                )
            )
        answers = f"""<h2>Generated answers</h2><p>{gen["budget"]} input tokens · {gen["output"]} output cap · {escape(gen["mode"])} · {review["reviewers"]} human reviewers. Each pair has the same query and history. Token F1 measures word overlap with a withheld response. Paraphrases may score poorly and incorrect claims can score well.</p>"""
        answers += table(
            [
                "Group",
                "Pairs",
                "Recent F1",
                opponent.title() + " F1",
                "Δ points [95% CI]",
                "Recent tokens",
                opponent.title() + " tokens",
                "Recent gen ms",
                opponent.title() + " gen ms",
            ],
            blocks,
        )
        outcomes = ", ".join(
            f"{count} {status.replace('_', ' ')}"
            for status, count in sorted(data["answer_statuses"].items())
        )
        answers += f"<p>Answer outcomes · {escape(outcomes)}</p>"
        if opponent == "adaptive":
            changes = data["answers"]["all"]["proxy_f1"]["comparison"]["recent"]
            impacts = changes["input_vs_score"]
            answers += f"<p>Adaptive input savings on {changes['pairs']} completed pairs · {pct(changes['savings'])} overall · {pct(changes['median_savings'])} median per pair. Counts below compare adaptive with recent history.</p>"
            answers += table(
                ["Adaptive input", "Lower F1", "Equal F1", "Higher F1"],
                [
                    (k.title(), *(impacts.get(k + "_" + v, 0) for v in ("lower", "equal", "higher")))
                    for k in ("fewer", "equal", "more")
                ],
            )
        answers += "<p>Latency columns show median local inference time. The interval resamples conversation groups, using 2,000 paired draws. A range spanning zero leaves the direction uncertain.</p>"
    scaling = []
    for key, group in data["scale"].items():
        for method, a in group["arms"].items():
            t = a["timings"]["compile_ms"]
            scaling.append((key, method, t["n"], num(t["median"]), num(t["p95"]), pct(a["score"])))
    breakdown = []
    for key, group in budgets.get("512", {}).items():
        a, b = group["arms"]["adaptive"], group["arms"]["recent"]
        breakdown.append(
            (
                key,
                a["eligible"],
                pct(b["score"]),
                pct(a["score"]),
                interval(group["comparison"]["recent"]["delta"]),
            )
        )
    statuses = ", ".join(
        f"{count:,} {status.replace('_', ' ')}" for status, count in sorted(data["statuses"].items())
    )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ContextCompiler · Local comparison</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f5f7f2;color:#12352e;font:16px/1.58 'Segoe UI',sans-serif}}main{{max-width:1180px;padding:32px;margin:auto}}
header{{background:#133e36;color:white;border-radius:20px;padding:34px}}header small{{color:#a1dfc8;letter-spacing:2px}}h1,h2{{line-height:1.12;letter-spacing:-.04em}}h1{{font-size:clamp(28px,5vw,48px);margin:18px 0}}h2{{font-size:28px;margin:36px 0 12px}}p{{max-width:91ch}}header p{{color:#deefe7}}
.scroll{{overflow:auto;background:white;border-radius:12px;border:1px solid #d4e0dc}}table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}}td,th{{padding:13px 14px;border-bottom:1px solid #e2ebe6;text-align:right}}th{{background:#e1eee7}}td:first-child,th:first-child{{text-align:left;font-weight:600}}
.charts{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}}svg{{width:100%;font-size:14px;fill:#21453c}}figure{{margin:0;background:white;padding:24px;border:1px solid #d4e0dc;border-radius:12px}}figcaption{{font-weight:650;margin-bottom:16px}}.bar{{display:grid;grid-template-columns:60px 1fr;align-items:center;font-size:14px;margin:10px 0}}i{{display:inline-block;border-radius:3px;height:11px;width:15px;margin-right:8px}}.recent{{background:#778ca3}}.adaptive{{background:#05805c}}footer{{border-top:1px solid #c6d8d0;margin-top:36px;padding:24px 0;font-size:14px;overflow-wrap:anywhere}}
@media(max-width:840px){{.charts{{grid-template-columns:minmax(0,1fr)}}}}@media(max-width:600px){{main{{padding:14px}}header,figure{{padding:19px}}}}
</style><main><header><small>CONTEXTCOMPILER &nbsp; / &nbsp; LOCAL CPU STUDY</small>
<h1>Which context survives?</h1><p>{data["cases"]:,} unique conversations · {data["compile_trials"]:,} compilation trials · {data["violations"]} input limit violations</p></header>
{answers}
<h2>Input tokens and compile latency</h2>
<p>Positive savings mean fewer input tokens. The full-history control runs only if all messages fit the model window. Input counts are means of successful trials. Median and p95 cover adaptive context construction, including a shared snapshot read, before inference.</p>
{compiled}
<p><i class="recent"></i>Recent history &nbsp; &nbsp; <i class="adaptive"></i>Adaptive selection</p>
<div class="charts">{tradeoff(budgets)}{distribution(budgets)}{bars(quality, "Source word retention (%) by input limit")}{bars(latency, "Warm p95 context construction (ms) by limit")}</div>
<p>The 2,048 and 3,072 stress budgets use the first 125 cases when requested. Each bar compares strategies within one group. Coverage changes between groups. p95 requires at least 100 observations.</p>
<h2>Evidence retention at 512 tokens</h2><p>Only qualifying cases with distinctive words reused from identifiable earlier messages count. This score requires the word and its source. It does not measure factual correctness. Short conversations contain just one prior user and assistant pair.</p>
{table(["Group", "Eligible", "Recent", "Adaptive", "Δ points [95% CI]"], breakdown)}
<h2>Long conversations</h2><p>Repeated synthetic workloads with one early codename. Repetitions measure timing variation within each workload.</p>
{table(["Prior pairs", "Strategy", "Repeats", "Median ms", "p95 ms", "Source retention"], scaling)}
<footer>{escape(env["cpu"])} · {env["threads"]} inference threads · {escape(env["model"])} · Python {escape(env["python"])}
<br>Frozen source digest &nbsp; {data["source_digest"]}<br>Trial outcomes &nbsp; {escape(statuses)}</footer></main></html>"""
