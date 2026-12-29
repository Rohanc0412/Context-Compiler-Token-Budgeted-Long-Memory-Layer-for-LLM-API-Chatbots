"""Regenerate the held-out and PostgreSQL summaries without rerunning inference."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("docs")


def read(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def stable(report):
    return [
        {k: v for k, v in r.items() if k not in {"assembly_ms", "retrieval_ms", "db_bytes"}}
        for r in report["rows"]
    ]


def timings(samples):
    return (
        dict(n=len(samples), p50=float(np.percentile(samples, 50)), p95=float(np.percentile(samples, 95)))
        if samples
        else None
    )


def scale_summary(report):
    rows = []
    for run in report["runs"]:
        groups = defaultdict(list)
        for sample in run["samples"]:
            groups[sample["scope"], sample["method"]].append(sample)
        for (scope, method), samples in groups.items():
            plan = run["plans"][f"{scope}/{method}"]
            rows.append(
                dict(
                    chunks=run["chunks"],
                    scope=scope,
                    method=method,
                    db_bytes=run["bytes"],
                    scope_chunks=run["scope_counts"][scope],
                    hnsw="ix_scale" in json.dumps(plan),
                    latency_ms=timings([s["ms"] for s in samples]),
                    recall5=np.mean([s["recall_at_5"] for s in samples])
                    if method == "approximate"
                    else None,
                    exact_fallbacks=sum(s["fallback"] for s in samples),
                )
            )
    return rows


def summarize(rows):
    if len(rows) != 7776 or len({(r["case"], r["turns"], r["budget"], r["method"]) for r in rows}) != 7776:
        raise ValueError("Expected 7,776 unique rows")
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"]].append(row)
    keys = sorted({r["case"] for r in rows if r["answerable"]})
    if len(keys) != 120:
        raise ValueError("Expected 120 answerable histories")

    def means(group):
        by_case = defaultdict(list)
        for r in group:
            if r["answerable"]:
                by_case[r["case"]].append(r["retained"])
        return np.array([np.mean(by_case[k]) for k in keys])

    baseline = means(groups["recent"])
    sample = np.random.default_rng(7309).integers(0, len(keys), (5000, len(keys)))
    result = {}
    for method, group in groups.items():
        retained = means(group)
        delta = (retained - baseline)[sample].mean(axis=1)
        retrieval = {
            (r["case"], r["turns"]): r["retrieval_ms"] for r in group if r["retrieval_ms"] is not None
        }
        recall = [r["recall5"] for r in group if r["recall5"] is not None and r["budget"] == 256]
        savings = [r["saved"] for r in group if not r["rejected"]]
        result[method] = dict(
            hits=sum(bool(r["retained"]) for r in group),
            answerable=sum(r["answerable"] for r in group),
            controls=sum(not r["answerable"] for r in group),
            retention=retained.mean(),
            delta_vs_recent=(retained - baseline).mean(),
            paired_95=np.percentile(delta, [2.5, 97.5]).tolist(),
            stale=sum(bool(r["stale"]) for r in group),
            rejections=sum(r["rejected"] for r in group),
            violations=sum(r["violation"] for r in group),
            answer_exact=None,
            recall5=float(np.mean(recall)) if recall else None,
            mean_saved=float(np.mean(savings)) if savings else None,
            full_over_window=sum(r["full_over_window"] for r in group if r["budget"] == 256),
            retrieval_ms=timings(list(retrieval.values())),
            assembly_ms=timings([r["assembly_ms"] for r in group]),
            by_budget={
                b: np.mean([r["retained"] for r in group if r["answerable"] and r["budget"] == b])
                for b in (128, 256, 512)
            },
        )
    return result


def plot(results):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5.4), layout="constrained")
    labels = ["Recent", "Summary", "Keyword", "Dense", "Fusion", "Fusion + memory"]
    colors = ["#a8c6be", "#3f9188", "#12483f"]
    for i, (b, color) in enumerate(zip((128, 256, 512), colors)):
        bars = ax.bar(
            np.arange(6) + (i - 1) * 0.25,
            [100 * v["by_budget"][b] for v in results.values()],
            width=0.23,
            color=color,
            label=f"{b} tokens",
        )
        ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=8)
    ax.set_xticks(np.arange(6), labels)
    ax.set_ylim(0, 120)
    ax.set_ylabel("Evidence retained (%)")
    ax.set_title("Prompt evidence by input budget", loc="left", weight="bold", fontsize=16, pad=15)
    ax.legend(ncol=3, frameon=False, loc="upper left")
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(ROOT / "study.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare")
    args = parser.parse_args()
    report = read(ROOT / "study.json.gz")
    if args.compare:
        if stable(report) != stable(read(args.compare)):
            raise ValueError("Deterministic results changed")
        print("All deterministic trial fields matched")
    results = summarize(report["rows"])
    (ROOT / "study-results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    scale = scale_summary(read(ROOT / "scale.json.gz"))
    (ROOT / "scale-results.json").write_text(json.dumps(scale, indent=2) + "\n", encoding="utf8")
    plot(results)


if __name__ == "__main__":
    main()
