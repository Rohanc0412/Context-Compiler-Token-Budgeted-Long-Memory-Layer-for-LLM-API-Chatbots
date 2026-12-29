"""Rebuild aggregate results from private local rows without loading a model."""

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from app.services.answer_eval import bootstrap
from scripts.experiments import digest, read, run_dir


def dist(values):
    values = sorted(x for x in values if x is not None and math.isfinite(x))
    n = len(values)
    return dict(
        n=n,
        mean=fmean(values) if n else None,
        median=median(values) if n else None,
        p95=values[math.ceil(0.95 * n) - 1] if n >= 100 else None,
    )


def paired(rows, reference, metric):
    pairs = defaultdict(dict)
    for row in rows:
        pairs[row["key"]][row["strategy"]] = row
    totals = []
    savings = []
    changes = []
    tradeoffs = Counter()
    for key, pair in pairs.items():
        if "adaptive" not in pair or reference not in pair:
            continue
        a, b = pair["adaptive"], pair[reference]
        if all(r["status"] == "ok" for r in (a, b)) and b["input"] > 0:
            totals.append((a["input"], b["input"]))
            savings.append(1 - a["input"] / b["input"])
            if a.get(metric) is not None and b.get(metric) is not None:
                cost = (
                    "fewer" if a["input"] < b["input"] else "more" if a["input"] > b["input"] else "equal"
                )
                quality = (
                    "higher" if a[metric] > b[metric] else "lower" if a[metric] < b[metric] else "equal"
                )
                tradeoffs[cost + "_" + quality] += 1
        if all(r.get(metric) is not None for r in (a, b)):
            changes.append((a["group"], a[metric] - b[metric]))
    return dict(
        pairs=len(totals),
        excluded=len(pairs) - len(totals),
        savings=1 - sum(x for x, _ in totals) / sum(y for _, y in totals) if totals else None,
        median_savings=median(savings) if savings else None,
        delta=bootstrap(changes),
        input_vs_score=dict(tradeoffs),
    )


def histogram(rows):
    edges = (1, 2, 5, 10, 20, 50, 100, 200)
    bins = [0] * (len(edges) + 1)
    for row in rows:
        value = row.get("compile_ms")
        if value is not None and math.isfinite(value):
            bins[sum(value >= edge for edge in edges)] += 1
    return dict(edges_ms=list(edges), counts=bins)


def arm(rows, metric):
    ok = [r for r in rows if r["status"] == "ok"]
    ok = [
        dict(r, completion_tokens_per_second=1000 * r["output"] / r["generation_ms"])
        if r.get("generation_ms") and r.get("output") is not None
        else r
        for r in ok
    ]
    values = [r[metric] for r in rows if r.get(metric) is not None]
    return dict(
        n=len(rows),
        status=dict(Counter(r["status"] for r in rows)),
        eligible=len(values),
        scored_mean_input=dist(r.get("input") for r in ok if r.get(metric) is not None)["mean"],
        compile_histogram=histogram(ok),
        score=fmean(values) if values else None,
        successful_score=dist(r.get(metric) for r in ok)["mean"],
        timings={
            k: dist(r.get(k) for r in ok)
            for k in (
                "read_ms",
                "selection_ms",
                "ranking_ms",
                "packing_ms",
                "compile_ms",
                "generation_ms",
                "queue_ms",
                "total_ms",
                "encode_ms",
                "completion_tokens_per_second",
                "input",
                "output",
            )
        },
    )


def summarize(rows, metric):
    strategies = sorted({row["strategy"] for row in rows})
    return dict(
        metric=metric,
        arms={name: arm([row for row in rows if row["strategy"] == name], metric) for name in strategies},
        comparison={name: paired(rows, name, metric) for name in strategies if name != "adaptive"},
    )


def compile_stats(rows):
    groups = defaultdict(list)
    full = {}
    for row in rows:
        if row["strategy"] == "full":
            full[row["key"]] = row
        else:
            groups[row["requested"]].append(row)
    result = {}
    for budget, subset in sorted(groups.items()):
        result[str(budget)] = {}
        for source in ["all"] + sorted(set(r["source"] for r in subset)):
            chosen = [r for r in subset if source == "all" or r["source"] == source]
            summary = summarize(chosen, "retention")
            if full:
                summary["comparison"]["full"] = paired(
                    chosen + [full[k] for k in sorted({r["key"] for r in chosen}) if k in full],
                    "full",
                    "retention",
                )
            result[str(budget)][source] = summary
    return result


def reviews(root, keys):
    """Optional local human ratings. Public output contains counts only."""
    from scripts.review_answers import votes as saved_votes

    primary = Counter()
    author = 0
    totals = Counter()
    raters = set()
    second = 0
    disputes = 0
    grounded = defaultdict(list)
    unsupported = defaultdict(list)
    for k in keys:
        blind = read(root / "blind" / (k + ".json"))
        sides = read(root / "mapping" / (k + ".json"))
        votes = []
        seen = set()
        for review in blind["reviewers"] + saved_votes(root, k):
            if review.get("slot") == "author":
                author += 1
                continue
            if review.get("slot") == "primary":
                primary[
                    sides["AB".index(review["choice"])]
                    if review["choice"] in ("A", "B")
                    else review["choice"]
                ] += 1
            reviewer = review["reviewer"]
            choice = review["choice"]
            if (
                not reviewer
                or reviewer in seen
                or choice not in ("A", "B", "tie", "unjudgeable")
                or not review.get("reason")
            ):
                raise ValueError("A review needs a unique reviewer, choice and reason")
            raters.add(reviewer)
            seen.add(reviewer)
            votes.append(choice)
            totals[sides["AB".index(choice)] if choice in ("A", "B") else choice] += 1
            if choice != "unjudgeable":
                for letter, method in zip("AB", sides):
                    judgement = review[letter]
                    if not all(type(judgement[f]) is bool for f in ("correct", "unsupported")):
                        raise ValueError("Review flags must be booleans")
                    grounded[method].append(judgement["correct"] and not judgement["unsupported"])
                    unsupported[method].append(judgement["unsupported"])
        second += len(seen) > 1
        disputes += len(set(votes)) > 1
    return dict(
        primary_by_case=dict(primary),
        primary_missing=len(keys) - sum(primary.values()),
        author_ratings=author,
        agreement=(second - disputes) / second if second else None,
        votes=dict(totals),
        reviewers=len(raters),
        double_scored=second,
        disagreements=disputes,
        grounded_by_vote={k: fmean(v) for k, v in grounded.items()},
        unsupported_by_vote={k: fmean(v) for k, v in unsupported.items()},
    )


def rubric_results(root, manifest, answers, labels):
    """Report only subgroup metrics. Never export user labels or trial contents."""
    from app.services.answer_eval import matches

    if digest(labels) != manifest["labels"]:
        raise ValueError("Rubric differs from the frozen generation run")
    sections = {"corrections": [], "unknown": []}
    for key in manifest["keys"]:
        label = labels[key]
        if label.get("superseded"):
            sections["corrections"].append(key)
        if label.get("unknown"):
            sections["unknown"].append(key)
    result = {}
    for category, keys in sections.items():
        subset = [row for row in answers if row["key"] in keys]
        result[category] = summarize(subset, "rubric_pass")
        result[category]["cases"] = len(keys)
    stale = Counter()
    for key in sections["corrections"]:
        pair = read(root / "answers" / (key + ".json"))
        for t in pair["trials"]:
            if any(matches(s["text"], [value]) for s in t["source"] for value in labels[key]["superseded"]):
                stale[t["strategy"]] += 1
    result["stale_sources"] = dict(stale)
    return result


def report(root, labels=None):
    metadata = read(root / "benchmark-manifest.json")
    rows = [r for k in metadata["keys"] for r in read(root / "compilation" / (k + ".json"))]
    report = dict(
        run_id=root.name,
        cases=len(metadata["keys"]),
        environment=metadata["environment"],
        source_digest=metadata["source"],
        dataset=metadata["dataset"],
        compile_trials=len(rows),
        startup=read(root / "startup.json"),
        budgets=compile_stats(rows),
        scale={},
        violations=sum(r["status"] == "ok" and r["input"] > r["effective"] for r in rows),
        statuses=dict(Counter(r["status"] for r in rows)),
    )
    if metadata["scale"]:
        for n in (20, 100, 1000):
            report["scale"][str(n)] = summarize(read(root / "scale" / f"scale-{n}.json"), "retention")
    if (root / "development-grid.json").exists():
        report["development"] = read(root / "development-grid.json")
    if (root / "answers-manifest.json").exists() and not (root / "answer-scores.json").exists():
        raise ValueError("Incomplete answer run. Resume it before reporting.")
    if (root / "answer-scores.json").exists():
        am = read(root / "answers-manifest.json")
        if (
            am["source"] != metadata["source"]
            or am["dataset"] != metadata["dataset"]
            or am["model"] != metadata["environment"]["gguf_sha256"]
        ):
            raise ValueError("Answers and benchmark are not from the same frozen run")
        answers = read(root / "answer-scores.json")
        expected = Counter(
            (k, method) for k in am["keys"] for method in ("recent", am["settings"]["opponent"])
        )
        if Counter((r["key"], r["strategy"]) for r in answers) != expected:
            raise ValueError("Incomplete answer run")
        report["review"] = reviews(root, am["keys"])
        report["answer_statuses"] = dict(Counter(r["status"] for r in answers))
        report["primary"] = am["primary"]
        if labels is not None:
            report["rubric"] = rubric_results(root, am, answers, labels)
        elif am["primary"] == "rubric_pass":
            raise ValueError("Supply the frozen rubric file with --labels")
        report["generation"] = {
            k: am["settings"][k] for k in ("budget", "output", "mode", "split", "seed", "opponent")
        }
        report["answers"] = {}
        for name in ["all"] + sorted({a["source"] for a in answers}):
            subset = [a for a in answers if name == "all" or a["source"] == name]
            report["answers"][name] = {
                metric: summarize(subset, metric)
                for metric in ("proxy_f1", "reused_words", "rubric_pass", "evidence_recall", "abstains")
            }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default="frozen-v1")
    p.add_argument("--aggregate-only", action="store_true", required=True)
    p.add_argument("--labels", help="Same private rubric JSON used for the answer run")
    p.add_argument("--out")
    args = p.parse_args()
    root = run_dir(args.run_id)
    if (root / "answers-manifest.json").exists() and "protocol" in read(root / "answers-manifest.json"):
        from scripts.report_memory import report as memory_report
        from scripts.study_files import destination, publish

        publish(destination(args.run_id, args.out), {"results.json": memory_report(root)})
        return
    data = report(root, read(Path(args.labels)) if args.labels else None)
    from scripts.comparison_html import render
    from scripts.study_files import destination, publish

    publish(
        destination(args.run_id, args.out),
        {"local-comparison.json": data, "local-comparison.html": render(data)},
    )
    print("Offline report", root, data["compile_trials"], "compiles", data["statuses"])


if __name__ == "__main__":
    main()
