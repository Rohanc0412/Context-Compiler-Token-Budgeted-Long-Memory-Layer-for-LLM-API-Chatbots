"""Aggregate local HTTP measurements, including failed requests and overload."""

import argparse
from collections import Counter

from scripts.experiments import read, run_dir
from scripts.report_chat import dist
from scripts.study_files import destination, publish


def summarize(batch):
    rows = batch["rows"]
    ok = [r for r in rows if r["status"] == "ok"]
    models = [r for r in ok if r.get("mode") == "model"]
    return dict(
        attempts=len(rows),
        completed=len(ok),
        model_calls=len(models),
        status=dict(Counter(r["status"] for r in rows)),
        retries=sum(r.get("retry", False) for r in rows),
        successes_per_minute=len(ok) * 60 / batch["seconds"],
        times={
            k: dist(r.get(k) for r in models)
            for k in (
                "elapsed_ms",
                "queue_ms",
                "generation_ms",
                "before_model_ms",
                "assemble_ms",
                "input",
                "output",
            )
        },
        qualified=len(models) >= 100
        and len(models) / len(rows) >= 0.99
        and not any(r["status"].startswith("5") for r in rows),
    )


def report(root):
    data = read(root / "load-manifest.json")
    for policy in ["current", "adaptive_v2"]:
        result = read(root / (policy + ".json"))
        if not result.get("done"):
            raise ValueError("Incomplete workload")
        data[policy] = dict(
            cold_ms=result["cold_ms"],
            peak_waiting=result["peak"],
            isolated_sessions=10,
            scaling={k: dist(x["http_ms"]) for k, x in result["scale"].items()},
            load={str(level): summarize(result["c" + str(level)]) for level in data["levels"]},
            overload=summarize(result["burst"]),
            recovery=summarize(result["post"]),
        )
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="local-load-v2")
    args = p.parse_args()
    data = report(run_dir(args.run_id))
    publish(destination(args.run_id), {"load.json": data})
    for k in ["current", "adaptive_v2"]:
        print(
            k,
            [
                (c, v["status"], round(v["successes_per_minute"], 1), v["times"]["elapsed_ms"]["p95"])
                for c, v in data[k]["load"].items()
            ],
            data[k]["overload"]["status"],
        )


if __name__ == "__main__":
    main()
