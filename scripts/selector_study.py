"""Development-only controlled selection sweep and paired cap pilot."""

import argparse
import random
from collections import defaultdict
from time import perf_counter

from app.services.answer_eval import f1, matches, score
from scripts.experiments import fixture, read, run_dir, save, source_hash, startup
from scripts.prepare_memory_eval import corpus
from scripts.report_chat import dist
from scripts.study_files import destination, publish


def pilots(name, cc, seed=2718):
    rows, meta = corpus(name, "dev", "real_short")
    random.Random(seed).shuffle(rows)
    refs = read(run_dir("corpus-" + name) / "references.json")
    from app.services.comparison import compare

    output = {}
    root = run_dir("pilot-" + name + "-" + source_hash()[:10])
    for cap in (96, 192):
        arms = defaultdict(list)
        seconds = []
        for i, c in enumerate(rows[:20]):
            key = c["key"]
            path = root / f"{key}-{cap}.json"
            if not path.exists():
                start = perf_counter()
                with fixture(key, c["history"]) as (_, snap):
                    pair = compare(
                        cc,
                        snap,
                        c["query"],
                        512,
                        methods=("recent", "adaptive_v2"),
                        output=cap,
                        reverse=bool(i % 2),
                    )
                save(path, dict(pair=pair, elapsed=perf_counter() - start, source=source_hash()))
            data = read(path)
            if data["source"] != source_hash():
                raise ValueError("Pilot code changed. Use a new run.")
            seconds.append(data["elapsed"])
            for r in data["pair"]["trials"]:
                arms[r["strategy"]].append(
                    dict(
                        cap_hit=r.get("output") == cap,
                        proxy=f1(r.get("answer") or "", refs[key]),
                        ok=r["status"] == "ok",
                    )
                )
            print(cap, i + 1, round(data["elapsed"], 2), flush=True)
        output[cap] = dict(seconds=dist(seconds), arms=aggregate(arms))
        print(output[cap], flush=True)
    publish(destination(name), {"pilot-" + source_hash()[:10] + ".json": output})


def aggregate(arms):
    return {k: {key: dist(row[key] for row in vals) for key in vals[0]} for k, vals in arms.items()}


def sweep(name, cc, budget):
    from app.services.comparison import trial

    rows, meta = corpus(name, "dev", "controlled")
    labels = read(run_dir("corpus-" + name) / "labels.json")
    methods = {
        "recent": ("recent", ()),
        "adaptive": ("adaptive", ()),
        "no_routing": ("adaptive", ("routing",)),
        "recent_first": ("adaptive_v2", ("old_evidence",)),
        "adaptive_v2": ("adaptive_v2", ()),
        "whole_only": ("adaptive_v2", ("excerpts",)),
    }
    results = {}
    for i, c in enumerate(rows):
        key = c["key"]
        with fixture(key, c["history"]) as (_, snap):
            label = labels[key]
            for limit in dict.fromkeys([budget, 256, 1024]):
                group = results.setdefault(limit, defaultdict(list))
                for arm, (method, disabled) in methods.items():
                    r = trial(
                        cc,
                        snap,
                        c["query"],
                        method,
                        limit,
                        output=192,
                        generate=False,
                        options={"disabled": disabled},
                    )
                    metrics = score("", label, r["source"])
                    group[arm].append(
                        dict(
                            ok=r["status"] == "ok",
                            input=r.get("input"),
                            compile_ms=r.get("compile_ms"),
                            evidence=metrics["evidence_recall"],
                            stale=any(
                                matches(s["text"], [w]) for w in label["superseded"] for s in r["source"]
                            )
                            if label["superseded"]
                            else None,
                            last_reply=any(s["position"] == len(c["history"]) for s in r["source"])
                            if c["family"] == "reference"
                            else None,
                        )
                    )
        if i % 20 == 0:
            print("Controlled", i + 1, flush=True)
    export = {k: aggregate(v) for k, v in results.items()}
    publish(destination(name), {"development-" + source_hash()[:10] + ".json": export})
    for method, vals in export[budget].items():
        print(method, {k: round(v["mean"], 3) for k, v in vals.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="v2")
    p.add_argument("--split", choices=["dev"], default="dev")
    p.add_argument("--budget", type=int, default=512)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    cc, _ = startup()
    if args.pilot:
        pilots(args.corpus, cc)
    else:
        sweep(args.corpus, cc, args.budget)


if __name__ == "__main__":
    main()
