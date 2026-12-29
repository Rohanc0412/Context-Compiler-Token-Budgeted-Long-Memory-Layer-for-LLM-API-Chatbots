"""Generate paired offline answers and blinded review sheets. Never download inputs."""

import argparse
import hashlib
import random
import statistics
from pathlib import Path
from time import perf_counter

from app.services.answer_eval import f1, score, words
from scripts.experiments import (
    BASE,
    MODEL,
    current,
    digest,
    fixture,
    read,
    run_dir,
    save,
    source_hash,
    startup,
)


def corpus(split):
    root = BASE / "corpus"
    manifest = read(root / "manifest.json")
    inputs = read(root / "inputs.json")
    if digest(inputs) != manifest["inputs"]:
        raise ValueError("Input manifest mismatch")
    cases = [r for r in inputs if r["split"] == split]
    if not cases:
        raise ValueError("No cases in split")
    return cases, manifest


def references(meta):
    data = read(BASE / "corpus" / "references.json")
    if digest(data) != meta["references"]:
        raise ValueError("Reference manifest mismatch")
    return data


def check_manifest(path, value):
    if path.exists() and read(path) != value:
        raise SystemExit("Frozen experiment differs. Use a new run ID.")
    save(path, value)


def clean_row(row):
    return {
        k: v
        for k, v in row.items()
        if k not in {"source", "prompt", "answer", "audit", "dropped", "snapshot"}
    }


def evaluate(args):
    from scripts.real_conversations import anchors

    cases, manifest = corpus(args.split)
    root = run_dir(args.run_id)
    rng = random.Random(args.seed)
    rng.shuffle(cases)
    cases.sort(key=lambda c: c["source"] == "oasst1_short")
    cases = cases[: args.pairs]
    labels = read(Path(args.labels)) if args.labels else {}
    if args.labels and not all(c["key"] in labels for c in cases):
        raise SystemExit("Rubric file is missing cases")
    config = dict(
        dataset=manifest,
        seed=args.seed,
        source=source_hash(),
        settings=vars(args),
        labels=digest(labels),
        model=hashlib.file_digest(MODEL.open("rb"), "sha256").hexdigest(),
        keys=[c["key"] for c in cases],
        primary="proxy_f1" if not labels else "rubric_pass",
    )
    config["settings"] = dict(config["settings"])
    config["settings"].pop("resume")
    check_manifest(root / "answers-manifest.json", config)
    cc, cold = startup()
    from app.services.comparison import compare

    print("Run", root, "cold startup (ms)", round(cold), flush=True)
    durations = []
    for i, c in enumerate(cases):
        key = c["key"]
        path = root / "answers" / (key + ".json")
        if args.resume and path.exists():
            continue
        started = perf_counter()
        with fixture(key, c["history"]) as (db, snap):
            pair = compare(
                cc,
                snap,
                c["query"],
                args.budget,
                methods=("recent", args.opponent),
                output=args.output,
                seed=args.seed,
                reverse=bool(i % 2),
                mode=args.mode,
                current=current(db, snap, c["query"], args.budget, args.output),
            )
        # Keep references outside of the snapshot and selection path.
        save(path, dict(key=key, source=c["source"], group=c["group"], **pair))
        durations.append(perf_counter() - started)
        print(f"{i + 1}/{len(cases)} {c['source']} {durations[-1]:.2f}s", flush=True)
    refs = references(manifest)
    summary = []
    for c in cases:
        key = c["key"]
        pair = read(root / "answers" / (key + ".json"))
        blinded = list(pair["trials"])
        if rng.randrange(2):
            blinded.reverse()
        blind = root / "blind" / (key + ".json")
        if not blind.exists():
            save(
                blind,
                dict(
                    key=key,
                    history=c["history"],
                    query=c["query"],
                    A=blinded[0]["answer"],
                    B=blinded[1]["answer"],
                    reviewers=[],
                ),
            )
        save(root / "mapping" / (key + ".json"), [r["strategy"] for r in blinded])
        ref = refs[key]
        terms = anchors(c["history"], c["query"], ref)
        for r in pair["trials"]:
            answer = r["answer"] or ""
            proxy = len(set(terms) & set(words(answer))) / len(terms) if terms else None
            measured = score(answer, labels.get(key, {}), r["source"])
            if r["status"] != "ok" and key in labels:
                measured["rubric_pass"] = False
            summary.append(
                dict(
                    key=key,
                    group=c["group"],
                    source=c["source"],
                    proxy_f1=f1(answer, ref),
                    reused_words=proxy,
                    **measured,
                    **clean_row(r),
                )
            )
    save(root / "answer-scores.json", summary)
    if durations:
        median = statistics.median(durations)
        print(
            "Median seconds per pair",
            round(median, 2),
            "100 pairs estimated minutes",
            round(median * 100 / 60, 1),
        )
    print("Completed", len(summary), "trials. Blind review available in", root / "blind")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default="frozen-v1")
    p.add_argument("--split", choices=["dev", "holdout"], default="dev")
    p.add_argument("--pairs", type=int, default=100)
    p.add_argument("--budget", type=int, default=512)
    p.add_argument("--output", type=int, default=96)
    p.add_argument("--seed", type=int, default=2718)
    p.add_argument("--opponent", choices=["adaptive", "current", "legacy10", "full"], default="adaptive")
    p.add_argument("--mode", choices=["application", "model-only"], default="model-only")
    p.add_argument("--labels")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--protocol", help="Use a frozen v2 study protocol")
    p.add_argument("--minutes", type=int, default=235)
    args = p.parse_args()
    if args.protocol:
        from scripts.memory_study import run

        if not 1 <= args.minutes <= 235:
            p.error("Use a session of 1 to 235 minutes")
        run(read(Path(args.protocol)), args.resume, args.minutes)
        return
    del args.protocol, args.minutes
    if args.pairs < 1 or not 1 <= args.output <= 1024:
        p.error("Specify positive pairs and an output cap from 1 to 1024")
    evaluate(args)


if __name__ == "__main__":
    main()
