"""Locked v2 model-only experiment. Inference never reads reference text or labels."""

import argparse
import hashlib
import os
import random
from pathlib import Path
from time import monotonic

from scripts.experiments import MODEL, digest, fixture, read, run_dir, save, source_hash, startup
from scripts.prepare_memory_eval import corpus
from scripts.study_files import destination, publish


def freeze(run, name, output):
    cases, meta = corpus(name, "test")
    if not cases:
        raise ValueError("No test groups")
    code = {
        f: hashlib.sha256(Path("scripts", f + ".py").read_bytes()).hexdigest()
        for f in ("memory_study", "report_memory", "prepare_memory_eval", "review_answers")
    }
    protocol = dict(
        run=run,
        corpus=name,
        manifest=meta,
        source=source_hash(),
        code=code,
        primary="real_short",
        model=hashlib.file_digest(MODEL.open("rb"), "sha256").hexdigest(),
        budget=512,
        output=output,
        seed=2718,
        methods=["recent", "adaptive_v2"],
        mode="model-only",
        n=len(cases),
        order=digest([c["key"] for c in cases]),
        screen="Predeclared reference signal, no human screening",
        thresholds=dict(gain=0.05, savings=0.40, margin=-0.02, p95_ms=200),
        primary_metric="Paired independent primary reviewer pass. Unjudgeable excluded with count. Trial errors fail. No promotion without complete review.",
        inference="All cases once per arm. Alternate order. No interim tuning. Bootstrap by group, 2000 draws. Exact paired test.",
        secondary="Fictional phrase checks and reference overlap are diagnostic only.",
    )
    return protocol


def run(protocol, resume=False, minutes=235):
    start = monotonic()
    if protocol != freeze(protocol["run"], protocol["corpus"], protocol["output"]):
        raise ValueError("Freeze mismatch. Create a new version")
    if os.getenv("CC_ENCODER_PATH"):
        raise ValueError("Frozen experiment requires lexical-only mode")
    root = run_dir(protocol["run"])
    cases, _ = corpus(protocol["corpus"], "test")
    keys = [c["key"] for c in cases]
    manifest = dict(
        protocol=protocol, keys=keys, source=protocol["source"], settings=dict(opponent="adaptive_v2")
    )
    path = root / "answers-manifest.json"
    if path.exists():
        if not resume or manifest != read(path):
            raise ValueError("Run exists. Resume with identical inputs")
    else:
        save(path, manifest)
    cc, _ = startup()
    from app.services.comparison import compare, trial

    for i in range(10):
        with fixture("warmup", ["We picked Cedar.", "Understood."]) as (_, warm):
            for method in protocol["methods"]:
                trial(
                    cc,
                    warm,
                    "What did we pick?",
                    method,
                    protocol["budget"],
                    output=protocol["output"],
                    generate=False,
                )
    rng = random.Random(protocol["seed"] + 31)
    for i, c in enumerate(cases):
        if monotonic() - start > minutes * 60:
            print("Time checkpoint. Resume with identical protocol.", flush=True)
            return
        key = c["key"]
        target = root / "answers" / (key + ".json")
        reverse = rng.randrange(2)
        if (
            target.exists()
            and (root / "blind" / target.name).exists()
            and (root / "mapping" / target.name).exists()
        ):
            continue
        before = monotonic()
        if target.exists():
            pair = read(target)
        else:
            with fixture(key, c["history"]) as (_, snap):
                args = dict(output=protocol["output"], seed=protocol["seed"])
                pair = compare(
                    cc,
                    snap,
                    c["query"],
                    protocol["budget"],
                    methods=tuple(protocol["methods"]),
                    reverse=bool(i % 2),
                    **args,
                )
                full = trial(cc, snap, c["query"], "full", generate=False, **args)
                pair.update(
                    key=key,
                    group=c["group"],
                    source=c["source"],
                    family=c.get("family"),
                    full=full.get("input") if full["status"] == "ok" else None,
                    full_status=full["status"],
                )
            save(target, pair)
        a, b = pair["trials"][::-1] if reverse else pair["trials"]
        save(root / "mapping" / target.name, [a["strategy"], b["strategy"]])
        save(
            root / "blind" / target.name,
            dict(history=c["history"], query=c["query"], A=a["answer"], B=b["answer"], reviewers=[]),
        )
        print(i + 1, len(cases), c["source"], round(monotonic() - before, 2), "s", flush=True)
    save(
        root / "complete.json",
        dict(
            protocol=digest(protocol),
            hashes={k: digest(read(root / "answers" / (k + ".json"))) for k in keys},
        ),
    )
    print("Completed", len(cases), "pairs", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default="frozen-v2")
    p.add_argument("--corpus", default="v2")
    p.add_argument("--output", type=int, choices=[96, 192], required=True)
    args = p.parse_args()
    plan = freeze(args.run_id, args.corpus, args.output)
    publish(destination(args.corpus), {"protocol.json": plan})
    print("Locked", args.run_id, plan["n"], "cases", plan["source"])


if __name__ == "__main__":
    main()
