"""Paired local ChatML benchmark. No hosted calls, writes only ignored trial rows."""

import argparse
import hashlib
import importlib.metadata
import os
import platform
from time import perf_counter

from scripts.evaluate_answers import check_manifest, clean_row, corpus, references
from scripts.experiments import MODEL, current, fixture, run_dir, save, source_hash, startup
from scripts.real_conversations import anchors, terms


def environment():
    import ctypes

    ram = None
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
        kib = ctypes.c_ulonglong()
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kib)):
            ram = round(kib.value / 1024 / 1024, 1)
    else:
        cpu = platform.processor()
    return dict(
        cpu=cpu,
        physical_gib=ram,
        platform=platform.system(),
        python=platform.python_version(),
        model="qwen2.5-1.5b-instruct Q4_K_M",
        threads=6,
        tokenizer="qwen2 ChatML from GGUF",
        gguf_sha256=hashlib.file_digest(MODEL.open("rb"), "sha256").hexdigest(),
        versions={k: importlib.metadata.version(k) for k in ["llama-cpp-python", "SQLAlchemy", "fastapi"]},
        concurrency=1,
        cache=False,
        temperature=0.25,
        seed=2718,
    )


def compile_case(cc, c, db, snap, budgets, reference, index, controls=True):
    from app.services.comparison import trial

    rows = []
    source = {str(t.id): n for n, t in enumerate(snap.turns)}
    gold = anchors(c["history"], c["query"], reference)
    methods = ["recent", "adaptive"]
    if controls:
        methods.extend(["current", "legacy10"])
    for budget in budgets:
        for method in methods[::-1] if index % 2 else methods:
            row = trial(
                cc,
                snap,
                c["query"],
                method,
                budget,
                output=96,
                generate=False,
                current=current(db, snap, c["query"], budget, 96),
            )
            kept = {
                w
                for s in row["source"]
                for w in terms(s["text"])
                if w in gold and source.get(s["id"]) == gold[w]
            }
            rows.append(
                dict(
                    key=c["key"],
                    source=c["source"],
                    group=c["group"],
                    anchors=len(gold),
                    retention=len(kept) / len(gold) if gold else None,
                    ranking_ms=row.get("audit", {}).get("ranking_ms"),
                    **clean_row(row),
                )
            )
    if controls:
        full = trial(cc, snap, c["query"], "full", 4000, output=96, generate=False)
        rows.append(dict(key=c["key"], source=c["source"], group=c["group"], **clean_row(full)))
    return rows


def scale(cc, root, repeats):
    from app.services.comparison import snapshot

    for turns in (20, 100, 1000):
        key = f"scale-{turns}"
        history = ["The launch codename is Periwinkle.", "Understood."]
        for n in range(1, turns):
            history.extend(
                [
                    f"Discuss archived invoice {n} for the training workshop.",
                    f"Invoice {n} covered supplies and travel.",
                ]
            )
        c = dict(key=key, history=history, group=key, source=key, query="What was the launch codename?")
        with fixture(key, history) as (db, snap):
            rows = []
            for i in range(10 + repeats):
                snap = snapshot(db, snap.user, snap.session)
                result = compile_case(cc, c, db, snap, [512], "Periwinkle", i, False)
                if i >= 10:
                    rows.extend(result)
        save(root / "scale" / (key + ".json"), rows)
        print("Scale", turns, repeats, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "holdout", "all"], default="all")
    p.add_argument("--run-id", default="frozen-v1")
    p.add_argument("--compile-only", action="store_true", required=True)
    p.add_argument("--budgets", type=int, nargs="+", default=[256, 512, 1024])
    p.add_argument("--stress", action="store_true")
    p.add_argument("--scale", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cases = []
    for split in ["dev", "holdout"] if args.split == "all" else [args.split]:
        sub, meta = corpus(split)
        cases += sub
    cases = cases[: args.limit]
    if not cases or min(args.budgets) < 1 or len(set(args.budgets)) != len(args.budgets):
        p.error("Invalid cases or budgets")
    refs = references(meta)
    root = run_dir(args.run_id)
    cc, cold = startup()
    print("Run", root, "cold ms", round(cold), flush=True)
    config = dict(
        environment=environment(),
        dataset=meta,
        source=source_hash(),
        keys=[c["key"] for c in cases],
        warmup=10,
        budgets=args.budgets,
        stress=args.stress,
        scale=args.scale,
        split=args.split,
    )
    check_manifest(root / "benchmark-manifest.json", config)
    save(root / "startup.json", dict(startup_ms=cold))
    start = perf_counter()
    for i, c in enumerate(cases):
        path = root / "compilation" / (c["key"] + ".json")
        if args.resume and path.exists() and i > 0:
            continue
        with fixture(c["key"], c["history"]) as (db, snap):
            limits = list(args.budgets)
            if args.stress and i < 125:
                limits = list(dict.fromkeys(limits + [2048, 3072]))
            if not i:
                for j in range(10):
                    compile_case(cc, c, db, snap, [512], refs[c["key"]], j)
            rows = compile_case(cc, c, db, snap, limits, refs[c["key"]], i)
            save(path, rows)
        if i % 50 == 0:
            print(i + 1, "of", len(cases), round(perf_counter() - start, 1), "s", flush=True)
    if args.scale:
        scale(cc, root, 100)
    print("Done", len(cases), flush=True)


if __name__ == "__main__":
    main()
