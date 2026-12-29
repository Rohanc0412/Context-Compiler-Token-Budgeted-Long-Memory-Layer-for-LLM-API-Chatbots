"""Offline development grid; never loads holdout examples for tuning."""

import argparse
from collections import defaultdict
from statistics import fmean

from scripts.evaluate_answers import corpus, references
from scripts.experiments import BASE, fixture, save, startup
from scripts.real_conversations import anchors, terms


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=int, default=125)
    p.add_argument("--corpus")
    p.add_argument("--split", choices=["dev"], default="dev")
    p.add_argument("--budget", type=int, default=512)
    args = p.parse_args()
    if args.corpus:
        from scripts.selector_study import sweep

        compiler, _ = startup()
        sweep(args.corpus, compiler, args.budget)
        return
    cases, meta = corpus("dev")
    refs = references(meta)
    cc, _ = startup()
    from app.services.comparison import trial

    arms = {f"r{r}-k{k}": dict(reserve=r / 100, depth=k) for r in (25, 50, 75) for k in (2, 4, 6)}
    arms.update(
        {
            "without-" + component: dict(disabled=[component])
            for component in ("routing", "recency", "dedup", "summary", "structured", "dense", "excerpts")
        }
    )
    arms["recent"] = {}
    scores = defaultdict(list)
    for i, c in enumerate(cases[: args.cases]):
        key = c["key"]
        with fixture(key, c["history"]) as (_, snap):
            for name, kw in arms.items():
                row = trial(
                    cc,
                    snap,
                    c["query"],
                    "recent" if name == "recent" else "adaptive",
                    output=96,
                    generate=False,
                    options=kw,
                )
                sources = {str(t.id): n for n, t in enumerate(snap.turns)}
                gold = anchors(c["history"], c["query"], refs[key])
                retained = {
                    word
                    for s in row["source"]
                    for word in terms(s["text"])
                    if word in gold and sources.get(s["id"]) == gold[word]
                }
                scores[name].append(
                    [len(retained) / len(gold) if gold else None, row.get("input", 0), row["status"]]
                )
        if (i + 1) % 25 == 0:
            print(i + 1, flush=True)
    result = {
        name: dict(
            eligible=sum(x[0] is not None for x in vals),
            retention=fmean(x[0] for x in vals if x[0] is not None),
            tokens=fmean(x[1] for x in vals),
            errors=sum(x[2] != "ok" for x in vals),
        )
        for name, vals in scores.items()
    }
    save(BASE / "development-grid.json", result)
    print("512-token development proxy only", result)


if __name__ == "__main__":
    main()
