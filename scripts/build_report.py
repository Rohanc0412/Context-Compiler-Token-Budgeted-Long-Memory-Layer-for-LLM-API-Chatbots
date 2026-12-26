"""Create a reproducible scorecard and an independent set of live prompts."""

import argparse
import gzip
import json
import random
from pathlib import Path

from scripts.paired import offline, tokenizer


def summarize(rows):
    if len(rows) != 5184 or len({(r["case"], r["method"], r["turns"], r["budget"]) for r in rows}) != 5184:
        raise ValueError("Expected exactly 5,184 distinct benchmark rows")
    result = {}
    for dimension in ("overall", "budget", "position", "turns", "paraphrase", "family"):
        groups = {}
        for r in rows:
            value = str(r.get(dimension, "all"))
            sub = groups.setdefault(value, {}).setdefault(
                r["method"],
                dict(
                    hits=0,
                    total=0,
                    unknown=0,
                    rejected=0,
                    stale=0,
                    corrections=0,
                    clean_hits=0,
                    violations=0,
                ),
            )
            sub["hits"] += int(bool(r["retained"]))
            sub["clean_hits"] += int(bool(r["retained"]) and not r["stale"])
            sub["total"] += int(r["answerable"])
            sub["unknown"] += int(not r["answerable"])
            sub["rejected"] += int(r["rejected"])
            sub["corrections"] += int(r["family"] == "correction")
            sub["stale"] += int(bool(r["stale"]))
            sub["violations"] += int((r["input_count"] or 0) > r["budget"])
        result[dimension] = groups
    return result


def pilot(counter):
    from app.services.paired_eval import run
    from app.services.scenarios import FAMILIES, POSITIONS, cases

    # Two different histories per family, one direct and one paraphrased.
    selected = {
        (family, POSITIONS[(n + j) % 3], str(j)) for n, family in enumerate(FAMILIES) for j in (0, 1)
    }

    def pick(case):
        return (case.family, case.position, case.key.split("/")[-1]) in selected

    labels = {c.key: c.answer for c in cases(100, seed=9301)}
    rows = [
        dict(case=r["case"], method=r["method"], prompt=r["prompt"], expected=labels[r["case"]])
        for r in run(counter, [100], [256], seed=9301, inspect=True, select=pick)
    ]
    rng = random.Random(9301)
    for i in range(0, len(rows), 4):
        group = rows[i : i + 4]
        rng.shuffle(group)
        rows[i : i + 4] = group
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=["python", "node"], default="python")
    parser.add_argument("--input", type=Path, default=Path("paired.jsonl"))
    args = parser.parse_args()
    offline()
    reports = Path("docs")
    reports.mkdir(exist_ok=True)
    (reports / "paired-rows.jsonl.gz").write_bytes(gzip.compress(args.input.read_bytes(), mtime=0))
    rows = list(map(json.loads, args.input.read_text(encoding="utf8").splitlines()))
    (reports / "paired-results.json").write_text(
        json.dumps(summarize(rows), indent=2) + "\n", encoding="utf8"
    )
    with tokenizer(args.encoder) as counter:
        (reports / "pilot-prompts.json").write_text(
            json.dumps(pilot(counter), indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    main()
