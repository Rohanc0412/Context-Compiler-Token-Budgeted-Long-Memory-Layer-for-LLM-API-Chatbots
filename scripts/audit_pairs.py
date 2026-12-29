"""Inspect paired runs offline. Export counts and averages only."""

import argparse
from collections import Counter, defaultdict

from scripts.experiments import read, run_dir
from scripts.study_files import destination, publish


def audit(root):
    manifest = read(root / "answers-manifest.json")
    keys = manifest["keys"]
    scores = {(s["key"], s["strategy"]): s for s in read(root / "answer-scores.json")}
    groups = defaultdict(Counter)
    if len(keys) != len(set(keys)) or len(scores) != 2 * len(keys):
        raise ValueError("Unmatched scores")
    for key in keys:
        pair = read(root / "answers" / (key + ".json"))
        a, b = pair["trials"]
        if (
            pair["key"] != key
            or a["snapshot"] != b["snapshot"]
            or a["strategy"] != "recent"
            or b["strategy"] != manifest["settings"]["opponent"]
        ):
            raise ValueError("Mismatched pair")
        n = len(read(root / "blind" / (key + ".json"))["history"])
        route = b.get("route")
        if route not in {
            "profile",
            "tasks",
            "schedule",
            "update",
            "summary",
            "personal",
            "recall",
            "followup",
            "general",
        }:
            route = "other"
        for group in ("all", "route_" + route, "history_one" if n == 2 else "history_multiple"):
            g = groups[group]
            g["pairs"] += 1
            if not pair["comparable"]:
                g["incomplete"] += 1
                continue
            g["same_prompt"] += a["prompt"] == b["prompt"]
            g["same_answer"] += a["answer"] == b["answer"]
            g["same_sources"] += [s["id"] for s in a["source"]] == [s["id"] for s in b["source"]]
            for label, r in [("recent", a), ("challenger", b)]:
                g[label + "_at_cap"] += r["output"] == r["output_limit"]
                g[label + "_missing_last"] += bool(n) and not any(s["position"] == n for s in r["source"])
            g["input_delta"] += b["input"] - a["input"]
            diff = scores[key, b["strategy"]]["proxy_f1"] - scores[key, a["strategy"]]["proxy_f1"]
            g["f1_delta"] += diff
            g["lower_overlap"] += diff < 0
    for g in groups.values():
        count = g["pairs"] - g["incomplete"]
        for field in ("input_delta", "f1_delta"):
            g["mean_" + field] = g.pop(field, 0) / count if count else None
    return dict(groups=groups, source=manifest["source"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default="frozen-v1")
    p.add_argument("--aggregate-only", action="store_true", required=True)
    args = p.parse_args()
    result = audit(run_dir(args.run_id))
    publish(destination(args.run_id), {"audit.json": result})
    print(result["groups"]["all"])
