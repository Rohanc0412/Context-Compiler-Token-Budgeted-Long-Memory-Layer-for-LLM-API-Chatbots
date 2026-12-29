"""Aggregate offline v2 results without exposing private text, identifiers or reviewer notes."""

import argparse
import math
from collections import Counter, defaultdict
from statistics import fmean

from app.services.answer_eval import bootstrap, f1, matches, score
from scripts.experiments import digest, read, run_dir
from scripts.report_chat import dist, reviews
from scripts.review_answers import votes
from scripts.study_files import destination, publish


def exact(wins, losses):
    n = wins + losses
    return min(1, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n) if n else 1.0


def binary(pairs):
    counts = Counter((a, b) for _, a, b in pairs)
    wins = counts[False, True]
    losses = counts[True, False]
    return dict(
        n=len(pairs),
        wins=wins,
        losses=losses,
        both_pass=counts[True, True],
        both_fail=counts[False, False],
        recent=fmean(a for _, a, b in pairs) if pairs else None,
        challenger=fmean(b for _, a, b in pairs) if pairs else None,
        delta=bootstrap([(k, int(b) - int(a)) for k, a, b in pairs]),
        exact_p=exact(wins, losses),
    )


def sample_plan(n):
    # Illustrative win/loss probabilities 12.5% and 7.5%, independent groups.
    import random

    rng = random.Random(2718)
    hits = 0
    for _ in range(2000):
        change = [rng.random() for _ in range(n)]
        w = sum(x < 0.125 for x in change)
        losses = sum(0.125 <= x < 0.20 for x in change)
        hits += (w - losses) / n >= 0.05 and exact(w, losses) < 0.05
    return dict(n=n, assumed_discordance=0.2, assumed_gain=0.05, simulated_exact_and_gain=hits / 2000)


def analyze(rows):
    scores = defaultdict(list)
    changes = []
    labels = []
    independent = []
    compared = []
    counts = Counter()
    for pair in rows:
        group = pair["group"]
        a, b = pair["trials"]
        counts["same_prompt"] += bool(a.get("prompt") and a.get("prompt") == b.get("prompt"))
        if pair["comparable"]:
            compared.append((a["input"], b["input"], pair["full"]))
        for t in [a, b]:
            if t["status"] == "ok" and t["input"] > t["effective"]:
                raise ValueError("Overflow")
            counts[t["strategy"] + "_" + t["status"]] += 1
        if pair["ref"] is not None:
            changes.append((group, b["proxy"] - a["proxy"]))
        if pair["label"]:
            labels.append((group, a["phrase"], b["phrase"]))
        if pair["human"] is not None:
            independent.append((group, a["human"], b["human"]))
        for t in [a, b]:
            for k in (
                "input",
                "output",
                "compile_ms",
                "generation_ms",
                "queue_ms",
                "total_ms",
                "proxy",
                "evidence",
                "stale_prompt",
                "at_cap",
                "abstain",
                "unsupported",
                "last_reply",
            ):
                scores[t["strategy"] + "_" + k].append(t.get(k))
    full = [(r, b, f) for r, b, f in compared if f]

    def savings(data, i):
        return 1 - sum(x[1] for x in data) / sum(x[i] for x in data) if data else None

    return dict(
        n=len(rows),
        status=counts,
        comparable=len(compared),
        full_fits=len(full),
        savings_recent=savings(compared, 0),
        savings_full=savings(full, 2),
        savings_recent_when_full_fits=savings(full, 0),
        proxy_delta=bootstrap(changes),
        phrase=binary(labels),
        independent=binary(independent),
        metrics={k: dist(v) for k, v in scores.items() if any(x is not None for x in v)},
    )


def report(root):
    m = read(root / "answers-manifest.json")
    protocol = m["protocol"]
    complete = read(root / "complete.json")
    if complete["protocol"] != digest(protocol) or digest(m["keys"]) != protocol["order"]:
        raise ValueError("Protocol mismatch")
    base = run_dir("corpus-" + protocol["corpus"])

    def checked(field):
        data = read(base / (field + ".json"))
        if digest(data) != protocol["manifest"][field]:
            raise ValueError("Frozen data changed")
        return data

    refs, labels = checked("references"), checked("labels")
    cases = {c["key"]: c for c in checked("inputs") if c["split"] == "test"}
    groups = defaultdict(list)
    for key in m["keys"]:
        c = cases[key]
        path = key + ".json"
        pair = read(root / "answers" / path)
        if digest(pair) != complete["hashes"][key] or pair["key"] != key:
            raise ValueError("Corrupt pair")
        mapping = read(root / "mapping" / path)
        blind = read(root / "blind" / path)
        if (
            sorted(mapping) != sorted(protocol["methods"])
            or blind["history"] != c["history"]
            or blind["query"] != c["query"]
        ):
            raise ValueError("Blind assignment mismatch")
        primary = next((v for v in votes(root, key) if v["slot"] == "primary"), None)
        if primary and primary["choice"] == "unjudgeable":
            primary = None
        ref, label = refs.get(key), labels.get(key)
        pair.update(ref=ref, label=label, human=primary)
        for t in pair["trials"]:
            side = "AB"[mapping.index(t["strategy"])]
            if blind[side] != t["answer"]:
                raise ValueError("Changed review output")
            ok = t["status"] == "ok"
            answer = t["answer"] or ""
            values = score(answer, label or {}, t["source"])
            t.update(
                proxy=f1(answer, ref) if ref is not None else None,
                phrase=bool(ok and values["rubric_pass"]),
                abstain=values["abstains"],
                evidence=values["evidence_recall"],
                at_cap=ok and t["output"] == t["output_limit"],
                last_reply=any(s["position"] == len(c["history"]) for s in t["source"]),
            )
            if label and label["superseded"]:
                t["stale_prompt"] = any(
                    matches(s["text"], [v]) for v in label["superseded"] for s in t["source"]
                )
            if primary:
                grade = primary[side]
                t.update(
                    human=bool(ok and grade["correct"] and not grade["unsupported"] and not grade["stale"]),
                    unsupported=grade["unsupported"],
                )
        groups[c["source"]].append(pair)
        if c.get("family"):
            groups["fixture_" + c["family"]].append(pair)
            groups["pairs_" + str(len(c["history"]) // 2)].append(pair)
    result = {k: analyze(v) for k, v in groups.items()}
    main = result[protocol["primary"]]
    rated = main["independent"]
    ci = rated["delta"]["ci95"]
    complete = bool(ci and rated["n"] == main["n"])
    return dict(
        source=protocol["source"],
        groups=result,
        review=reviews(root, m["keys"]),
        power=sample_plan(main["n"]),
        quality_gate=bool(complete and ci[0] > 0 and rated["delta"]["mean"] >= 0.05),
        efficiency_gate=bool(complete and ci[0] > -0.02 and (main["savings_full"] or 0) >= 0.4),
        default="current",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="frozen-v2")
    p.add_argument("--out")
    args = p.parse_args()
    result = report(run_dir(args.run_id))
    publish(destination(args.run_id, args.out), {"results.json": result})
    for k, g in result["groups"].items():
        print(k, g["n"], g["phrase"]["wins"], g["phrase"]["losses"], g["independent"]["n"])


if __name__ == "__main__":
    main()
