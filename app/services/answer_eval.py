"""Reference proxies, optional objective rubrics and paired group bootstrap."""

import random
import re
import statistics
import unicodedata
from collections import Counter, defaultdict


def words(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"(\d+)(?=am\b|pm\b|kg\b|km\b)", r"\1 ", text)
    text = re.sub(r"\b(\d{1,2}):00\s*(am|pm)\b", r"\1 \2", text)
    return re.findall(r"\w+(?:[.']\w+)*", text)


def f1(answer, reference):
    left, right = Counter(words(answer)), Counter(words(reference))
    return 2 * sum((left & right).values()) / max(1, sum(left.values()) + sum(right.values()))


def matches(text, aliases):
    normalized = " " + " ".join(words(text)) + " "
    for alias in aliases:
        key = " " + " ".join(words(alias)) + " "
        for match in re.finditer(re.escape(key), normalized):
            before = normalized[: match.start()].split()[-4:]
            if not set(before) & {
                "not",
                "never",
                "isn't",
                "wasn't",
                "no",
                "cancelled",
                "incorrect",
                "wrong",
                "instead",
            }:
                return True
    return False


def score(answer, label, source):
    """Conservative phrase rubric. Free-form correctness requires independent review."""
    value = answer or ""
    abstains = bool(
        re.search(
            r"\b(unknown|not (?:specified|provided|known|shared|given|mentioned)|(?:do not|don't|cannot) (?:know|tell|have)|no information|haven't (?:shared|provided))\b",
            value,
            re.I,
        )
    )
    stale = any(matches(value, [x]) for x in label.get("superseded", []))
    required = label.get("required", [])
    evidence = [
        any(row["id"] in item["sources"] and matches(row["text"], item["aliases"]) for row in source)
        for item in required
    ]
    hits = [matches(value, item["aliases"]) for item in required]
    forbidden = any(matches(value, [x]) for x in label.get("forbidden", []))
    if label.get("unknown"):
        passed = abstains and not forbidden and not stale and not re.search(r"\d", value)
    elif required:
        passed = all(hits) and not stale and not forbidden and not abstains
    else:
        passed = None
    return dict(
        rubric_pass=passed,
        stale=stale,
        abstains=abstains,
        evidence_recall=sum(evidence) / len(evidence) if evidence else None,
    )


def bootstrap(deltas, seed=2718, reps=2000):
    """Average within each conversation before resampling independent groups."""
    by_group = defaultdict(list)
    for group, value in deltas:
        if value is not None:
            by_group[group].append(value)
    values = [statistics.fmean(row) for row in by_group.values()]
    if not values:
        return dict(n=0, mean=None, ci95=None)
    ci = None
    if len(values) >= 2:
        rng = random.Random(seed)
        samples = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(reps))
        ci = [samples[int(0.025 * reps)], samples[int(0.975 * reps) - 1]]
    return dict(n=len(values), mean=statistics.fmean(values), ci95=ci)
