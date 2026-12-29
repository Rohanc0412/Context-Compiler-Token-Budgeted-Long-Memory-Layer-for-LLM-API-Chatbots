"""Prepare grouped offline inputs independently of scoring references."""

import argparse
import gzip
import json
import random
import re
from collections import Counter, defaultdict

from app.services.redaction import redact
from scripts.experiments import BASE, digest, read, save
from scripts.real_conversations import OASST, SAMPLES, TREES, WILD, oasst


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def unique(rows):
    # Keep the known development item first. Discard duplicates across every split.
    # Index token shingles for candidates, then check Jaccard on openings and full histories.
    indices = [defaultdict(set), defaultdict(set)]
    accepted = []
    for source, messages, split in rows:
        keys = []
        duplicate = False
        for text, index in zip([messages[0], " ".join(messages[:-1])], indices):
            words = tokens(text)
            n = min(4, len(words))
            grams = {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}
            hits = Counter(k for gram in grams for k in index[gram])
            for k, count in hits.items():
                if count / (len(grams) + k[1] - count) >= 0.80:
                    duplicate = True
                    break
            keys.append(grams)
        if duplicate:
            continue
        for grams, index in zip(keys, indices):
            for gram in grams:
                index[gram].add((len(accepted), len(grams)))
        accepted.append((source, messages, split))
    return accepted


def prepare(target, seed):
    if not SAMPLES.exists() or not TREES.exists():
        raise SystemExit("Missing cached public conversations. Offline preparation stopped.")
    dev = json.loads(gzip.decompress(SAMPLES.read_bytes()))
    old = [(name, texts, "dev") for name, items in dev.items() for texts in items]
    more = []
    for chain in oasst():
        if not 4 <= len(chain) <= 64 or len(chain) % 2 or len(chain[-2][1]) > 500:
            continue
        if any(
            len(t) > 10000 or not t.strip() or role != ("user", "assistant")[i % 2]
            for i, (role, t) in enumerate(chain)
        ):
            continue
        texts = [redact(t.strip()) for _, t in chain]
        more.append(("oasst1" if len(chain) >= 6 else "oasst1_short", texts, "holdout"))
    random.Random(seed).shuffle(more)
    more.sort(key=lambda x: x[0] == "oasst1_short")
    inputs = []
    references = {}
    for name, texts, split in unique(old + more)[:target]:
        key = digest([name, texts[:-1]])[:20]
        inputs.append(
            dict(key=key, group=key, source=name, split=split, history=texts[:-2], query=texts[-2])
        )
        references[key] = texts[-1]
    return inputs, references


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true", help="Always offline")
    p.add_argument("--target", type=int, default=1000)
    p.add_argument("--seed", type=int, default=2718)
    args = p.parse_args()
    if args.target < 128:
        p.error("Keep at least the original development pool")
    cases, refs = prepare(args.target, args.seed)
    manifest = dict(
        n=len(cases),
        target=args.target,
        seed=args.seed,
        inputs=digest(cases),
        references=digest(refs),
        sources=dict(Counter(row["source"] + "/" + row["split"] for row in cases)),
        revisions={"oasst1": OASST, "wildchat": WILD},
        version="offline-v1",
    )
    root = BASE / "corpus"
    if (root / "manifest.json").exists() and read(root / "manifest.json") != manifest:
        raise SystemExit("Existing corpus differs. Archive it before creating a new manifest.")
    save(root / "inputs.json", cases)
    save(root / "references.json", refs)
    save(root / "manifest.json", manifest)
    print("Offline dataset", root, manifest["sources"], len(cases), "/", args.target)
    if len(cases) < args.target:
        print("Cache exhausted. No repeated cases or extra downloads.")


if __name__ == "__main__":
    main()
