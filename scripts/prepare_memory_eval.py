"""Freeze separate private v2 inputs, references and labels without loading a model."""

import argparse
import random
import re
from collections import Counter
from pathlib import Path

from app.services.redaction import redact
from scripts.experiments import BASE, digest, event_id, read, run_dir, save
from scripts.prepare_answer_eval import prepare, unique
from scripts.study_files import destination, publish

FAMILIES = ("distant", "correction", "owners", "tasks", "reference", "unknown")
NAMES = (
    "Olive",
    "Juniper",
    "Cobalt",
    "Saffron",
    "Indigo",
    "Magnolia",
    "Lavender",
    "Garnet",
    "Jasmine",
    "Crimson",
)
PEOPLE = ("Amina", "Liam", "Sam", "Noor", "James", "Sofia", "Gina", "Ben", "Ravi", "Mia")
ROOMS = ("Lyon", "Bristol", "Austin", "Berlin", "Madrid", "Vienna", "Toronto", "Delhi", "Seoul", "Oslo")
OBJECTS = ("table", "desk", "lamp", "carpet", "shelf", "mirror", "cabinet", "printer", "sofa", "clock")


def synthetic():
    for length in (4, 12, 32, 64):
        for family in FAMILIES:
            for i in range(10):
                name, owner, city, item = NAMES[i], PEOPLE[i], ROOMS[i], OBJECTS[i]
                dev = i < 5
                other = PEOPLE[(i + 1) % 5 + (0 if dev else 5)]
                old = ROOMS[(i + 2) % 5 + (0 if dev else 5)]
                key = f"fixture-{family}-{length}-{i}"
                history = []
                rng = random.Random(key)
                for j in range(length):
                    obj = rng.choice(OBJECTS[:5] if dev else OBJECTS[5:])
                    if dev:
                        history.extend(
                            [
                                f"Can we move the {obj} to storage area {j + 1}?",
                                f"Check the label in area {j + 1} before moving the {obj} to storage.",
                            ]
                        )
                    else:
                        history.extend(
                            [
                                f"Please include a {obj} on floor {j + 1} in the inventory.",
                                f"I suggest noting the condition and location of the {obj} on floor {j + 1}.",
                            ]
                        )
                pos = (0, length // 2, length - 2)[(i + length) % 3] * 2
                last = 2 * (length - 1)
                required = []
                stale = []
                forbidden = []

                def fact(at, word):
                    required.append(dict(sources=[str(event_id(key, at))], aliases=[word]))

                if family == "distant":
                    history[pos] = (
                        f"Our launch codename is {name}."
                        if dev
                        else f"We chose {name} as the launch codename."
                    )
                    q = (
                        "What was our launch codename?"
                        if dev
                        else "Remind me of the codename we chose for launch."
                    )
                    fact(pos, name)
                elif family == "correction":
                    history[0] = f"My design review is scheduled for Friday in {old}."
                    pos = max(2, pos)
                    history[pos] = (
                        f"My design review has been rescheduled to Tuesday in {city}."
                        if dev
                        else f"My design review is rescheduled for Tuesday in {city}."
                    )
                    q = (
                        "When and where is my design review?"
                        if dev
                        else "What day and location is my design review now?"
                    )
                    fact(pos, "Tuesday")
                    fact(pos, city)
                    stale = ["Friday", old]
                elif family == "owners":
                    history[pos] = (
                        f"{owner} owns the {name} project."
                        if dev
                        else f"Responsibility for the {name} project belongs to {owner}."
                    )
                    history[last] = (
                        f"{other} owns the Orion project."
                        if dev
                        else f"The Orion project belongs to {other}."
                    )
                    q = (
                        f"Who owns the {name} project?"
                        if dev
                        else f"Who was assigned to the {name} project?"
                    )
                    fact(pos, owner)
                    forbidden = [other]
                elif family == "tasks":
                    history[0] = "Task: Prepare slides."
                    pos = max(2, pos)
                    history[pos] = f"Task: Inspect the {item}." if dev else f"Task: Repair the {item}."
                    history[last] = "Done: Prepare slides."
                    q = "What tasks are still pending?" if dev else "Which tasks are open?"
                    fact(pos, item)
                    stale = ["slides"]
                elif family == "reference":
                    history[last] = (
                        "Write a heading for our trip." if dev else "Suggest a headline for our team visit."
                    )
                    history[last + 1] = (
                        f"A weekend in {city} for everyone"
                        if dev
                        else f"An unforgettable team adventure in {city}"
                    )
                    q = (
                        "Make that shorter. Keep the city."
                        if dev
                        else "Rewrite the previous heading in three words including the city."
                    )
                    fact(last + 1, city)
                else:
                    history[pos] = (
                        f"The gallery in {city} has blue walls."
                        if dev
                        else f"We visited a gallery near {city}."
                    )
                    q = (
                        "What is the gallery street address? Say unknown if absent."
                        if dev
                        else "What street number did I give for the gallery? Reply unknown if missing."
                    )
                for j in range(0, len(history), 2):
                    if not history[j].startswith(("Can we", "Please include")) and not (
                        family == "reference" and j == last
                    ):
                        history[j + 1] = "Understood." if dev else "Thanks for the update."
                yield (
                    dict(
                        key=key,
                        group=key,
                        split="dev" if dev else "test",
                        source="controlled",
                        family=family,
                        history=history,
                        query=q,
                    ),
                    dict(
                        required=required,
                        unknown=family == "unknown",
                        superseded=stale,
                        forbidden=forbidden,
                    ),
                )


def screen(query):
    if re.search(
        r"\b(?:that|those|it|them|this|these|above|previous|your answer|rewrite|shorter|another|continue|more|elaborate|instead|again|expand|same|further)\b",
        query,
        re.I,
    ):
        return "reference_signal"
    if len(query.split()) < 7:
        return "ambiguous"
    return "no_signal"


def imported(path, prior):
    if not path:
        return []
    p = Path(path).resolve()
    if p.suffix != ".json" or not p.is_relative_to((BASE / "imports").resolve()):
        raise ValueError("Use an authorized JSON export in .local/experiments/imports")
    known = [("prior", r["history"] + [r["query"], ""], "old") for r in prior]
    extra = []
    for row in read(p):
        if row.get("authorized") is not True or not row.get("provenance") or not row.get("group"):
            raise ValueError("Missing authorization, provenance or group")
        hist = row["messages"]
        if (
            len(hist) < 16
            or len(hist) % 2
            or any(
                m["role"] != ("user", "assistant")[i % 2] or m.get("visible") is not True
                for i, m in enumerate(hist)
            )
        ):
            raise ValueError("Expected eight or more visible pairs")
        msgs = [redact(t.strip()) for t in [*[m["text"] for m in hist], row["query"], row["reference"]]]
        if any(not t or len(t) > 10000 for t in msgs):
            raise ValueError("Invalid message")
        extra.append((digest([row["provenance"], row["group"]]), msgs, "test"))
    groups = set()
    result = []
    for group, msgs, split in unique(known + extra):
        if split == "test" and group not in groups:
            groups.add(group)
            result.append(
                (
                    dict(
                        key=digest(msgs[:-1])[:20],
                        group=group,
                        history=msgs[:-2],
                        query=msgs[-2],
                        source="real_long",
                        split="test",
                    ),
                    msgs[-1],
                )
            )
    return result


def build(seed, extra=None):
    frozen = read(BASE / "corpus/inputs.json")
    pool, refs = prepare(100000, seed)
    if pool[: len(frozen)] != frozen:
        raise ValueError("v1 corpus or seed changed")
    new = pool[len(frozen) :]
    rng = random.Random(seed)
    rng.shuffle(new)
    counter = Counter()
    inputs = []
    references = {}
    labels = {}
    reserved = 0
    for row in new:
        flag = screen(row["query"])
        counter[flag] += 1
        if flag == "reference_signal" and reserved < 300:
            split = "test"
            reserved += 1
        else:
            split = "dev"
        inputs.append(dict(row, split=split, source="real_short", screen=flag))
        references[row["key"]] = refs[row["key"]]
    for row, ref in imported(extra, pool):
        inputs.append(row)
        references[row["key"]] = ref
    for row, label in synthetic():
        inputs.append(row)
        labels[row["key"]] = label
    assert len({x["group"] for x in inputs}) == len(inputs) == len({x["key"] for x in inputs})
    meta = dict(
        seed=seed,
        screen=dict(counter),
        groups=dict(Counter(r["source"] + "/" + r["split"] for r in inputs)),
        inputs=digest(inputs),
        labels=digest(labels),
        references=digest(references),
        parent=digest(frozen),
        import_digest=digest(read(extra)) if extra else None,
    )
    return inputs, labels, references, meta


def corpus(name, split, track=None):
    root = run_dir("corpus-" + name)
    meta = read(root / "manifest.json")
    inputs = read(root / "inputs.json")
    if digest(inputs) != meta["inputs"]:
        raise ValueError("Corpus changed")
    return [x for x in inputs if x["split"] == split and (track is None or x["source"] == track)], meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", default="v2")
    p.add_argument("--offline", required=True, action="store_true")
    p.add_argument("--seed", type=int, default=2718)
    p.add_argument("--import-file")
    args = p.parse_args()
    root = run_dir("corpus-" + args.corpus)
    inputs, labels, refs, meta = build(args.seed, args.import_file)
    for name, data in [("inputs", inputs), ("labels", labels), ("references", refs), ("manifest", meta)]:
        path = root / (name + ".json")
        if path.exists() and read(path) != data:
            raise ValueError("Use a new corpus name")
        if not path.exists():
            save(path, data)
    publish(destination(args.corpus), {"corpus.json": meta})
    print(meta["screen"], meta["groups"])


if __name__ == "__main__":
    main()
