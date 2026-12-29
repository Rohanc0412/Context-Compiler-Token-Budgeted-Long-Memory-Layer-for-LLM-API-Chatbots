"""Offline conversation replay. Download separately using scripts.local_assets datasets."""

import gzip
import hashlib
import json
import re
import statistics
from dataclasses import dataclass, replace
from pathlib import Path

import httpx

from app.services.redaction import redact
from scripts.local_assets import CACHE, OASST, TREES, WILD

SAMPLES = CACHE / "replay.json.gz"
METHODS = ("recent", "structured", "lexical", "combined")
LIMITS = (256, 512, 1024)
REPORT = Path(__file__).resolve().parents[1] / "docs" / "real-results.json"


def branches(node):
    if (
        node.get("deleted")
        or node.get("synthetic")
        or node.get("lang") != "en"
        or not node.get("review_result")
        or not node.get("text")
    ):
        return
    if any(
        (node.get("labels") or {}).get(name, {}).get("value", 0) > 0
        for name in ("pii", "hate_speech", "sexual_content", "spam", "not_appropriate", "violence")
    ):
        return
    entry = ("user" if node["role"] == "prompter" else node["role"], node["text"])
    if entry[0] == "assistant":
        yield [entry]
    for child in node.get("replies", []):
        for branch in branches(child):
            yield [entry] + branch


def oasst():
    with gzip.open(TREES, "rt", encoding="utf8") as stream:
        for line in stream:
            root = json.loads(line)["prompt"]
            yield max(branches(root), key=len, default=[])


def wild():
    for offset in range(0, 3000, 100):
        url = (
            "https://datasets-server.huggingface.co/rows?dataset=allenai%2FWildChat-1M"
            f"&config=default&split=train&offset={offset}&length=100"
        )
        response = httpx.get(url, timeout=45)
        response.raise_for_status()
        if response.headers.get("X-Revision") != WILD:
            raise ValueError("Dataset revision changed. Review the sample before updating.")
        for item in response.json()["rows"]:
            row = item["row"]
            if (
                row["language"] != "English"
                or row["toxic"]
                or row["redacted"]
                or item.get("truncated_cells")
            ):
                continue
            if any(m.get("toxic") or m.get("redacted") for m in row["conversation"]):
                continue
            yield [(m["role"], m["content"]) for m in row["conversation"]]


def sample(stream, size):
    selected = []
    seen = set()
    for messages in stream:
        if not 6 <= len(messages) <= 64 or len(messages) % 2:
            continue
        if any(
            role != ("assistant" if i % 2 else "user")
            or not isinstance(text, str)
            or not text.strip()
            or len(text) > 10000
            for i, (role, text) in enumerate(messages)
        ):
            continue
        if len(messages[-2][1]) > 500:
            continue
        clean = [redact(text.strip()) for _, text in messages]
        if clean[0] in seen:
            continue
        seen.add(clean[0])
        selected.append(clean)
        if len(selected) == size:
            return selected
    raise ValueError(f"Only {len(selected)} eligible conversations")


def fetch_samples():
    data = {"wildchat": sample(wild(), 96), "oasst1": sample(oasst(), 32)}
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    SAMPLES.write_bytes(gzip.compress(payload, mtime=0))
    print("Prepared", sum(map(len, data.values())), "conversations for local replay")


@dataclass
class Replay:
    key: str
    prior: list
    question: str
    target: int = 0

    @property
    def turns(self):
        return len(self.prior) // 2

    def dialogue(self):
        return zip(self.prior[::2], self.prior[1::2])


def terms(text):
    return set(re.findall(r"\b[a-z]{7,}\b", text.casefold()))


def anchors(prior, question, answer):
    # Only words that can be attributed to a single earlier message.
    unique = {}
    for i, text in enumerate(prior):
        for word in terms(text):
            unique[word] = i if word not in unique else None
    return {w: unique[w] for w in terms(answer) - terms(question) if unique.get(w) is not None}


def replay(name, index, messages, counter):
    from sqlalchemy.orm import Session

    from app.db import models
    from app.db.session import Base, make_engine
    from app.services.compiler import BudgetError, ContextCompiler
    from app.services.paired_eval import prepare

    case = Replay(f"{name}/{index}", messages[:-2], messages[-2])
    engine = make_engine("sqlite:///:memory:")
    compiler = ContextCompiler(counter)
    try:
        Base.metadata.create_all(engine)
        with Session(engine, expire_on_commit=False) as session:
            data, _ = prepare(session, case)
            events = session.query(models.Event).order_by(models.Event.created_at).all()
            assert len(events) == len(case.prior)
            source = anchors(case.prior, case.question, messages[-1])
            for budget in LIMITS:
                for method in METHODS:
                    payload = replace(
                        data,
                        input_budget_tokens=budget,
                        retrieved_chunks=data.retrieved_chunks if method in ("lexical", "combined") else [],
                        structured_memories=data.structured_memories
                        if method in ("structured", "combined")
                        else [],
                    )
                    row = dict(
                        sample=index, budget=budget, method=method, turns=case.turns, anchors=len(source)
                    )
                    try:
                        trace = compiler.assemble(payload)
                    except BudgetError:
                        yield dict(row, rejected=True, retained=0, count=None)
                        continue
                    count = counter.count(trace.compiled_prompt)
                    if count != trace.total_input_tokens or count > budget:
                        raise RuntimeError("Prompt accounting mismatch")
                    ids = trace.included_ids
                    included = set(ids["recent_event_ids"] + ids["retrieved_chunk_ids"])
                    # prepare() gives each chunk the same UUID as its source event.
                    selected = {str(e.id): terms(e.text) for e in events if str(e.id) in included}
                    for memory in payload.structured_memories:
                        if str(memory.memory_id) in ids["memory_ids"]:
                            for origin in memory.source_event_ids:
                                selected.setdefault(str(origin), set()).update(
                                    terms(memory.value_json["text"])
                                )
                    retained = sum(w in selected.get(str(events[i].id), set()) for w, i in source.items())
                    yield dict(row, rejected=False, retained=retained, count=count)
    finally:
        engine.dispose()


def summarize(rows):
    groups = []
    for budget in LIMITS:
        for method in METHODS:
            subset = [r for r in rows if r["budget"] == budget and r["method"] == method]
            scores = [r["retained"] / r["anchors"] for r in subset if r["anchors"]]
            counts = [r["count"] for r in subset if not r["rejected"]]
            groups.append(
                dict(
                    budget=budget,
                    method=method,
                    eligible=len(scores),
                    rejected=len(subset) - len(counts),
                    mean_retention=statistics.mean(scores) if scores else None,
                    mean_input=statistics.mean(counts) if counts else None,
                )
            )
    return groups


def main():
    from scripts.paired import offline

    offline()
    from app.services.compiler import ExactTokenCounter

    if not SAMPLES.exists():
        raise SystemExit("First run python -m scripts.local_assets datasets")
    counter = ExactTokenCounter()
    payload = gzip.decompress(SAMPLES.read_bytes())
    result = dict(
        version=1, unit=counter.unit, sample_sha256=hashlib.sha256(payload).hexdigest(), datasets={}
    )
    for name, items in json.loads(payload).items():
        rows = [r for i, messages in enumerate(items) for r in replay(name, i, messages, counter)]
        result["datasets"][name] = dict(
            revision=WILD if name == "wildchat" else OASST,
            conversations=len(items),
            comparisons=len(rows),
            summary=summarize(rows),
            rows=rows,
        )
        print(name, len(rows), "compilations")
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
