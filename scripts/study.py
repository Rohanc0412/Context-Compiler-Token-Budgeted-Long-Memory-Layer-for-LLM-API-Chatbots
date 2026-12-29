"""Held-out paired trial. Uses local embeddings computed in a separate, offline environment."""

import argparse
import gzip
import json
import os
import platform
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from scripts.paired import offline

offline()
from app.db import models as m
from app.db.session import Base, make_engine
from app.services.compiler import BudgetError, ContextCompiler, ExactTokenCounter, Item
from app.services.heldout import SEED, VERSION, holdout
from app.services.local_vectors import LocalVectors
from app.services.paired_eval import prepare
from app.services.retrieval import RetrievalService, fuse
from app.services.summary import SummaryService
from app.services.visibility import active

METHODS = ("recent", "summary", "lexical", "dense", "fusion", "fusion_memory")
BUDGETS = (128, 256, 512)
LENGTHS = (20, 100, 1000)


class Vectors:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            if str(data["model"]) != LocalVectors.model or str(data["version"]) != VERSION:
                raise ValueError("Expected pinned held-out vectors")
            self.docs = dict(zip(data["texts"], data["vectors"]))
            self.queries = dict(zip(data["questions"], data["q"]))

    def rank(self, db, query):
        pairs = (
            db.query(m.EventChunk)
            .join(m.Event)
            .filter(m.Event.visible.is_(True), m.Event.user_id == "fixture", m.Event.session_id == "trial")
            .order_by(m.Event.id)
            .all()
        )
        matrix = np.stack([self.docs[c.chunk_text] for c in pairs])
        scores = np.einsum("ij,j->i", matrix, self.queries[query])
        return [pairs[i] for i in np.argsort(-scores, kind="stable")[:20]]


def full_cost(compiler, case, data):
    raw = compiler._sections(replace(data, retrieved_chunks=[], structured_memories=[], recent_events=[]))
    raw["recent_transcript"] = [
        Item(f"{role}: {message}")
        for turn in case.dialogue()
        for role, message in zip(("User", "Assistant"), turn)
    ]
    return compiler.counter.count(compiler._render(raw))


def select(db, method, data, vectors):
    start = perf_counter()
    lanes = []
    memories = []
    summary = None
    summary_sources = []
    if method in ("lexical", "fusion", "fusion_memory"):
        base = (
            db.query(m.EventChunk)
            .join(m.Event)
            .filter(m.Event.visible.is_(True), m.Event.user_id == "fixture", m.Event.session_id == "trial")
        )
        lanes.append(RetrievalService._lexical(base, data.latest_user_message, False, 20))
    if method in ("dense", "fusion", "fusion_memory"):
        lanes.append(vectors.rank(db, data.latest_user_message))
    if method == "fusion_memory":
        memories = active(db, "fixture", "trial")
    if method == "summary":
        content = SummaryService().rules(db, "fixture", "trial")
        summary = m.Summary(summary_id=uuid5(NAMESPACE_URL, "fixture"), summary_json=content)
        for group in content.values():
            for item in group:
                summary_sources.extend(item.get("source_event_ids", []))
                if "event_id" in item:
                    summary_sources.append(item["event_id"])
    chunks = fuse(lanes, 5)
    elapsed = (perf_counter() - start) * 1000
    return (
        replace(
            data,
            retrieved_chunks=chunks,
            structured_memories=memories,
            recent_events=data.recent_events if method == "recent" else [],
            summary=summary,
        ),
        summary_sources,
        elapsed,
    )


def trial(compiler, case, source, data, summary_sources, budget, method, reference, db_bytes):
    payload = replace(data, input_budget_tokens=budget)
    ids = [str(c.event_id) for c in data.retrieved_chunks]
    row = dict(
        case=case.key,
        turns=case.turns,
        family=case.family,
        position=case.position,
        paraphrase=case.paraphrase,
        budget=budget,
        method=method,
        answerable=case.answer is not None,
        reference=reference,
        full_over_window=reference + 32 > 4096,
        db_bytes=db_bytes,
        recall5=(source in ids) if case.answer and method not in ("summary", "recent") else None,
        candidate_ids=ids,
        answer_exact=None,
    )
    start = perf_counter()
    try:
        trace = compiler.assemble(payload)
    except BudgetError:
        return dict(
            row,
            rejected=True,
            count=None,
            retained=False if case.answer else None,
            stale=None,
            violation=False,
            assembly_ms=(perf_counter() - start) * 1000,
        )
    elapsed = (perf_counter() - start) * 1000
    included = trace.included_ids
    sources = set(included["recent_event_ids"] + included["retrieved_chunk_ids"])
    if included["summary_id"]:
        sources.update(summary_sources)
    for mem in data.structured_memories:
        if str(mem.memory_id) in included["memory_ids"]:
            sources.update(map(str, mem.source_event_ids))
    count = compiler.counter.count(trace.compiled_prompt)
    assert count == trace.total_input_tokens
    rendered = trace.compiled_prompt.casefold()
    return dict(
        row,
        rejected=False,
        count=count,
        assembly_ms=elapsed,
        retained=source in sources and case.answer.casefold() in rendered if case.answer else None,
        stale=any(x.casefold() in rendered for x in (case.stale, "First901")) if case.stale else None,
        violation=count > budget,
        saved=reference - count,
        source_ids=sorted(sources),
    )


def measure(db, case, vectors, compiler):
    data, source = prepare(db, case)
    size = db.scalar(text("PRAGMA page_size")) * db.scalar(text("PRAGMA page_count"))
    reference = full_cost(compiler, case, data)
    for method in METHODS:
        selected, origins, timing = select(db, method, data, vectors)
        for budget in BUDGETS:
            yield dict(
                trial(compiler, case, source, selected, origins, budget, method, reference, size),
                retrieval_ms=timing if method != "recent" else None,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vectors", required=True)
    parser.add_argument("--output", default="docs/study.json.gz")
    args = parser.parse_args()
    vectors = Vectors(args.vectors)
    compiler = ContextCompiler(ExactTokenCounter())
    rows = []
    for length in LENGTHS:
        for i, case in enumerate(holdout(length)):
            engine = make_engine("sqlite:///:memory:")
            Base.metadata.create_all(engine)
            with Session(engine, expire_on_commit=False) as db:
                rows.extend(measure(db, case, vectors, compiler))
            engine.dispose()
            if i % 36 == 35:
                print(length, i + 1, flush=True)
    report = dict(
        seed=SEED,
        version=VERSION,
        model=LocalVectors.model,
        dimension=768,
        host=platform.processor(),
        cpus=os.cpu_count(),
        python=platform.python_version(),
        unit="cl100k_base",
        warmup="none excluded",
        cache="precomputed local vectors, warm SQLite, no response cache",
        rows=rows,
    )
    Path(args.output).write_bytes(gzip.compress(json.dumps(report).encode(), mtime=0))


if __name__ == "__main__":
    main()
