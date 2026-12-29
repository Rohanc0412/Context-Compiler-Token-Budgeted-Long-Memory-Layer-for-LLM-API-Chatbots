"""Matched budget trials using the serving compiler and offline retrieval path."""

import uuid
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from sqlalchemy import insert
from sqlalchemy.orm import Session

from app.db import models
from app.db.session import Base, make_engine
from app.services.compiler import BudgetError, CompilerInput, ContextCompiler
from app.services.embedding import MockEmbeddingProvider
from app.services.memory_pipeline import MemoryPipeline
from app.services.retrieval import RetrievalService
from app.services.scenarios import cases
from app.services.visibility import history as visible_history

METHODS = ("recent", "structured", "lexical", "combined")
BUDGETS = (128, 256, 512)
LENGTHS = (20, 100, 1000)


def prepare(session, case):
    pipeline = MemoryPipeline(offline=True)
    history, parts = [], []
    for turn in case.dialogue():
        for role, text in zip(("user", "assistant"), turn):
            seq = len(history)
            uid = uuid.uuid5(uuid.NAMESPACE_URL, f"{case.key}/{case.turns}/{seq}")
            history.append(
                dict(
                    id=uid,
                    user_id="fixture",
                    session_id="trial",
                    role=role,
                    text=text,
                    created_at=datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=seq),
                )
            )
            parts.append(
                dict(
                    chunk_id=uid,
                    event_id=uid,
                    chunk_text=text,
                    chunk_index=0,
                    token_count=len(text.split()),
                )
            )
    session.execute(insert(models.Event), history)
    session.execute(insert(models.EventChunk), parts)
    for ev in history[::2]:
        pipeline.run(session, models.Event(**ev))
    recent = visible_history(session, "fixture", "trial", 10)
    chunks, memories = RetrievalService(MockEmbeddingProvider()).retrieve(
        session, "fixture", "trial", case.question, top_k=5
    )
    data = CompilerInput(
        "fixture",
        "trial",
        case.question,
        chunks,
        memories,
        recent,
        None,
        max_output_tokens=32,
    )
    return data, str(history[2 * case.target]["id"])


def trial(compiler, case, data, source, budget, method, inspect=False):
    if method not in METHODS:
        raise ValueError("Unknown strategy")
    payload = replace(
        data,
        input_budget_tokens=budget,
        structured_memories=data.structured_memories if method in ("structured", "combined") else [],
        retrieved_chunks=data.retrieved_chunks if method in ("lexical", "combined") else [],
    )
    row = dict(
        case=case.key,
        family=case.family,
        position=case.position,
        paraphrase=case.paraphrase,
        turns=case.turns,
        turn=case.target + 1,
        budget=budget,
        method=method,
        unit=compiler.counter.unit,
        answerable=case.answer is not None,
    )
    try:
        trace = compiler.assemble(payload)
    except BudgetError:
        return dict(
            row, rejected=True, retained=False if case.answer else None, stale=None, input_count=None
        )
    ids = trace.included_ids
    included = set(ids["recent_event_ids"])
    included.update(
        str(c.event_id) for c in payload.retrieved_chunks if str(c.chunk_id) in ids["retrieved_chunk_ids"]
    )
    for memory in payload.structured_memories:
        if str(memory.memory_id) in ids["memory_ids"]:
            included.update(map(str, memory.source_event_ids))
    prompt = trace.compiled_prompt.casefold()
    count = compiler.counter.count(trace.compiled_prompt)
    if count != trace.total_input_tokens or count > budget:
        raise AssertionError("Rendered prompt violates input budget")
    row.update(
        rejected=False,
        input_count=count,
        retained=(source in included and case.answer.casefold() in prompt) if case.answer else None,
        stale=case.stale.casefold() in prompt if case.stale else None,
    )
    if inspect:
        row.update(
            prompt=trace.compiled_prompt,
            sections=trace.section_token_counts,
            dropped=trace.dropped_items,
            duplicates=trace.accounting["duplicate_transcript_ids"],
            sources=sorted(included),
            reasons=trace.accounting["reasons"],
            memory_sources={
                str(m.memory_id): list(map(str, m.source_event_ids)) for m in payload.structured_memories
            },
        )
    return row


def run(counter, lengths=LENGTHS, budgets=BUDGETS, seed=2718, inspect=False, select=None):
    compiler = ContextCompiler(counter)
    for length in lengths:
        for case in cases(length, seed):
            if select and not select(case):
                continue
            engine = make_engine("sqlite:///:memory:")
            try:
                Base.metadata.create_all(engine)
                with Session(engine, expire_on_commit=False) as session:
                    data, source = prepare(session, case)
                    for budget in budgets:
                        for method in METHODS:
                            yield trial(compiler, case, data, source, budget, method, inspect)
            finally:
                engine.dispose()
