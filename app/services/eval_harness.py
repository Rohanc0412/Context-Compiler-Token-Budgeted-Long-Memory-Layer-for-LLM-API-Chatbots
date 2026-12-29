"""Offline ablation of structured memory. SQLite keyword retrieval, no provider or LLM scoring."""

import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from app.db import models
from app.db.session import Base, make_engine
from app.services.compiler import CompilerInput, ContextCompiler, WhitespaceTokenCounter
from app.services.embedding import MockEmbeddingProvider
from app.services.memory_pipeline import MemoryPipeline
from app.services.retrieval import RetrievalService
from app.services.visibility import history


@dataclass(frozen=True)
class Case:
    fact: str
    question: str
    expected: str
    update: str = ""
    stale: str = ""


CASES = {
    "needle_recall": Case("The meeting room is Cedarwood.", "Which room?", "cedarwood"),
    "constraint_adherence": Case(
        "I must avoid the east entrance.", "Where should I enter?", "avoid the east entrance"
    ),
    "temporal_update": Case(
        "I must avoid peanuts.",
        "What is the latest restriction?",
        "peanuts are okay now",
        "Update: peanuts are okay now.",
        "avoid peanuts",
    ),
    "distractors": Case("I prefer oat milk.", "Which milk do I like?", "oat milk"),
    "long_task_continuity": Case("Task: prepare the atlas report.", "What task is open?", "atlas report"),
}


class EvalHarness:
    """Hold budget, system instructions, question and recent history fixed."""

    def __init__(self):
        self.compiler = ContextCompiler(WhitespaceTokenCounter())

    def _case(self, case, turns, budget, session, inspect=False):
        pipeline = MemoryPipeline(offline=True)
        events = []
        for index in range(turns):
            text = f"Please review document number {index} in the archive."
            if index == 0:
                text = case.fact
            elif index == turns // 2 and case.update:
                text = case.update
            for role, content in (("user", text), ("assistant", f"Received document {index}.")):
                event = models.Event(
                    created_at=datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=len(events)),
                    id=uuid.uuid5(uuid.NAMESPACE_URL, f"fixture/{index}/{role}"),
                    user_id="fixture",
                    session_id="test",
                    role=role,
                    text=content,
                )
                events.append(event)
                session.add(event)
                session.add(
                    models.EventChunk(
                        chunk_id=event.id,
                        event_id=event.id,
                        chunk_text=content,
                        chunk_index=0,
                        token_count=len(content.split()),
                    )
                )
                pipeline.run(session, event)
        session.flush()
        retrieval = RetrievalService(MockEmbeddingProvider())
        chunks, memories = retrieval.retrieve(session, "fixture", "test", case.question, top_k=5)
        data = CompilerInput(
            "fixture",
            "test",
            case.question,
            [],
            memories,
            history(session, "fixture", "test", 10),
            None,
            input_budget_tokens=budget,
            max_output_tokens=32,
        )
        result = {
            "turns": turns,
            "unit": self.compiler.counter.unit,
            "budget": self.compiler.budget(data),
            "measure": "prompt_evidence",
        }
        for method, payload in (
            ("recent", replace(data, structured_memories=[])),
            ("structured", data),
            ("lexical", replace(data, retrieved_chunks=chunks, structured_memories=[])),
            ("combined", replace(data, retrieved_chunks=chunks)),
        ):
            trace = self.compiler.assemble(payload)
            prompt = trace.compiled_prompt.lower()
            result[method] = {
                "contains_expected": case.expected in prompt,
                "contains_stale": case.stale in prompt if case.stale else None,
                "input_count": trace.total_input_tokens,
            }
            if inspect:
                result[method].update(
                    prompt=trace.compiled_prompt,
                    sections=trace.section_token_counts,
                    dropped=trace.dropped_items,
                )
        return result

    def benchmark(self, suite_name=None, turns=100, budget=128, inspect=False):
        if suite_name is not None and suite_name not in CASES:
            raise ValueError("Unknown evaluation suite")
        if not 20 <= turns <= 1000:
            raise ValueError("Expected 20 to 1000 turns")
        selected = {suite_name: CASES[suite_name]} if suite_name else CASES
        scorecard = {}
        for name, case in selected.items():
            # Isolate every script from real histories and from the other scripts.
            engine = make_engine("sqlite:///:memory:")
            try:
                Base.metadata.create_all(engine)
                with Session(engine, expire_on_commit=False) as session:
                    scorecard[name] = self._case(case, turns, budget, session, inspect)
            finally:
                engine.dispose()
        return scorecard

    def run(self, db: Session, suite_name=None):
        scorecard = self.benchmark(suite_name)
        db.add_all([models.EvalRun(suite_name=name, metrics_json=row) for name, row in scorecard.items()])
        db.commit()
        return scorecard
