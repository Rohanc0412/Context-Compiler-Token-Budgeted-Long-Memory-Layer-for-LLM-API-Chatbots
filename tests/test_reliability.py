from uuid import uuid4

import pytest

from app.api import routes
from app.db import models
from app.services.compiler import (
    BudgetError,
    CompilerInput,
    ContextCompiler,
    WhitespaceTokenCounter,
)
from app.services.redaction import redact


def message(text, session="alpha", user="owner"):
    return {"message": text, "session_id": session, "user_id": user}


@pytest.mark.parametrize("budget", [1, 10, 29, 30, 40, 50, 80, 128])
def test_budget_boundary_and_trace_consistency(budget):
    compiler = ContextCompiler(WhitespaceTokenCounter())
    events = [models.Event(id=uuid4(), text="hello\nsecond line", role="user") for _ in range(12)]
    payload = CompilerInput("user", "session", "hello", [], [], events, None, input_budget_tokens=budget)
    if budget < 30:
        with pytest.raises(BudgetError):
            compiler.assemble(payload)
        return
    trace = compiler.assemble(payload)
    assert trace.total_input_tokens == len(trace.compiled_prompt.split()) <= budget
    assert sum(trace.section_token_counts.values()) == trace.total_input_tokens
    included = set(trace.included_ids["recent_event_ids"])
    dropped = set(trace.dropped_items["recent_transcript"])
    assert included.isdisjoint(dropped)
    assert included | dropped == {str(event.id) for event in events}
    assert trace.compiled_prompt.count("second line") == len(included)
    assert "\\n" not in trace.compiled_prompt


@pytest.mark.parametrize(
    "overrides",
    [
        {"input_budget_tokens": 0},
        {"max_output_tokens": -1},
        {"input_budget_tokens": 10},
        {"max_output_tokens": 4090},
        {"message": "many " * 51, "input_budget_tokens": 50},
    ],
)
def test_invalid_chat_does_not_write(client, db_session, overrides):
    response = client.post("/chat", json={**message("hello"), **overrides})
    assert response.status_code == 422
    assert db_session.query(models.Event).count() == db_session.query(models.PromptTrace).count() == 0


def test_compile_exposes_budget_and_sources(client):
    data = client.post("/compile", json={**message("hello"), "max_output_tokens": 4000}).json()
    assert data["count_unit"] == "words"
    assert data["effective_budget"] == 96
    assert data["total_input_tokens"] == sum(data["token_counts"].values())
    assert data["included_ids"]["recent_event_ids"] == []


def test_current_turn_and_summary_interval(client, db_session):
    for i in range(12):
        answer = client.post("/chat", json=message(f"Document {i} received."))
        assert answer.status_code == 200
        assert db_session.query(models.Summary).count() == (i + 1) // 10
    first = db_session.query(models.PromptTrace).order_by(models.PromptTrace.created_at).first()
    assert first.compiled_prompt.count("Document 0 received.") == 1
    assert db_session.query(models.Event).count() == 24


def test_independent_tasks_and_explicit_reversal(client):
    for text in (
        "Task: file report",
        "Task: book room",
        "I must avoid peanuts.",
        "Update: peanuts are okay now.",
        "I prefer oat milk.",
    ):
        assert client.post("/chat", json=message(text)).status_code == 200
    assert (
        client.post("/summaries/run", json={"user_id": "owner", "session_id": "alpha"}).status_code == 200
    )
    memories = client.get("/memory/export?user_id=owner").json()["memories"]
    active = {m["value"]["text"] for m in memories if m["status"] == "active"}
    assert active == {"file report", "book room", "peanuts are okay now", "oat milk"}
    prompt = client.post("/compile", json=message("What is my preference?")).json()["compiled_prompt"]
    assert "## preferences\n- (preference) oat milk" in prompt


def test_scoped_delete_and_cache(client, db_session, monkeypatch):
    monkeypatch.setattr(routes.response_cache.settings, "enable_semantic_cache", True)
    for user, sid, text in (
        ("owner", "alpha", "I prefer cedarwood."),
        ("owner", "beta", "Task: read books"),
        ("other", "alpha", "I prefer tea."),
    ):
        assert client.post("/chat", json=message(text, sid, user)).status_code == 200
    scope = {"user_id": "owner", "session_id": "alpha"}
    assert client.post("/summaries/run", json=scope).status_code == 200
    assert client.post("/memory/delete", json={**scope, "session_id": ""}).status_code == 422
    for _ in range(2):
        assert client.post("/memory/delete", json=scope).status_code == 200
    for model in (models.Memory, models.Summary, models.Event, models.PromptTrace):
        assert db_session.query(model).filter_by(**scope).count() == 0
    assert db_session.query(models.EventChunk).count() == db_session.query(models.Embedding).count() == 4
    assert not any(key[:2] == ("owner", "alpha") for key in routes.response_cache.store)
    assert "cedarwood" not in client.post("/compile", json=message("What do you remember?")).text
    assert len(client.get("/memory/export?user_id=owner&session_id=beta").json()["memories"]) == 1
    assert len(client.get("/memory/export?user_id=other").json()["memories"]) == 1


def test_redaction():
    assert redact("hello+demo@example.org 1234567890") == "[redacted-email] [redacted-phone]"


def test_evaluation_isolation_and_negative_control(client, db_session):
    assert client.post("/eval/run", json={"suite_name": "unknown"}).status_code == 422
    results = client.post("/eval/run", json={}).json()["scorecard"]
    assert not results["needle_recall"]["structured"]["contains_expected"]
    assert results["temporal_update"]["structured"]["contains_expected"]
    assert not results["temporal_update"]["structured"]["contains_stale"]
    assert db_session.query(models.Event).count() == db_session.query(models.Memory).count() == 0
    assert db_session.query(models.EvalRun).count() == 5
    for row in results.values():
        assert row["structured"]["input_count"] <= row["budget"]
        assert row["recent"]["input_count"] <= row["budget"]
        assert "hallucinated_memory_rate" not in row
