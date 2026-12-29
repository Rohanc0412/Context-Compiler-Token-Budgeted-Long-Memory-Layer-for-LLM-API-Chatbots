import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.api import routes
from app.db import models as m

scope = dict(user_id="test", session_id="a")
payload = dict(**scope, message="Task: send report")
headers = {"Idempotency-Key": "one"}


@pytest.mark.parametrize("route", ["/events", "/chat"])
def test_replay(client, db_session, route):
    data = payload if route == "/chat" else dict(scope, role="user", text="hi")
    first = client.post(route, json=data, headers=headers)
    assert first.status_code == 200
    assert client.post(route, json=data, headers=headers).json() == first.json()
    changed = {**data, ("message" if route == "/chat" else "text"): "different"}
    assert client.post(route, json=changed, headers=headers).status_code == 409
    assert db_session.query(m.Event).count() == (2 if route == "/chat" else 1)
    assert client.post(route, json=dict(data, session_id="b"), headers=headers).status_code == 200


def test_opt_out(client, db_session, monkeypatch):
    assert client.post("/chat", json=payload).status_code == 200
    disabled = dict(user_id="test", enable_memory=False)
    assert client.put("/memory/settings", json=disabled).status_code == 200
    assert not client.get("/memory/settings?user_id=test").json()["enable_memory"]
    for obj, name in [
        (routes.retrieval_service, "retrieve"),
        (routes.event_store, "prepare"),
        (routes.response_cache, "get"),
        (routes.response_cache, "put"),
    ]:
        monkeypatch.setattr(obj, name, Mock(side_effect=AssertionError))
    for route in ["/compile", "/chat"]:
        result = client.post(route, json=dict(scope, message="secret ABC"), headers=headers)
        assert result.status_code == 200 and "report" not in result.text
    assert db_session.query(m.Event).count() == 2
    assert db_session.query(m.PromptTrace).count() == 1
    assert not db_session.query(m.Receipt).count()
    assert client.post("/summaries/run", json=scope).status_code == 409
    assert client.post("/events", json=dict(scope, text="test", role="user")).status_code == 409


def test_rollback_and_retry(client, db_session, monkeypatch):
    orig = routes.event_store.persist

    def fail(db, prepared):
        orig(db, prepared)
        raise TimeoutError

    monkeypatch.setattr(routes.event_store, "persist", fail)
    assert client.post("/chat", json=payload, headers=headers).status_code == 504
    for model in [m.Receipt, m.PromptTrace, m.Event, m.EventChunk, m.Memory, m.Embedding]:
        assert db_session.query(model).count() == 0
    monkeypatch.setattr(routes.event_store, "persist", orig)
    assert client.post("/chat", json=payload, headers=headers).status_code == 200
    assert db_session.query(m.Event).count() == 2


def test_dispatch_outage(client, db_session, monkeypatch):
    actor = Mock()
    actor.send.side_effect = ConnectionError
    monkeypatch.setitem(sys.modules, "app.worker", SimpleNamespace(run_summary_job=actor))
    monkeypatch.setattr(routes.settings, "async_summaries", True)
    monkeypatch.setattr(routes.settings, "summary_interval", 1)
    for _ in range(2):
        assert client.post("/chat", json=payload, headers=headers).status_code == 200
    assert actor.send.call_count == 1
    assert db_session.query(m.PendingSummary).count() == 1
    assert db_session.query(m.Event).count() == 2
    assert client.post("/memory/delete", json={"user_id": "test"}).status_code == 422
    assert client.post("/memory/delete", json=dict(scope, all_sessions=True)).status_code == 422
    assert (
        client.post("/v2/memory/delete", json={"user_id": "test", "all_sessions": True}).status_code == 200
    )
    assert db_session.query(m.PendingSummary).count() == db_session.query(m.Receipt).count() == 0
