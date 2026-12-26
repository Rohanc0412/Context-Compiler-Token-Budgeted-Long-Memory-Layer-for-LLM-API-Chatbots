import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.api import routes
from app.core.config import get_settings
from app.db import models
from app.services.retrieval import fuse


@pytest.fixture
def secured(monkeypatch):
    monkeypatch.setattr(get_settings(), "api_keys", {"one": "a" * 32, "two": "b" * 32})
    return {"Authorization": "Bearer " + "a" * 32}


def test_identity_across_routes(secured, client, db_session):
    payload = {"user_id": "two", "session_id": "same", "message": "hello", "role": "user", "text": "hello"}
    for route in ("/events", "/chat", "/compile", "/summaries/run", "/memory/delete"):
        assert client.post(route, json=payload).status_code == 401
        assert client.post(route, headers=secured, json=payload).status_code == 403
    assert client.get("/metrics").status_code == 401
    assert client.post("/eval/run", json={}).status_code == 401
    assert client.get("/memory/export?user_id=two", headers=secured).status_code == 403
    assert db_session.query(models.Event).count() == 0
    payload["user_id"] = "one"
    assert client.post("/chat", headers=secured, json=payload).status_code == 200


def test_old_fact_and_scope(client):
    def add(text, user="one", sid="work"):
        r = client.post("/events", json=dict(user_id=user, session_id=sid, role="user", text=text))
        assert r.status_code == 200

    add("Meeting room Cedarwood")
    add("Meeting room PrivateA", "two")
    add("Meeting room PrivateB", sid="home")
    for i in range(15):
        add(f"Archive file {i}")
    result = client.post(
        "/compile", json=dict(user_id="one", session_id="work", message="Which meeting room?")
    ).json()
    assert "Cedarwood" in result["compiled_prompt"]
    assert "Private" not in result["compiled_prompt"]
    assert len(result["included_ids"]["retrieved_chunk_ids"]) == 1


def test_fusion_rewards_consensus_and_deduplicates():
    a, b, c, d = [SimpleNamespace(chunk_text=x) for x in ("one", "two", "TWO ", "three")]
    assert fuse([[a, b], [d, c]], 2) == [b, a]


def test_correction_supersedes_previous_summary(client):
    scope = dict(user_id="one", session_id="work")
    client.post("/chat", json=dict(**scope, message="I must avoid peanuts."))
    client.post("/summaries/run", json=scope)
    client.post("/chat", json=dict(**scope, message="Update: peanuts are okay now."))
    result = client.post("/compile", json=dict(**scope, message="What about peanuts?")).json()
    assert "peanuts are okay now" in result["compiled_prompt"]
    assert "avoid peanuts" not in result["compiled_prompt"]


def test_async_dispatch_uses_persisted_event(monkeypatch, client, db_session):
    actor = Mock()
    monkeypatch.setitem(sys.modules, "app.worker", SimpleNamespace(run_summary_job=actor))
    monkeypatch.setattr(routes.settings, "async_summaries", True)
    monkeypatch.setattr(routes.settings, "summary_interval", 1)
    response = client.post("/chat", json=dict(user_id="one", session_id="work", message="hello"))
    assert response.status_code == 200
    event = db_session.query(models.Event).filter_by(role="assistant").one()
    actor.send.assert_called_once_with("one", "work", str(event.id))
