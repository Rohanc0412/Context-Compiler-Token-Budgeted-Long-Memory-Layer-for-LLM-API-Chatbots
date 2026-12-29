from unittest.mock import Mock

import pytest
from sqlalchemy.orm import sessionmaker

from app.api import routes
from app.core.config import get_settings
from app.db import models as m
from app.main import create_app
from app.services.outbox import dispatch_due
from app.worker import process_job

scope = dict(user_id="u", session_id="s")


def test_limits_and_ops(client, monkeypatch):
    assert client.get("/ready").status_code == 200
    assert client.get("/live").headers["x-request-id"]
    assert client.post("/chat", content=b"x" * 65537).status_code == 413
    cfg = get_settings()
    monkeypatch.setattr(cfg, "api_keys", {"u": "a" * 32})
    auth = {"Authorization": "Bearer " + "a" * 32}
    assert client.get("/metrics", headers=auth).status_code == 403
    assert (
        client.put(
            "/memory/settings", json={"user_id": "v", "enable_memory": False}, headers=auth
        ).status_code
        == 403
    )
    monkeypatch.setattr(cfg, "operator_ids", ["u"])
    assert client.get("/metrics", headers=auth).status_code == 200


@pytest.mark.parametrize("keys", [{}, {"u": "a"}, {"u": "a" * 32, "v": "a" * 32}])
def test_reject_nonlocal(monkeypatch, keys):
    monkeypatch.setattr(get_settings(), "environment", "production")
    monkeypatch.setattr(get_settings(), "api_keys", keys)
    with pytest.raises(RuntimeError):
        create_app()


def test_outbox_coalesces_and_recovers(client, monkeypatch, db_session, engine):
    from app import worker

    actor = Mock()
    monkeypatch.setattr(worker, "run_summary_job", actor)
    for cfg in [routes.settings, get_settings()]:
        monkeypatch.setattr(cfg, "async_summaries", True)
        monkeypatch.setattr(cfg, "summary_interval", 1)
    ids = []
    for msg in ("first", "latest"):
        client.post("/chat", json=dict(scope, message=msg)).raise_for_status()
        ids.append(db_session.query(m.PendingSummary).one().event_id)
    factory = sessionmaker(bind=engine)
    actor.send.reset_mock()
    dispatch_due(factory, now=10**10)
    actor.send.assert_called_once_with("u", "s", str(ids[-1]))
    for i in [0, 1, 1]:
        process_job(factory, "u", "s", ids[i])
    db_session.expire_all()
    assert db_session.query(m.Summary).one().last_event_id == ids[-1]
    assert not db_session.query(m.PendingSummary).count()
    client.post("/memory/delete", json=scope).raise_for_status()
    process_job(factory, "u", "s", ids[-1])
    assert not db_session.query(m.Summary).count()


def test_delete_during_summary(client, db_session, monkeypatch):
    client.post("/events", json=dict(scope, role="user", text="Task: bring folder")).raise_for_status()

    def delayed(db, user, session):
        routes.memory_delete(routes.schemas.MemoryDeleteRequest(**scope), db, None)
        return {"text": "bring folder"}

    monkeypatch.setattr(routes.summary_service, "rules", delayed)
    result = client.post("/summaries/run", json=scope)
    assert result.status_code == 409
    assert not db_session.query(m.Summary).count()
    assert not db_session.query(m.Event).count()


def test_purge_during_generation(client, monkeypatch, db_session):
    client.post("/events", json=dict(scope, role="user", text="Task: bring folder")).raise_for_status()

    def delayed(messages, limit):
        routes.memory_delete(routes.schemas.MemoryDeleteRequest(**scope), db_session, None)
        return "old context", None

    monkeypatch.setattr(routes.llm_client, "generate", delayed)
    assert client.post("/chat", json=dict(scope, message="Hi")).status_code == 409
    assert not db_session.query(m.Event).count()
    assert not db_session.query(m.PromptTrace).count()


def test_late_cache_put(monkeypatch):
    cache = routes.response_cache
    monkeypatch.setattr(cache.settings, "enable_semantic_cache", True)
    key = cache.key("u", "s", "mock", "old", 5)
    generation = cache.generation
    cache.clear_scope("u", "s")
    cache.put(key, "old", generation=generation)
    assert cache.get(key) is None
