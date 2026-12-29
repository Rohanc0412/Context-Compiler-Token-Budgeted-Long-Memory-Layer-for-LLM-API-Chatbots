import pytest
from fastapi import HTTPException

from app.db import models as m
from app.services.state import lock_owner

scope = dict(user_id="user", session_id="a")


def add(client, text):
    client.post("/events", json=dict(scope, role="user", text=text)).raise_for_status()


def prompt(client):
    return client.post("/compile", json=dict(scope, message="What is current?")).json()["compiled_prompt"]


def test_source_without_ids(client, db_session):
    add(client, "The Aspen shipment code is RED123.")
    db_session.add(m.Summary(**scope, summary_json={"text": "RED123"}))
    db_session.commit()
    add(client, "Correction: the Aspen shipment code is now BLUE456.")
    value = prompt(client)
    assert "BLUE456" in value and "RED123" not in value
    assert not db_session.query(m.Summary).count()
    assert db_session.query(m.Memory).filter_by(status="outdated").one().value_json["valid_until"]


def test_two_facts_close_one_task(client):
    add(client, "I must avoid peanuts and I must avoid dairy.")
    add(client, "Task: prepare briefing")
    add(client, "Task: book room")
    add(client, "Update: peanuts are okay now.")
    add(client, "Done: book room.")
    client.post("/summaries/run", json=scope).raise_for_status()
    value = prompt(client)
    assert "avoid dairy" in value and "avoid peanuts" not in value
    assert "prepare briefing" in value
    memories = client.get("/memory/export", params=scope).json()["memories"]
    assert [r["value"]["text"] for r in memories if r["status"] == "done"] == ["book room"]


def test_preference_and_deletion_epoch(client, db_session):
    add(client, "I prefer tea.")
    add(client, "I prefer coffee instead of tea.")
    assert "coffee" in prompt(client) and "tea" not in prompt(client)
    client.delete("/v2/memory/sessions/a?user_id=user").raise_for_status()
    with pytest.raises(HTTPException):
        lock_owner(db_session, "user", 0)


def test_reassert_existing_preference(client):
    add(client, "I prefer tea.")
    add(client, "I prefer coffee.")
    add(client, "I prefer coffee instead of tea.")
    assert "tea" not in prompt(client)
    assert "coffee" in prompt(client)


def test_ambiguous_completion_never_guesses(client):
    add(client, "Task: file report A")
    add(client, "Task: file report B")
    add(client, "Done: file report")
    result = client.get("/memory/export", params=scope).json()["memories"]
    assert len(result) == 2 and all(r["status"] == "active" for r in result)
