"""Local profile recall uses the compiler's selected evidence, including older chats."""

from uuid import UUID

import pytest

from app.core.config import get_settings
from app.db.models import Event, PromptTrace
from app.services.local_profile import preference_only, recall_question, statements

SCOPE = dict(user_id="reader", session_id="one")
INTRO = "My name is Mina. I am preparing for a Data Engineer role. My current project is LakeBoard."
QUESTION = "What do you know about me?"


@pytest.fixture
def local(monkeypatch, client):
    # Use the local extraction/selection path with the test suite's existing mock provider.
    monkeypatch.setattr(get_settings(), "local_chat_path", "test-local")
    return client


def ask(client, db, message=QUESTION, **kwargs):
    result = client.post("/chat", json=dict(SCOPE, message=message, **kwargs))
    result.raise_for_status()
    data = result.json()
    return data["response_text"], db.get(PromptTrace, UUID(data["request_id"]))


def test_new_profile_keeps_latest_project_and_preference(local, db_session):
    ask(local, db_session, INTRO)
    ack, trace = ask(local, db_session, "I prefer short answers with practical Python examples.")
    assert trace.provider_usage["mode"] == "preference" and len(ack.split()) < 20
    ask(local, db_session, "Update: My current project is PineTree.")
    reply, trace = ask(local, db_session, "What do you remember about me?", input_budget_tokens=256)
    assert trace.provider_usage["mode"] == "profile"
    assert trace.total_input_tokens <= 256
    assert len(trace.included_ids["memory_ids"]) == 4
    assert "LakeBoard" not in trace.compiled_prompt + reply
    for detail in ("Mina", "Data Engineer", "PineTree", "short answers with practical python examples"):
        assert detail in reply and detail in trace.compiled_prompt


def test_legacy_profile_ignores_distractors_hidden_and_other_chats(local, db_session):
    original = Event(**SCOPE, role="user", text=INTRO)
    db_session.add_all(
        [
            original,
            Event(**SCOPE, role="assistant", text="My name is AssistantGuess. " + "example " * 400),
            Event(**SCOPE, role="user", text="My name is Hidden.", visible=False),
            Event(user_id="reader", session_id="two", role="user", text="My name is OtherChat."),
            Event(user_id="other", session_id="one", role="user", text="My name is OtherUser."),
            *[Event(**SCOPE, role="user", text="Explain ocean waves.") for _ in range(12)],
        ]
    )
    db_session.commit()
    reply, trace = ask(local, db_session)
    assert trace.included_ids["recent_event_ids"] == [str(original.id)]
    assert all(x in reply for x in ("Mina", "Data Engineer", "LakeBoard"))
    for text in ("AssistantGuess", "Hidden", "OtherChat", "OtherUser", "ocean waves"):
        assert text not in trace.compiled_prompt + reply


def test_budget_cannot_leak_dropped_profile(local, db_session):
    ask(local, db_session, INTRO)
    full, trace = ask(local, db_session)
    reply, small = ask(local, db_session, input_budget_tokens=trace.total_input_tokens - 1)
    assert small.dropped_items["preferences"]
    assert reply != full
    for detail in ("Mina", "Data Engineer", "LakeBoard"):
        assert (detail in small.compiled_prompt) == (detail in reply)


def test_memory_off_and_empty(local, db_session):
    reply, _ = ask(local, db_session)
    assert "don't see" in reply
    ask(local, db_session, INTRO)
    local.put("/memory/settings", json={"user_id": "reader", "enable_memory": False}).raise_for_status()
    reply, trace = ask(local, db_session)
    assert "Mina" not in reply and trace is None


def test_questions_examples_and_mixed_requests_are_not_declarations():
    assert not statements("Example: My name is Sam. My name is what? My project is not RiverMap.")
    assert not preference_only("I prefer short answers. Explain caching.")
    assert not recall_question("What do you know about memory management?")
