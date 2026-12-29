"""Regression cases for code examples leaking into unrelated local chat replies."""

from uuid import UUID

import pytest

from app.core.config import get_settings
from app.db.models import PromptTrace
from app.services.local_context import use_code
from app.services.local_schedule import schedule_update

SCOPE = dict(user_id="demo", session_id="local")
PREF = "I prefer short answers with practical Python examples."
INTERVIEW = "My technical interview is scheduled for Friday at 3 PM in Hyderabad."


def event(client, text, role="user"):
    client.post("/events", json=dict(SCOPE, text=text, role=role)).raise_for_status()


@pytest.fixture
def chat(monkeypatch, client, db_session):
    monkeypatch.setattr(get_settings(), "local_chat_path", "local-test")
    event(client, PREF)
    event(
        client,
        "Here is an interview example.\n" + "```" + "python\nimport nltk\n" + "```",
        "assistant",
    )
    client.post("/summaries/run", json=SCOPE).raise_for_status()

    def send(message, budget=1024):
        res = client.post("/chat", json=dict(SCOPE, message=message, input_budget_tokens=budget))
        res.raise_for_status()
        row = res.json()
        trace = db_session.get(PromptTrace, UUID(row["request_id"]))
        assert trace.total_input_tokens == sum(trace.section_token_counts.values()) <= budget
        return row["response_text"], trace

    return send


def test_standalone_update_then_recall_under_budget(chat, client):
    event(client, "I must avoid peanuts.")
    reply, trace = chat(INTERVIEW)
    assert reply == "Got it. Your technical interview is scheduled for Friday at 3 PM in Hyderabad."
    assert trace.provider_usage["mode"] == "schedule"
    assert "avoid peanuts" in trace.compiled_prompt
    assert "python" not in trace.compiled_prompt.lower()
    assert "nltk" not in trace.compiled_prompt.lower()
    assert not trace.included_ids["retrieved_chunk_ids"]
    for i in range(12):
        event(client, f"Unrelated topic {i}.")
    _, recall = chat("When and where is my interview?", budget=256)
    assert recall.included_ids["retrieved_chunk_ids"]
    assert INTERVIEW in recall.compiled_prompt
    assert "nltk" not in recall.compiled_prompt.lower()


def test_history_summary_and_preferences_are_filtered_per_turn(chat):
    _, trace = chat("What should I wear to an interview?")
    assert "short answers" in trace.compiled_prompt
    assert "python" not in trace.compiled_prompt.lower()
    assert "nltk" not in trace.compiled_prompt.lower()
    assert trace.accounting["search"]["shortened_preferences"]
    assert not trace.included_ids["summary_id"]
    assert not trace.included_ids["retrieved_chunk_ids"]
    _, code = chat("Show a Python example of reversing a list.")
    assert "practical python examples" in code.compiled_prompt
    assert code.accounting["search"]["programming_context"]
    assert "nltk" not in code.compiled_prompt.lower()
    _, plain = chat("Explain lists in plain English without code.")
    assert "python" not in plain.compiled_prompt.lower()
    assert "nltk" not in plain.compiled_prompt.lower()
    reply, _ = chat("What do you know about me?")
    assert "practical python examples" in reply


def test_mixed_request_is_not_a_receipt(chat):
    question = INTERVIEW + " Help me prepare."
    _, trace = chat(question)
    assert trace.accounting["search"]["method"] != "schedule_update"
    assert not trace.accounting["search"]["programming_context"]
    assert "nltk" not in trace.compiled_prompt.lower()
    assert not schedule_update("My appointment is scheduled for Tuesday, can you suggest questions?")
    assert schedule_update("My consultation has been rescheduled to Thursday at noon.")


def test_language_in_event_name_is_still_recalled(chat, client):
    event(client, "My Python interview is on Monday.")
    _, trace = chat("What day is my interview?")
    assert "My Python interview is on Monday." in trace.compiled_prompt
    assert "practical python examples" not in trace.compiled_prompt.lower()


def test_code_followup_can_use_the_previous_program(chat):
    _, trace = chat("Explain it.")
    assert "import nltk" in trace.compiled_prompt
    assert not use_code("Explain the Python code without examples.", [])
    assert use_code("Implement a stack in Python.", [])


def test_mixed_fact_and_preference_preserve_source(chat, client):
    event(client, "The design review is in Orchard. " + PREF)
    _, trace = chat("Where is the design review?")
    assert "Orchard" in trace.compiled_prompt
    assert "python" not in trace.compiled_prompt.lower()
    assert trace.included_ids["retrieved_chunk_ids"]
    assert trace.compiled_prompt.count("Orchard") == 1
