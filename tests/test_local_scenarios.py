"""Conversation-level task, correction and token pressure tests for the local launcher."""

from uuid import UUID

import pytest

from app.core.config import get_settings
from app.db.models import PromptTrace


@pytest.fixture
def chat(client, monkeypatch, db_session):
    monkeypatch.setattr(get_settings(), "local_chat_path", "local-test")

    def send(message, session="work", user="demo", budget=256):
        data = dict(user_id=user, session_id=session, message=message, input_budget_tokens=budget)
        result = client.post("/chat", json=data)
        result.raise_for_status()
        response = result.json()
        trace = db_session.get(PromptTrace, UUID(response["request_id"]))
        assert trace.total_input_tokens == sum(trace.section_token_counts.values()) <= budget
        return response["response_text"], trace

    return send


def test_completion_matches_one_task_without_losing_siblings(chat, client):
    chat("Task: Complete the FastAPI backend. Task: Write unit tests. Task: Update my resume.")
    reply, _ = chat("I have completed the FastAPI backend.")
    assert "Marked as done" in reply
    reply, trace = chat("What tasks are still pending?")
    assert "fastapi" not in (reply + trace.compiled_prompt).lower()
    assert "unit tests" in reply and "resume" in reply
    memories = client.get("/memory/export", params=dict(session_id="work", user_id="demo")).json()[
        "memories"
    ]
    assert [m["value"]["text"] for m in memories if m["status"] == "done"] == [
        "complete the fastapi backend"
    ]
    chat("Done: write unit tests.")
    chat("I've finished updating the resume.")
    assert "resume" in chat("List my open tasks.")[0]
    chat("Done: update my resume.")
    assert "no open tasks" in chat("What is still pending?")[0]


def test_ambiguous_and_negated_completion_leave_tasks_open(chat):
    chat("Task: Complete the draft. Task: Finish the draft.")
    assert "couldn't match" in chat("I completed the draft.")[0]
    chat("I have not finished the draft.")
    assert len(chat("What tasks are pending?")[1].included_ids["memory_ids"]) == 2
    assert "no open tasks" in chat("What tasks are pending?", session="other")[0]


def test_pure_task_query_does_not_intercept_mixed_question(chat):
    chat("Task: book a room.")
    _, trace = chat("Where is the meeting? List my open tasks too.")
    assert trace.accounting["search"]["method"] != "task_state"
    assert "book a room" in trace.compiled_prompt


def test_corrected_schedule_does_not_reappear_in_prompt(chat, client):
    chat("My name is Lee. I am preparing for a Designer role. My project is Juniper.")
    chat("My design interview is scheduled for Tuesday at noon in Boston.")
    chat("My appointment is scheduled for Tuesday in Detroit.")
    chat("My design interview is scheduled for Friday in Madison.", session="personal")
    chat("My design interview is scheduled for Saturday in Seattle.", user="another")
    _, initial = chat("When is my interview?")
    assert "Boston" in initial.compiled_prompt
    client.post("/summaries/run", json={"user_id": "demo", "session_id": "work"}).raise_for_status()
    ack, _ = chat(
        "My interview has been rescheduled to Thursday at 3 PM in Portland. The previous schedule is cancelled."
    )
    assert "Thursday" in ack and "previous" not in ack
    for limit in (256, 512, 1024, 2048, 3072):
        _, trace = chat("What is my name, project, and latest design interview schedule?", budget=limit)
        assert len(trace.included_ids["retrieved_chunk_ids"]) == 1
        assert trace.accounting["search"]["method"] == "current_schedule"
        for word in ("Lee", "Juniper", "Thursday", "Portland"):
            assert word in trace.compiled_prompt
        for word in ("Boston", "Tuesday", "Detroit", "Madison", "Seattle"):
            assert word not in trace.compiled_prompt
    assert "Detroit" in chat("Where is my appointment?")[1].compiled_prompt


def test_same_kind_of_event_with_distinct_titles(chat):
    chat("My phone interview is scheduled for Wednesday.")
    chat("My onsite interview is scheduled for Thursday.")
    chat("My onsite interview has been rescheduled to Sunday.")
    phone = chat("When is my phone interview?")[1].compiled_prompt
    assert "Wednesday" in phone and "Sunday" not in phone
    onsite = chat("When is my onsite interview?")[1].compiled_prompt
    assert "Sunday" in onsite and "Thursday" not in onsite and "Wednesday" not in onsite


def test_no_hidden_tasks_in_small_answer(chat):
    chat("Task: write the monthly status report. Task: send the weekly updates to the team.")
    _, full = chat("List my open tasks.")
    answer, trace = chat("List my open tasks.", budget=full.total_input_tokens - 1)
    assert "Increase the input budget" in answer
    assert len(trace.included_ids["memory_ids"]) == 1
    for phrase in ("monthly status", "weekly updates"):
        assert (phrase in trace.compiled_prompt) == (phrase in answer)
