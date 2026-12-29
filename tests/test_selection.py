from dataclasses import replace
from uuid import UUID

from app.services.comparison import Fact, Snapshot, Turn, trial
from app.services.compiler import ContextCompiler, WhitespaceTokenCounter


class Counter(WhitespaceTokenCounter):
    model = "mock-llm"


def select(texts, q, *, facts=(), budget=120, **opts):
    turns = tuple(Turn(UUID(int=i + 1), ("user", "assistant")[i % 2], text) for i, text in enumerate(texts))
    snap = Snapshot("u", "s", 0, turns, facts, "abc", 0)
    return trial(ContextCompiler(Counter()), snap, q, "adaptive", budget, generate=False, options=opts)


def test_reference_and_constraints_win_under_pressure():
    fact = Fact(UUID(int=5), "constraint", "food", "avoid peanuts", ("a",))
    r = select(
        [
            "original question about planting roses",
            "many words " * 70,
            "more please",
            "Cut the branches above the bud.",
        ],
        "Make that shorter",
        facts=(fact,),
        budget=60,
    )
    assert r["route"] == "followup"
    assert "branches" in str(r["prompt"]) and "peanuts" in str(r["prompt"])
    assert r["input"] <= 60
    assert select([], "a", facts=(fact,), budget=1)["status"] == "infeasible_budget"


def test_no_assistant_guess_for_personal_lookup():
    r = select(["Hello", "You work for Contoso."], "What is my employer?")
    assert "Contoso" not in str(r["prompt"])
    assert not select([], "hello")["source"]


def test_dedup_stable_ties_and_no_encoder(monkeypatch):
    monkeypatch.setenv("CC_ENCODER_PATH", "missing")
    data = ["My ship is Cedar.", "OK", "My ship is Cedar.", "OK"]
    a = select(data, "What was our ship?")
    b = select(data, "What was our ship?")
    assert a["source"] == b["source"]
    assert str(a["prompt"]).count("Cedar") == 1
    assert a["audit"]["dense"] == "lexical_fallback"


def test_schedule_and_summary_excerpts():
    data = [
        "My technical interview is scheduled for Friday in Hyderabad.",
        "Friday",
        "My interview has been rescheduled to Monday in Delhi.",
        "OK",
    ]
    r = select(data, "What is my current interview schedule?")
    assert r["route"] == "schedule" and "Monday" in str(r["prompt"]) and "Friday" not in str(r["prompt"])
    r = select(
        ["We agreed on oak. Extra details.", "OK", "Deadline is June.", "OK"], "Summarize progress so far."
    )
    assert r["route"] == "summary"
    assert any(row["reason"] == "summary_excerpt" for row in r["audit"]["choices"])


def test_mixed_task_and_personal():
    fact = Fact(UUID(int=10), "fact", "profile.name", "My name is Sam", ("a",))
    task = replace(fact, memory_id=UUID(int=11), type="task", subject="send email", text="send email")
    result = select([], "What is my name and what tasks are open?", facts=(fact, task))
    assert "Sam" in str(result["prompt"]) and "send email" in str(result["prompt"])


def test_long_direct_reference_keeps_a_real_excerpt():
    body = "Cedarwood is the meeting room. " + "The team will meet in person. " * 80
    result = select(["What is the plan?", body], "Make that shorter.", budget=112)
    assert result["source"] and result["source"][-1]["text"] in body
    assert "Cedarwood" in str(result["prompt"])
    assert result["input"] <= 112


def test_adaptive_opt_in_and_memory_off(monkeypatch, client, db_session):
    from app.api import routes
    from app.db.models import PromptTrace

    monkeypatch.setattr(routes.settings, "local_context_policy", "adaptive")
    monkeypatch.setattr(routes.settings, "local_chat_path", "local-only-test")
    monkeypatch.setattr(routes.llm_client, "model", "mock-llm", raising=False)
    scope = dict(user_id="reader", session_id="adaptive")
    client.post(
        "/chat", json=dict(scope, message="My name is Arun. My current project is Domino.")
    ).raise_for_status()
    result = client.post("/chat", json=dict(scope, message="What do you know about me?")).json()
    assert "Domino" in result["response_text"]
    assert (
        db_session.get(PromptTrace, UUID(result["request_id"])).accounting["search"]["method"] == "adaptive"
    )
    client.put("/memory/settings", json={"user_id": "reader", "enable_memory": False}).raise_for_status()
    result = client.post("/chat", json=dict(scope, message="What do you know about me?")).json()
    assert "Domino" not in result["response_text"]
    assert db_session.get(PromptTrace, UUID(result["request_id"])) is None


def test_ambiguous_titles_survive_until_a_specific_question():
    history = [
        "My design review is scheduled for Tuesday.",
        "OK",
        "My budget review is scheduled for Thursday.",
        "OK",
    ]
    generic = select(history, "When is my review?")
    assert len(generic["source"]) == 2
    specific = select(history, "When is my design review?")
    assert "Tuesday" in str(specific["prompt"]) and "Thursday" not in str(specific["prompt"])


def test_exact_boundary_and_optional_encoder(monkeypatch):
    import numpy as np

    from app.services import selection

    class FakeEncoder:
        def batch(self, texts, query=False):
            assert len(texts) == 1
            return np.array([[1.0, 0.0]])

    monkeypatch.setenv("CC_ENCODER_PATH", "test")
    monkeypatch.setattr(selection, "encoder", lambda path: FakeEncoder())
    history = ["I commute on a bicycle.", "Great."]
    found = select(history, "What was our mode of transport?")
    assert found["audit"]["dense"] == "fusion"
    assert "bicycle" in str(found["source"])
    assert (
        select(history, "What was our mode of transport?", budget=found["input"])["source"]
        == found["source"]
    )
    below = select(history, "What was our mode of transport?", budget=found["input"] - 1)
    assert not below["source"]
