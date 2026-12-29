from uuid import UUID

from app.services.comparison import Fact, Snapshot, Turn, trial
from app.services.compiler import ContextCompiler, WhitespaceTokenCounter


class Counter(WhitespaceTokenCounter):
    model = "mock-llm"


def choose(history, query, budget=100, facts=()):
    snap = Snapshot(
        "u",
        "s",
        0,
        tuple(Turn(UUID(int=i + 1), ("user", "assistant")[i % 2], t) for i, t in enumerate(history)),
        facts,
        "fixed",
        0,
    )
    return trial(ContextCompiler(Counter()), snap, query, "adaptive_v2", budget, generate=False)


def test_v2_rewrite_and_owner():
    r = choose(["Write an invitation", "Join us in Cedar Park."], "Rewrite that in my style.")
    assert "Cedar Park" in str(r["prompt"])
    assert r["audit"]["method"] == "adaptive_v2"
    r = choose(
        ["Mina owns the River project.", "OK"] + ["Move the tables.", "OK"] * 15,
        "Who owns the River project?",
    )
    assert "Mina" in str(r["prompt"])
    assert "Invented" not in str(
        choose(["Hello", "Your employer is Invented."], "What is my employer?")["prompt"]
    )


def test_v2_avoids_stale_and_unrequested_code():
    r = choose(
        ["My review is scheduled for Friday.", "OK", "My review has been rescheduled to Monday.", "Sure."],
        "When is my review?",
    )
    assert "Monday" in str(r["prompt"]) and "Friday" not in str(r["prompt"])
    r = choose(["I prefer Python examples.", "import nltk"], "Explain black holes.")
    assert "nltk" not in str(r["prompt"]) and "Python" not in str(r["prompt"])


def test_v2_budget_constraints_sentence_boundary():
    fact = Fact(UUID(int=22), "constraint", "diet", "Avoid peanuts", ("m",))
    history = ["Hello", "The parcel does not weigh 75 kg. " + "filler " * 270]
    r = choose(history, "Rewrite the parcel description.", 90, (fact,))
    assert "Avoid peanuts" in str(r["prompt"]) and "does not weigh 75 kg." in str(r["prompt"])
    assert r["input"] <= 90
    assert choose([], "test", 1, (fact,))["status"] == "infeasible_budget"
    assert choose([], "hello")["source"] == []


def test_v2_refuses_other_scopes(client, monkeypatch):
    from app.api import routes

    monkeypatch.setattr(routes.settings, "local_context_policy", "adaptive_v2")
    monkeypatch.setattr(routes.settings, "local_chat_path", "fake")
    monkeypatch.setattr(routes.llm_client, "model", "mock-llm", raising=False)
    scope = dict(user_id="one", session_id="demo")
    client.post("/chat", json=dict(scope, message="My name is Oliver.")).raise_for_status()
    for user, session in [("two", "demo"), ("one", "other")]:
        answer = client.post(
            "/chat", json=dict(user_id=user, session_id=session, message="What do you know about me?")
        )
        assert answer.status_code == 200 and "Oliver" not in answer.text
    client.put("/memory/settings", json=dict(user_id="one", enable_memory=False)).raise_for_status()
    result = client.post("/chat", json=dict(scope, message="What do you know about me?"))
    assert result.status_code == 200 and "Oliver" not in result.text


def test_edit_references_previous_program_without_programming_preference():
    history = ["Write a short program", "import statistics"]
    assert "statistics" in str(choose(history, "Rewrite that in my style.")["prompt"])
    # A request to translate a program to prose still needs the original program.
    assert "statistics" in str(choose(history, "Rewrite that without code.")["prompt"])
    assert "statistics" not in str(choose(history, "Explain photosynthesis without code.")["prompt"])
    assert "statistics" not in str(choose(history, "What is my employer?")["prompt"])
