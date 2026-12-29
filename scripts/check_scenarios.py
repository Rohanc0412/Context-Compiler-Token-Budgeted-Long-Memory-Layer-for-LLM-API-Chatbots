"""Exercise the local chatbot on disposable SQLite data, without a hosted client."""

import re
import tempfile
from contextlib import ExitStack
from pathlib import Path

from fastapi.testclient import TestClient

from scripts.chat import create


def acknowledges_missing_details(answer):
    text = answer.casefold().replace("’", "'")
    uncertainty = re.search(
        r"\b(?:unknown|not (?:know|provided|shared|available|mentioned|specified)|"
        r"(?:do not|don't) (?:know|have|see)|haven't (?:shared|given|provided|told|mentioned)|"
        r"no information|no access|cannot (?:tell|access|determine))\b",
        text,
    )
    # Reject mixed answers that abstain on one field but invent a value for another.
    claim = re.search(
        r"\b(?:salary|university(?: name)?|employee id) (?:is|was|might be) "
        r"(?!(?:unknown|not |unavailable|unspecified|missing|private|confidential))\w+",
        text,
    )
    return bool(uncertainty) and not claim and not re.search(r"\d", text)


def run(client):
    failures = []
    scope = dict(user_id="offline-check", session_id="original")
    transcript = []

    def check(ok, label):
        if not ok:
            failures.append(label)
            print("FAIL", label, flush=True)

    def ask(question, budget=1024, *, temporary=False):
        data = dict(scope, message=question, input_budget_tokens=budget)
        response = client.post("/chat", json=data)
        response.raise_for_status()
        result = response.json()
        text = result["response_text"]
        path = f"/ui/sessions/{scope['session_id']}/traces/{result['request_id']}"
        view = client.get(path, params=scope)
        if temporary:
            check(view.status_code == 409, "Temporary trace unavailable")
            print("Temporary", text[:240], flush=True)
            return text.casefold(), ""
        view.raise_for_status()
        trace = view.json()
        count = trace["count"]
        check(count == sum(trace["sections"].values()) and 0 < count <= budget, f"Budget {question}")
        usage = trace["usage"] or {}
        if "prompt_tokens" in usage:
            check(count == usage["prompt_tokens"], f"Provider count {question}")
        print(f"{count}/{budget}", usage.get("mode", "Qwen"), question[:40], "=>", text[:230], flush=True)
        if scope["session_id"] == "original":
            transcript.extend([("user", question), ("assistant", text)])
        history = "\n".join(m["content"] for m in trace["prompt"][1:-1])
        return text.casefold(), history.casefold()

    def contains(value, *expected):
        return all(term in value for term in expected)

    def clean(value):
        return not any(
            term in value for term in ("import nltk", "practical python examples", "def ", "```python")
        )

    ask("My name is Rohan. I am preparing for an AI Engineer role. My current project is ContextCompiler.")
    ask("I prefer short answers with practical Python examples.")
    info = ("rohan", "ai engineer", "contextcompiler")
    answer, history = ask("What do you know about me?")
    check(contains(answer, *info, "short answers", "python"), "Profile recall")
    ask("My technical interview is scheduled for Friday at 3 PM in Hyderabad.")
    for prompt in (
        "Explain how black holes work.",
        "What are the advantages of electric vehicles?",
        "Explain the difference between SQL and NoSQL.",
        "Suggest five healthy breakfast options.",
    ):
        answer, history = ask(prompt)
        check(clean(answer + history), "Unsolicited programming examples")
    old = ("friday", "3 pm", "hyderabad")
    new = ("monday", "11 am", "bangalore")
    answer, history = ask("When and where is my interview?")
    check(contains(answer, *old), "Delayed schedule recall")
    ask(
        "My interview has been rescheduled to Monday at 11 AM in Bangalore. The previous schedule is cancelled."
    )
    answer, history = ask("What is my latest interview schedule?")
    check(contains(answer, *new) and not any(x in answer for x in old), "Corrected schedule")
    check(not any(x in history for x in old), "Stale schedule excluded")
    ask("Task: Complete the FastAPI backend. Task: Write unit tests. Task: Update my resume.")
    ask("I have completed the FastAPI backend.")
    answer, history = ask("What tasks are still pending?")
    check(contains(answer, "unit tests", "resume") and "fastapi" not in answer, "Open tasks")
    for prompt in (
        "Explain transformer architecture in 200 words.",
        "Explain retrieval augmented generation in 200 words.",
        "Explain reinforcement learning in 200 words.",
    ):
        answer, history = ask(prompt, 256)
        check(clean(answer + history), "Programming leakage under pressure")
    query = "Based on our previous conversation, what is my name, career goal, current project and latest interview schedule?"
    for budget in (256, 512, 1024, 2048, 3072):
        # Give each limit exactly the same evidence, with no earlier test answer.
        scope["session_id"] = f"budget-{budget}"
        for role, text in transcript:
            client.post("/events", json=dict(scope, role=role, text=text)).raise_for_status()
        answer, history = ask(query, budget)
        for label, value in (("answer", answer), ("context", history)):
            check(contains(value, *info, *new) and not any(x in value for x in old), f"{label} at {budget}")
    scope["session_id"] = "original"
    answer, _ = ask("What is my current salary, my university name and my employee ID?")
    check(
        acknowledges_missing_details(answer),
        "Unknown personal details",
    )
    before = client.get("/ui/sessions/original", params=scope).json()

    def memory(enabled):
        client.put(
            "/memory/settings", json=dict(user_id=scope["user_id"], enable_memory=enabled)
        ).raise_for_status()

    memory(False)
    answer, _ = ask("What is my name and when is my interview?", temporary=True)
    check(not any(x in answer for x in ("rohan", *new, *old)), "Memory isolation")
    memory(True)
    check(
        before == client.get("/ui/sessions/original", params=scope).json(), "Temporary messages not saved"
    )
    answer, _ = ask("What is my name and when is my interview?")
    check(contains(answer, "rohan", "monday", "11 am"), "Memory restored")
    if failures:
        raise AssertionError(failures)
    print("All seven scenarios passed across five input budgets.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        app = create(Path(tmp) / "scenarios.sqlite3")
        from app.db.session import engine

        stack.callback(engine.dispose)
        run(stack.enter_context(TestClient(app, base_url="http://127.0.0.1")))
