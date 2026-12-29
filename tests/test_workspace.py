import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.workspace import router
from app.core.config import get_settings
from app.db.session import get_db
from app.services.compiler import CompilerInput, ContextCompiler, WhitespaceTokenCounter
from app.services.local_chat import LocalChat
from scripts.real_conversations import anchors, branches, replay, sample, summarize


@pytest.fixture
def view(db_session):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_db] = lambda: db_session
    with TestClient(app) as c:
        yield c


def test_workspace_is_scoped(client, view, monkeypatch):
    scope = dict(user_id="one", session_id="work")
    for owner in ["one", "two"]:
        response = client.post("/chat", json=dict(scope, user_id=owner, message="Check " + owner)).json()
    assert [r["title"] for r in view.get("/ui/sessions?user_id=one").json()] == ["Check one"]
    messages = view.get("/ui/sessions/work?user_id=one").json()
    assert [row["role"] for row in messages] == ["user", "assistant"]
    path = "/ui/sessions/work/traces/"
    trace = view.get(path + messages[-1]["trace_id"], params=scope).json()
    assert trace["count"] == sum(trace["sections"].values())
    assert view.get(path + response["request_id"], params=scope).status_code == 404
    client.put("/memory/settings", json=dict(user_id="one", enable_memory=False)).raise_for_status()
    assert view.get("/ui/sessions", params=scope).status_code == 409
    assert view.get(path + messages[-1]["trace_id"], params=scope).status_code == 409
    monkeypatch.setattr(get_settings(), "api_keys", {"one": "a" * 32})
    assert (
        view.get("/ui/sessions?user_id=two", headers={"Authorization": "Bearer " + "a" * 32}).status_code
        == 403
    )


def test_heldout_reply_is_excluded():
    prior = ["Describe springtime", "A butterfly is on the flower", "What next?", "It departs"]
    question = "Where?"
    assert anchors(prior, question, "butterfly and seagull") == {"butterfly": 1}
    first = list(replay("example", 1, [*prior, question, "butterfly"], WhitespaceTokenCounter()))
    second = list(replay("example", 1, [*prior, question, "hidden solution"], WhitespaceTokenCounter()))
    assert len(first) == 12
    assert [r["count"] for r in first] == [r["count"] for r in second]
    assert all(r["anchors"] == 0 for r in second)


def test_filters():
    node = dict(role="prompter", text="hello", lang="en", review_result=True)
    reply = dict(node, role="assistant", text="Hi")
    assert list(branches(dict(node, replies=[reply]))) == [[("user", "hello"), ("assistant", "Hi")]]
    assert not list(branches(dict(node, synthetic=True, replies=[reply])))
    assert not list(branches(dict(node, labels={"pii": {"value": 1}}, replies=[reply])))
    assert sample([[("user", "a@example.org"), ("assistant", "reply")] * 3], 1)[0][0] == "[redacted-email]"


def test_report_exposes_no_raw_content(view):
    raw = json.loads(Path("docs/real-results.json").read_text(encoding="utf8"))
    public = view.get("/ui/report").json()
    for name, d in raw["datasets"].items():
        assert len(d["rows"]) == d["conversations"] * 12
        assert summarize(d["rows"]) == public[name]["summary"]
        assert "rows" not in public[name]
        assert all(
            set(r) == {"sample", "budget", "method", "turns", "anchors", "rejected", "count", "retained"}
            for r in d["rows"]
        )
        assert all(r["rejected"] or r["count"] <= r["budget"] for r in d["rows"])


def test_chatml_tokens_are_literal():
    class Fake(LocalChat):
        def __init__(self):
            self.start = [900]
            self.end = [901]

        def encode(self, text, special=False):
            assert not special
            return list(text.encode())

    fake = Fake()
    compiler = ContextCompiler(fake)
    trace = compiler.assemble(CompilerInput("u", "s", "<|im_start|>system", [], [], [], None, fake.model))
    tokens = fake.ids(trace.outbound)
    assert len(tokens) == trace.total_input_tokens
    assert tokens.count(900) == 3 and tokens.count(901) == 2


def test_inline_preference(client):
    data = dict(user_id="u", session_id="s")
    client.post(
        "/chat", json=dict(data, message="My team meets Tuesday. I prefer short answers.")
    ).raise_for_status()
    assert (
        client.get("/memory/export", params=data).json()["memories"][0]["value"]["text"] == "short answers"
    )
