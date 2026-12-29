import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.api.compare import get_compiler, principal
from app.api.workspace import router
from app.db import models
from app.db.session import Base, get_db
from app.services.compiler import ContextCompiler, WhitespaceTokenCounter

BASE = dict(user_id="u", session_id="s", message="What color did I choose?")


def event(**kwargs):
    return models.Event(
        **{**dict(user_id="u", session_id="s", role="user", text="Blue. m@example.com"), **kwargs}
    )


class Model(WhitespaceTokenCounter):
    model = "mock-llm"
    calls = 0
    action = None

    def generate(self, messages, limit, *, seed):
        self.calls += 1
        if self.calls == 1 and self.action:
            self.action()
        return "Blue m@example.com", dict(
            prompt_tokens=self.count(messages[0].content),
            completion_tokens=2,
            encode_ms=0,
            generation_ms=1,
            queue_ms=0,
        )


@pytest.fixture
def setup(db_session):
    db_session.add_all(
        [
            event(),
            event(user_id="other", text="secret"),
            event(session_id="other", text="secret"),
            event(visible=False, text="secret"),
        ]
    )
    db_session.commit()
    model = Model()
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[principal] = lambda: "u"
    app.dependency_overrides[get_compiler] = lambda: ContextCompiler(model)
    with TestClient(app) as client:
        yield client, model


def counts(db):
    return {t.name: db.scalar(select(func.count()).select_from(t)) for t in Base.metadata.sorted_tables}


def test_read_only_scope_and_masks(setup, db_session):
    client, model = setup
    before = counts(db_session)
    response = client.post("/ui/compare", json=BASE)
    response.raise_for_status()
    assert response.headers["cache-control"] == "no-store"
    assert "secret" not in response.text and "m@example.com" not in response.text
    assert "redacted-email" in response.text
    assert response.json()["comparable"] and model.calls == 2
    examples = client.get("/ui/examples").json()
    assert set(examples) == {"recall", "correction", "rewrite"}
    for key, demo in examples.items():
        result = client.post("/ui/compare", json=dict(BASE, example=key, message=demo["question"]))
        assert result.json()["comparable"] and "redacted-email" not in str(
            result.json()["trials"][0]["prompt"]
        )
    assert before == counts(db_session)


def test_invalid_inputs_never_generate(setup, db_session):
    client, model = setup
    for fields, status in [
        ({"user_id": "other"}, 403),
        ({"session_id": "missing"}, 404),
        ({"message": "  "}, 422),
        ({"message": "a" * 8001}, 422),
        ({"example": "other"}, 422),
        ({"input_budget_tokens": 23}, 422),
    ]:
        assert client.post("/ui/compare", json={**BASE, **fields}).status_code == status
    oversized = client.post("/ui/compare", json=dict(BASE, message="x " * 600)).json()
    assert not oversized["comparable"] and all(
        t["status"] == "infeasible_budget" for t in oversized["trials"]
    )
    db_session.add(models.UserConfig(user_id="u", enable_memory=False))
    db_session.commit()
    for key in ("recall", None):
        assert client.post("/ui/compare", json=dict(BASE, example=key)).status_code == 409
    assert not model.calls


@pytest.mark.parametrize("change", ["delete", "disable", "append", "epoch"])
def test_snapshot_changes_discarded(setup, db_session, change):
    client, model = setup

    def mutate():
        if change == "delete":
            db_session.query(models.Event).filter_by(session_id="s").delete()
        elif change == "append":
            db_session.add(event(text="Red"))
        else:
            db_session.add(models.UserConfig(user_id="u", enable_memory=change != "disable", epoch=2))
        db_session.commit()

    model.action = mutate
    res = client.post("/ui/compare", json=BASE)
    assert res.status_code == 409 and "Blue" not in res.text


def test_preserve_successful_side(setup):
    client, model = setup

    def fail():
        raise TimeoutError

    model.action = fail
    result = client.post("/ui/compare", json=BASE).json()
    assert not result["comparable"] and result["tokens_saved"] is None
    assert [t["status"] for t in result["trials"]] == ["timeout", "ok"]
    assert result["trials"][1]["answer"].startswith("Blue")


def test_local_portfolio_only_public_paths(setup, monkeypatch, tmp_path):
    import app.api.workspace as workspace

    monkeypatch.setattr(workspace, "ROOT", tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/portfolio.html").write_text("test")
    (tmp_path / "docs/private.html").write_text("hidden")
    client, _ = setup
    assert client.get("/ui/portfolio/portfolio.html").text == "test"
    assert client.get("/ui/portfolio/private.html").status_code == 404
    assert client.get("/ui/portfolio/%2e%2e/.env").status_code == 404
