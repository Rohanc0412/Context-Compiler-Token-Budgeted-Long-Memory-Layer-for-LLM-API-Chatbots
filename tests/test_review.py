from fastapi.testclient import TestClient

from scripts.experiments import save
from scripts.report_chat import reviews
from scripts.review_answers import create


def sample(root):
    save(root / "answers-manifest.json", {"keys": ["one"]})
    save(
        root / "blind/one.json",
        dict(history=["Hi", "Hi"], query="question", A="apple", B="berry", reviewers=[], secret="hidden"),
    )
    save(root / "mapping/one.json", ["recent", "adaptive"])


def test_blind_and_locked(tmp_path):
    sample(tmp_path)

    def client(slot, id):
        return TestClient(create(tmp_path, slot, id, "key"))

    c = client("primary", "r1")
    assert c.get("/sheet").status_code == 403
    h = {"x-session": "key"}
    data = c.get("/sheet", headers=h).json()
    assert set(data) == {"case", "total", "history", "query", "A", "B"}
    grade = dict(correct=True, unsupported=False, stale=False, abstains=False)
    body = dict(
        case=0,
        answerability="answerable",
        facts="fruit",
        choice="tie",
        reason="valid",
        confidence="high",
        A=grade,
        B=grade,
    )

    def send(c, **kwargs):
        return c.post("/sheet", headers=h, json={**body, **kwargs}).status_code

    assert send(c, A=dict(grade, stale=True)) == 422
    assert send(c) == 200 and send(c) == 409
    assert client("primary", "r1").get("/sheet", headers=h).json()["done"]
    assert send(client("second", "r1")) == 409
    assert send(client("second", "r2"), choice="A") == 200
    out = reviews(tmp_path, ["one"])
    assert out["primary_by_case"] == {"tie": 1} and out["agreement"] == 0
    assert "fruit" not in str(out)
