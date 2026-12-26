import json
from collections import Counter

import httpx
import pytest

from app.services.compiler import WhitespaceTokenCounter
from app.services.paired_eval import run
from app.services.scenarios import cases
from scripts import live_pilot as live


def test_balanced_set():
    for n in (20, 100, 1000):
        items = list(cases(n))
        assert items == list(cases(n)) and len({c.key for c in items}) == 144
        assert len({c.fact for c in items}) == 144
        assert Counter(c.position for c in items if c.answer) == dict(early=40, middle=40, recent=40)
        assert sum(c.paraphrase for c in items) == 72
        for c in items:
            assert (c.target >= n - 5) == (c.position == "recent")
            if c.answer:
                assert c.answer.casefold() not in c.question.casefold()
                assert c.answer in c.fact


def test_recent_and_unknown_controls():
    rows = list(
        run(
            WhitespaceTokenCounter(),
            [20],
            [256],
            select=lambda c: c.family in ("unknown", "location") and c.key.endswith("/0"),
        )
    )
    assert len(rows) == 24
    for r in rows:
        assert r["input_count"] <= 256
        if not r["answerable"]:
            assert r["retained"] is None
        elif r["method"] == "recent":
            assert r["retained"] == (r["position"] == "recent")


def test_frozen_pilot_design():
    rows = json.loads(live.FIXTURES.read_text())
    assert len(rows) == 48
    assert len({r["case"] for r in rows}) == 12
    assert all(sum(r["case"] == key for r in rows) == 4 for key in {r["case"] for r in rows})
    assert sum(r["expected"] is None for r in rows) == 8
    assert all(r["case"].startswith("9301/") for r in rows)


def test_pilot_free_only_and_resume(tmp_path):
    items = json.loads(live.FIXTURES.read_text())
    path = tmp_path / "responses.jsonl"
    sent = []

    def respond(req):
        if req.url.path.endswith("/key"):
            return httpx.Response(200, json={"data": {"free_model_daily_requests": {"remaining": 50}}})
        if req.method == "GET":
            return httpx.Response(
                200, json={"data": [{"id": live.MODEL, "pricing": {"prompt": "0", "completion": "0"}}]}
            )
        body = json.loads(req.content)
        assert body["model"] == live.MODEL and live.MODEL.endswith(":free")
        assert not body["provider"]["allow_fallbacks"]
        assert not any(body["provider"]["max_price"].values())
        assert body["messages"] == [dict(role="user", content=items[len(sent)]["prompt"])]
        assert req.headers["Authorization"] == "Bearer test-only"
        sent.append(req)
        return httpx.Response(
            200,
            json={
                "model": live.MODEL,
                "usage": {"cost": 0},
                "choices": [{"finish_reason": "stop", "message": {"content": "UNKNOWN"}}],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        assert (
            live.run(items, client, "test-only", path, limit=3, pause=lambda _: None)["completed_pairs"]
            == 0
        )
        stats = live.run(items, client, "test-only", path, pause=lambda _: None)
        assert live.run(items, client, "test-only", path) == stats
    assert len(sent) == 48 and "test-only" not in path.read_text()
    assert stats["completed_pairs"] == 12
    for m in stats["methods"].values():
        assert m["answer_accuracy"] == {"correct": 0, "total": 10}
        assert m["unknown_abstention"] == {"correct": 2, "total": 2}


@pytest.mark.parametrize("price", ["1", None])
def test_paid_or_missing_price_aborts(price):
    def handler(req):
        assert req.method == "GET"
        data = (
            [] if price is None else [{"id": live.MODEL, "pricing": {"prompt": "0", "completion": price}}]
        )
        return httpx.Response(200, json={"data": data})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client, pytest.raises(RuntimeError):
        live.verify_free(client)
