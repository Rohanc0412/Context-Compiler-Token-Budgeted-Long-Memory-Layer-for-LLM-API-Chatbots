import json

import httpx
import pytest

from scripts import live_pilot as pilot


def fake_client(statuses, sent, remaining=50):
    def handle(req):
        if req.url.path.endswith("/key"):
            return httpx.Response(
                200, json={"data": {"free_model_daily_requests": {"remaining": remaining}}}
            )
        if req.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": name, "pricing": {"prompt": "0", "completion": "0"}}
                        for name in (pilot.MODEL, pilot.ALTERNATE)
                    ]
                },
            )
        model = json.loads(req.content)["model"]
        sent.append(model)
        status = statuses.pop(0)
        if status != 200:
            return httpx.Response(429, headers={"Retry-After": "12"}, json={"error": {"message": status}})
        return httpx.Response(
            200,
            json={
                "model": model,
                "choices": [{"finish_reason": "stop", "message": {"content": "UNKNOWN"}}],
            },
        )

    return httpx.Client(transport=httpx.MockTransport(handle))


def test_free_quota_stops_before_inference(tmp_path):
    sent = []
    with fake_client([], sent, remaining=0) as client, pytest.raises(RuntimeError, match="quota exhausted"):
        pilot.run(json.loads(pilot.FIXTURES.read_text()), client, "test", tmp_path / "results")
    assert sent == []


def test_upstream_busy_then_resume_same_model(tmp_path):
    sent = []
    waits = []
    path = tmp_path / "results"
    items = json.loads(pilot.FIXTURES.read_text())
    with fake_client(["upstream", "upstream", 200, 200], sent) as client:
        for _ in range(2):
            pilot.run(items, client, "test", path, 1, waits.append)
    assert sent == [pilot.MODEL, pilot.MODEL, pilot.ALTERNATE, pilot.ALTERNATE]
    assert waits == [12, 12]
    assert len(path.read_text().splitlines()) == 2


def test_no_switch_after_first_response(tmp_path):
    sent = []
    path = tmp_path / "results"
    with (
        fake_client([200] + ["upstream"] * 5, sent) as client,
        pytest.raises(RuntimeError, match="Provider busy"),
    ):
        pilot.run(json.loads(pilot.FIXTURES.read_text()), client, "test", path, 2, lambda _: None)
    assert sent == [pilot.MODEL] * 6
    assert len(path.read_text().splitlines()) == 1


def test_account_limit_never_switches(tmp_path):
    sent = []
    with (
        fake_client(["free-models-per-day"], sent) as client,
        pytest.raises(RuntimeError, match="quota exhausted"),
    ):
        pilot.run(json.loads(pilot.FIXTURES.read_text()), client, "test", tmp_path / "results")
    assert sent == [pilot.MODEL]
