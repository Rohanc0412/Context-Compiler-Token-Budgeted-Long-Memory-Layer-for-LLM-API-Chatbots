import json
from types import SimpleNamespace

import pytest

from app.api import routes
from scripts import compose_smoke as smoke


def test_summary_probe_checks_content_and_deletion(client, monkeypatch):
    # Exercise the HTTP contract locally. Only Compose tests the queue itself.
    monkeypatch.setattr(routes.settings, "summary_interval", 1)
    calls = []

    def request(path, payload=None):
        calls.append(path)
        result = client.get(path) if payload is None else client.post(path, json=payload)
        result.raise_for_status()
        return result.json()

    monkeypatch.setattr(smoke, "request", request)
    smoke.verify_worker()
    assert calls[-2] == "/memory/delete"
    assert calls[-1].startswith("/memory/export?")


def test_worker_timeout_still_deletes(monkeypatch):
    calls = []

    def request(path, payload=None):
        calls.append(path)
        return {"response_text": "mock", "summaries": []}

    clock = iter([0, 46])
    monkeypatch.setattr(smoke, "request", request)
    monkeypatch.setattr(smoke, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    with pytest.raises(TimeoutError):
        smoke.verify_worker()
    assert calls[-1] == "/memory/delete"


@pytest.mark.parametrize("unsafe", [True, False])
def test_isolation_and_scoped_cleanup(monkeypatch, unsafe):
    calls = []
    settings = {
        "ASYNC_SUMMARIES": "true",
        "ENABLE_OPENAI_CLIENT": "false",
        "DATABASE_URL": "postgresql://db/compiler_ci",
    }
    services = {name: {"environment": settings} for name in ["api", "worker"]}
    if unsafe:
        services["api"]["ports"] = ["8000:8000"]

    def execute(cmd, **kwargs):
        if cmd[1] == "info":
            return
        calls.append(cmd)
        assert kwargs["env"]["COMPILER_ENV_FILE"] == ".env.example"
        if "up" in cmd:
            raise smoke.subprocess.CalledProcessError(1, cmd)
        return SimpleNamespace(stdout=json.dumps({"services": services}))

    monkeypatch.setattr(smoke.subprocess, "run", execute)
    with pytest.raises(RuntimeError if unsafe else smoke.subprocess.CalledProcessError):
        smoke.run()
    assert len({cmd[cmd.index("-p") + 1] for cmd in calls}) == 1
    if unsafe:
        assert len(calls) == 1
    else:
        assert "down" in calls[-1] and "-v" in calls[-1]
