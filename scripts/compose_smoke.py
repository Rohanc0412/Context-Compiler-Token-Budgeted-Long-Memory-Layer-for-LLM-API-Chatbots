"""Exercise an isolated Compose stack using only the standard library on the host."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]


def request(path, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = Request("http://127.0.0.1:8000" + path, body, {"Content-Type": "application/json"})
    with urlopen(req, timeout=10) as response:
        return json.load(response)


def verify_worker():
    scope = {"user_id": str(uuid4()), "session_id": "async"}
    export = "/memory/export?" + urlencode(scope)
    try:
        message = "Task: prepare the Cedarwood report"
        answer = request("/chat", dict(scope, message=message))["response_text"]
        deadline = time.monotonic() + 45
        while True:
            summaries = request(export)["summaries"]
            if summaries:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("No worker summary after 45 seconds")
            time.sleep(0.5)
        events = summaries[0]["summary"]["key_context"]
        if len(summaries) != 1 or [(e["role"], e["text"]) for e in events] != [
            ("user", message),
            ("assistant", answer),
        ]:
            raise RuntimeError("Summary does not match the submitted turn")
    finally:
        request("/memory/delete", scope)
    result = request(export)
    if result["summaries"] or result["memories"]:
        raise RuntimeError("Deleted records still present")


def recovery(scope, stage):
    export = "/memory/export?" + urlencode(scope)
    if stage == "enqueue":
        for message in ("Task: prepare briefing", "Task: book room"):
            request("/chat", dict(scope, message=message))
        assert not request(export)["summaries"]
    else:
        deadline = time.monotonic() + 55
        while time.monotonic() < deadline:
            summaries = request(export)["summaries"]
            if summaries:
                assert len(summaries) == 1
                assert summaries[0]["summary"]["key_context"][-2]["text"] == "Task: book room"
                request("/memory/delete", scope)
                return
            time.sleep(0.5)
        raise TimeoutError("Outbox recovery failed")


def run(check_only=False, scale=False):
    project = "compiler-smoke-" + uuid4().hex
    base = [
        "docker",
        "compose",
        "--env-file",
        ".env.example",
        "-p",
        project,
        "-f",
        "docker-compose.yml",
        "-f",
        "compose.smoke.yml",
    ]
    env = dict(os.environ, COMPILER_ENV_FILE=".env.example")

    def compose(*args, **options):
        return subprocess.run(base + list(args), cwd=ROOT, env=env, check=True, **options)

    config = json.loads(compose("config", "--format", "json", capture_output=True).stdout)
    services = config["services"]
    if any(service.get("ports") for service in services.values()):
        raise RuntimeError("Smoke stack must not publish host ports")
    for name in ("api", "worker"):
        settings = services[name]["environment"]
        if (
            settings["ASYNC_SUMMARIES"] != "true"
            or settings["ENABLE_OPENAI_CLIENT"] != "false"
            or not settings["DATABASE_URL"].endswith("/compiler_ci")
            or settings.get("OPENAI_API_KEY")
            or settings.get("OPENROUTER_API_KEY")
        ):
            raise RuntimeError("Expected disposable database, async worker and mock providers")
    if check_only:
        print("Isolated Compose configuration verified")
        return
    subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], check=True)
    try:
        compose("build", "api", "worker")
        compose("up", "--wait", "--wait-timeout", "120", "db", "redis")
        # The API entrypoint migrates back to head after this rollback.
        for action, revision in (("upgrade", "head"), ("downgrade", "0001_init")):
            compose("run", "--rm", "--no-deps", "-T", "api", "alembic", action, revision)
        compose("up", "--wait", "--wait-timeout", "120")
        if scale:
            compose("exec", "-T", "-e", "ISOLATED_SCALE=1", "api", "python", "-m", "scripts.scale")
            compose("cp", "api:/tmp/scale.json.gz", "docs/scale.json.gz")
            return
        compose("exec", "-T", "api", "python", "-m", "scripts.postgres_smoke")
        compose("exec", "-T", "api", "python", "-m", "scripts.compose_smoke", "--inside")
        compose("stop", "worker", "redis")
        probe = ["exec", "-T", "api", "python", "-m", "scripts.compose_smoke", "--recovery"]
        compose(*probe, "enqueue")
        compose("up", "-d", "--wait", "redis", "worker")
        compose(*probe, "verify")
        print("Migration round trip, vector search, async summary, deletion and broker recovery verified")
    except subprocess.CalledProcessError:
        status = compose(
            "ps", "-a", "--format", "{{.Service}} {{.State}} {{.Health}}", capture_output=True, text=True
        )
        (ROOT / "smoke-failure.log").write_text(status.stdout, encoding="utf8")
        print(status.stdout)
        raise
    finally:
        compose("down", "-v", "--rmi", "local", "--timeout", "10")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--recovery", choices=["enqueue", "verify"])
    parser.add_argument("--scale", action="store_true")
    args = parser.parse_args()
    if args.inside or args.recovery:
        if os.getenv("ALLOW_TEST_DATABASE") != "1" or os.getenv("ASYNC_SUMMARIES") != "true":
            raise SystemExit("Expected an isolated worker test")
        if args.recovery:
            recovery(dict(user_id="smoke-recovery", session_id="offline"), args.recovery)
        else:
            verify_worker()
    else:
        run(args.check, args.scale)
