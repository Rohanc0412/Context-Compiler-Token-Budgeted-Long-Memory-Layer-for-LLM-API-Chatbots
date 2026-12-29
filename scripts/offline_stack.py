"""Local-only smoke test. Two cached images and a host-side Python worker."""

import os
import secrets
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory


def verify():
    from dramatiq import Worker
    from fastapi.testclient import TestClient

    from app.main import app
    from app.worker import broker

    scope = {"user_id": "isolated", "session_id": "recovery"}
    with TestClient(app) as client:
        for msg in ("Task: prepare briefing", "Task: book room"):
            client.post("/chat", json=dict(scope, message=msg)).raise_for_status()
        assert not client.get("/memory/export", params=scope).json()["summaries"]
        print("Verified writes while broker stopped", flush=True)
        subprocess.run(
            ["docker", "start", os.environ["CC_TEST_REDIS_ID"]], check=True, stdout=subprocess.DEVNULL
        )
        time.sleep(2)
        worker = Worker(broker, worker_threads=1)
        worker.start()
        try:
            for _ in range(80):
                summaries = client.get("/memory/export", params=scope).json()["summaries"]
                if summaries:
                    break
                time.sleep(0.5)
            assert (
                len(summaries) == 1
                and summaries[0]["summary"]["key_context"][-2]["text"] == "Task: book room"
            )
            client.post("/memory/delete", json=scope).raise_for_status()
            assert not client.get("/memory/export", params=scope).json()["summaries"]
        finally:
            worker.stop()
    print("Recovered and deleted pending summary")


def run():
    if not subprocess.check_output(
        ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], text=True
    ).startswith(("npipe:", "unix:")) or os.getenv("DOCKER_HOST"):
        raise RuntimeError("Local Docker context required")
    with TemporaryDirectory() as tmp:
        import socket

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        pwd = secrets.token_hex(20)
        path = Path(tmp) / "compose.yaml"
        path.write_text(
            f"""services:
  db:
    image: pgvector/pgvector:0.8.7-pg16
    ports: ["127.0.0.1::5432"]
    environment:
      POSTGRES_USER: app
      POSTGRES_DB: compiler_ci
      POSTGRES_PASSWORD: {pwd}
    healthcheck:
      test: ["CMD-SHELL","pg_isready -U app -d compiler_ci"]
      interval: 2s
      retries: 20
  redis:
    image: redis:7.4.12-alpine
    ports: ["127.0.0.1:{port}:6379"]
""",
            encoding="utf8",
        )
        base = [
            "docker",
            "compose",
            "--project-directory",
            tmp,
            "-p",
            "cc-local-" + secrets.token_hex(10),
            "-f",
            str(path),
        ]

        def compose(*args):
            return subprocess.check_output(base + list(args), text=True, timeout=100).strip()

        def py(*args):
            subprocess.run([sys.executable, "-m", *args], env=env, check=True, timeout=120)

        try:
            compose("up", "--pull", "never", "--no-build", "-d", "--wait")
            db = compose("port", "db", "5432")
            redis = compose("port", "redis", "6379")
            assert db.startswith("127.0.0.1:") and redis.startswith("127.0.0.1:")
            env = dict(
                os.environ,
                DATABASE_URL=f"postgresql+psycopg2://app:{pwd}@{db}/compiler_ci",
                ALLOW_TEST_DATABASE="1",
                ENVIRONMENT="local",
                API_KEYS="{}",
                OPERATOR_IDS="[]",
                LOCAL_CHAT_PATH="",
                ENABLE_OPENAI_CLIENT="false",
                OPENAI_API_KEY="",
                OPENROUTER_API_KEY="",
                ASYNC_SUMMARIES="false",
                LOCAL_EMBEDDING_PATH="",
                SEARCH_METHOD="fusion",
                USE_LLM_SUMMARY="false",
                LLM_MEMORY_EXTRACTOR_ENABLED="false",
                WORKER_BROKER=f"redis://{redis}/0",
                REDIS_URL=f"redis://{redis}/0",
                SUMMARY_INTERVAL="1",
                OUTBOX_DELAY="2",
            )
            for action, rev in (("upgrade", "head"), ("downgrade", "0001_init"), ("upgrade", "head")):
                py("alembic", action, rev)
            py("scripts.postgres_smoke")
            env.update(ASYNC_SUMMARIES="true", CC_TEST_REDIS_ID=compose("ps", "-q", "redis"))
            compose("stop", "redis")
            py("scripts.offline_stack", "--worker")
        finally:
            compose("down", "--volumes", "--timeout", "5")
    print("Local stack removed. Cached images preserved.")


if __name__ == "__main__":
    if (
        sys.argv[1:] == ["--worker"]
        and os.getenv("ALLOW_TEST_DATABASE") == "1"
        and os.getenv("CC_TEST_REDIS_ID")
    ):
        verify()
    else:
        run()
