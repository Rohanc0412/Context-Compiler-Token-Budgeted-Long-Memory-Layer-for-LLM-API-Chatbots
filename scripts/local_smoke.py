"""Run the optional local encoder against a fresh, disposable pgvector container."""

import os
import secrets
import subprocess
import sys
from time import sleep


def verify():
    import torch

    from app.db import models
    from app.db.session import SessionLocal, engine
    from app.services.embedding import MockEmbeddingProvider, local_provider
    from app.services.event_store import EventStore
    from app.services.retrieval import RetrievalService
    from scripts.reembed import reembed

    torch.set_num_threads(8)
    assert engine.url.database == "compiler_ci" and engine.url.host == "127.0.0.1"
    provider = local_provider(os.environ["LOCAL_EMBEDDING_PATH"])
    with SessionLocal() as db:
        assert db.query(models.Event).count() == 0
        store = EventStore()
        store.embedder = MockEmbeddingProvider()
        for message in ("The meeting room is Cedarwood.", "Lunch is at noon.", "The train is delayed."):
            store.store_event(db, "fixture", "work", "user", message)
        store.store_event(db, "other", "work", "user", "The private meeting room is Birch.")
        db.commit()
        assert reembed("fixture", batch=1, max_batches=1) == 1
        assert db.query(models.Embedding).filter_by(model_name=provider.model).count() == 1
        assert reembed("fixture", batch=1) == 2
        assert reembed("fixture", batch=1) == 0
        assert db.query(models.Embedding).filter_by(model_name="mock-embedding").count() == 1
        for method in ("exact", "approximate", "fusion", "diverse"):
            chunks, _ = RetrievalService(provider).retrieve(
                db, "fixture", "work", "Which meeting room?", top_k=1, method=method
            )
            assert chunks and "Cedarwood" in chunks[0].chunk_text
        print("Local 768-dimensional retrieval and interrupted re-indexing passed")


def run():
    if not os.getenv("LOCAL_EMBEDDING_PATH"):
        raise SystemExit("Set LOCAL_EMBEDDING_PATH to the pinned local snapshot")
    password = secrets.token_hex(24)
    env = dict(
        os.environ,
        POSTGRES_PASSWORD=password,
        POSTGRES_DB="compiler_ci",
        POSTGRES_USER="app",
        ENABLE_OPENAI_CLIENT="false",
        LLM_MEMORY_EXTRACTOR_ENABLED="false",
        USE_LLM_SUMMARY="false",
        ALLOW_TEST_DATABASE="1",
        HF_HUB_OFFLINE="1",
        MEMORY_GATE_PRETRAINED_ENABLED="false",
        SPACY_MATCHER_ENABLED="false",
        API_KEYS="{}",
        ENVIRONMENT="local",
        ASYNC_SUMMARIES="false",
        SEARCH_METHOD="fusion",
    )
    container = subprocess.check_output(
        [
            "docker",
            "run",
            "--rm",
            "-d",
            "--pull=never",
            "-p",
            "127.0.0.1::5432",
            "-e",
            "POSTGRES_PASSWORD",
            "-e",
            "POSTGRES_USER",
            "-e",
            "POSTGRES_DB",
            "pgvector/pgvector:pg16",
        ],
        text=True,
        env=env,
    ).strip()
    try:
        port = int(
            subprocess.check_output(["docker", "port", container, "5432/tcp"], text=True).split(":")[-1]
        )
        env["DATABASE_URL"] = f"postgresql+psycopg2://app:{password}@127.0.0.1:{port}/compiler_ci"
        for _ in range(50):
            if (
                subprocess.run(
                    [
                        "docker",
                        "exec",
                        container,
                        "pg_isready",
                        "-h",
                        "127.0.0.1",
                        "-U",
                        "app",
                        "-d",
                        "compiler_ci",
                    ],
                    capture_output=True,
                ).returncode
                == 0
            ):
                break
            sleep(0.5)
        else:
            raise RuntimeError("Scratch PostgreSQL startup failed")
        subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], env=env, check=True)
        os.environ.update(env)
        verify()
    finally:
        subprocess.run(["docker", "stop", container], check=True, stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    run()
