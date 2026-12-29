"""Exercise the migrated PostgreSQL schema with deterministic local vectors."""

import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import text as sql
from sqlalchemy.orm.attributes import flag_modified

from app.api import routes
from app.db import models
from app.db.session import SessionLocal, engine
from app.main import app
from app.services.embedding import BaseEmbeddingProvider


class FixtureVectors(BaseEmbeddingProvider):
    def embed(self, text):
        relevant = "Cedarwood" in text or "venue" in text
        return ([1.0, 0.0] if relevant else [0.0, 1.0]) + [0.0] * 1534


def check_catalog():
    with engine.connect() as connection:
        assert connection.scalar(sql("SELECT extversion FROM pg_extension WHERE extname='vector'"))
        indexes = dict(
            connection.execute(
                sql("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname=current_schema()")
            ).all()
        )
        assert "USING gin" in indexes["ix_chunk_fts"]
        assert "USING hnsw" in indexes["ix_embedding_small"]
        assert {"ix_history_scope", "ix_memory_scope"} <= indexes.keys()


def check_vectors(scope, other):
    # Isolate the dense path. Neither a lexical hit nor transcript fallback can pass this check.
    with SessionLocal() as db:
        for owner, label in [
            (scope, "wrong model"),
            (scope, "short vector"),
            (other, "other tenant"),
            (scope, "unrelated"),
        ]:
            routes.event_store.store_event(db, **owner, role="user", text=label)
        rows = (
            db.query(models.Embedding, models.EventChunk.chunk_text)
            .join(models.EventChunk, models.EventChunk.chunk_id == models.Embedding.chunk_id)
            .join(models.Event, models.Event.id == models.EventChunk.event_id)
            .filter(models.Event.user_id.in_([scope["user_id"], other["user_id"]]))
        )
        for embedding, label in rows:
            if label == "wrong model":
                embedding.model_name = "different-model"
            if label != "unrelated":
                embedding.embedding_vector = [1.0, 0.0] + [0.0] * (0 if label == "short vector" else 1534)
                # Skip array equality when the fixture deliberately changes dimensions.
                flag_modified(embedding, "embedding_vector")
        db.commit()
        chunks, _ = routes.retrieval_service.retrieve(db, **scope, query_text="venue", top_k=10)
        assert [c.chunk_text for c in chunks] == ["unrelated"]
        routes.event_store.store_event(db, **scope, role="user", text="Meeting in Cedarwood")
        chunks, _ = routes.retrieval_service.retrieve(db, **scope, query_text="venue", top_k=1)
        assert [c.chunk_text for c in chunks] == ["Meeting in Cedarwood"]
        db.commit()


def check_concurrent(client, scope):
    data = dict(scope, role="user", text="Task: prepare concurrent report")

    def write(key):
        result = client.post("/events", json=data, headers={"Idempotency-Key": key})
        result.raise_for_status()
        return result.json()["event_id"]

    with ThreadPoolExecutor(2) as pool:
        first, duplicate = pool.map(write, ["one", "one"])
        assert first == duplicate
        additions = list(pool.map(write, ["two", "three"]))
    result = client.get("/memory/export", params=scope).json()["memories"]
    assert len(result) == 1 and set(result[0]["source_event_ids"]) == {first, *additions}


def run():
    if (
        engine.dialect.name != "postgresql"
        or engine.url.database != "compiler_ci"
        or os.getenv("ALLOW_TEST_DATABASE") != "1"
        or routes.settings.enable_openai_client
    ):
        raise RuntimeError("Use only the disposable compiler_ci database with mock providers")
    check_catalog()
    provider = FixtureVectors()
    routes.event_store.embedder = provider
    routes.retrieval_service.provider = provider
    scope = {"user_id": str(uuid4()), "session_id": "pg"}
    other = dict(scope, user_id=str(uuid4()))
    with TestClient(app) as client:
        try:
            check_vectors(scope, other)
            check_concurrent(client, scope)
            for text in ["Task: prepare report"] + [f"Document {i}" for i in range(15)]:
                client.post("/events", json=dict(scope, role="user", text=text)).raise_for_status()
            for question in ["Which venue?", "Which meeting?"]:
                result = client.post("/compile", json=dict(scope, message=question))
                result.raise_for_status()
                assert "Cedarwood" in result.json()["compiled_prompt"]
            client.post("/summaries/run", json=scope).raise_for_status()
            assert client.get("/memory/export", params=scope).json()["memories"]
        finally:
            client.post("/memory/delete", json=scope).raise_for_status()
            client.post("/memory/delete", json=other).raise_for_status()
        assert not client.get("/memory/export", params=scope).json()["memories"]


if __name__ == "__main__":
    run()
