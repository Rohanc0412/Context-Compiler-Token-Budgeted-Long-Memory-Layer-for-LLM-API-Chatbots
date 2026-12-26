"""Exercise the migrated PostgreSQL schema with deterministic local vectors."""

import os
from uuid import uuid4

from fastapi.testclient import TestClient

from app.api import routes
from app.db.session import engine
from app.main import app
from app.services.embedding import BaseEmbeddingProvider


class FixtureVectors(BaseEmbeddingProvider):
    def embed(self, text):
        relevant = "Cedarwood" in text or "venue" in text
        return ([1.0, 0.0] if relevant else [0.0, 1.0]) + [0.0] * 1534


def run():
    if (
        engine.dialect.name != "postgresql"
        or engine.url.database != "compiler_ci"
        or os.getenv("ALLOW_TEST_DATABASE") != "1"
        or routes.settings.enable_openai_client
    ):
        raise RuntimeError("Use only the disposable compiler_ci database with mock providers")
    provider = FixtureVectors()
    routes.event_store.embedder = provider
    routes.retrieval_service.provider = provider
    scope = {"user_id": str(uuid4()), "session_id": "pg"}
    with TestClient(app) as client:
        try:
            for text in ["Meeting in Cedarwood", "Task: prepare report"] + [
                f"Document {i}" for i in range(15)
            ]:
                client.post("/events", json=dict(scope, role="user", text=text)).raise_for_status()
            for question in ["Which venue?", "Which meeting?"]:
                result = client.post("/compile", json=dict(scope, message=question))
                result.raise_for_status()
                assert "Cedarwood" in result.json()["compiled_prompt"]
            client.post("/summaries/run", json=scope).raise_for_status()
            assert client.get("/memory/export", params=scope).json()["memories"]
        finally:
            client.post("/memory/delete", json=scope).raise_for_status()
        assert not client.get("/memory/export", params=scope).json()["memories"]


if __name__ == "__main__":
    run()
