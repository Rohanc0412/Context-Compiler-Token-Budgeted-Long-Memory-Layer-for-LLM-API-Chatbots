"""Keyless acceptance story using an isolated in-memory API."""

import json
import os
from uuid import uuid4


def exercise(client):
    scope = dict(user_id="reviewer", session_id=uuid4().hex)

    def post(path, **fields):
        response = client.post(path, json=dict(scope, **fields))
        response.raise_for_status()
        return response.json()

    def ask(limit):
        return post("/compile", message="Which meeting room was booked?", input_budget_tokens=limit)

    post("/events", role="user", text="The meeting room is Cedarwood.")
    post("/chat", message="I prefer tea.")
    for task in ("send agenda", "book lunch"):
        post("/chat", message="Task: " + task)
    post("/summaries/run")
    for i in range(14):
        post("/events", role="user", text=f"Archive invoice {i} for the office.")
    post("/chat", message="I prefer coffee instead of tea.")
    memories = client.get("/memory/export", params=scope).json()["memories"]
    active = {v["value"]["text"] for v in memories if v["status"] == "active"}
    assert active == {"send agenda", "book lunch", "coffee"}
    large = ask(200)
    assert "Cedarwood" in large["compiled_prompt"] and "coffee" in large["compiled_prompt"]
    assert "tea" not in large["compiled_prompt"]
    small = ask(60)
    assert small["total_input_tokens"] <= 60 and small["dropped_ids"]["recent_transcript"]
    invalid = client.post("/compile", json=dict(scope, message="Which room?", input_budget_tokens=5))
    assert invalid.status_code == 422
    post("/memory/delete")
    assert client.get("/memory/export", params=scope).json() == {"memories": [], "summaries": []}
    after = ask(200)
    assert "Cedarwood" not in after["compiled_prompt"] and not after["included_ids"]["recent_event_ids"]
    post("/memory/delete")
    return dict(
        room="Cedarwood",
        preference="coffee",
        tasks=["send agenda", "book lunch"],
        unit=large["count_unit"],
        invalid=invalid.status_code,
        deleted=True,
        prompts=[
            dict(
                limit=r["effective_budget"],
                count=r["total_input_tokens"],
                room="Cedarwood" in r["compiled_prompt"],
                dropped=sum(len(v) for v in r["dropped_ids"].values()),
            )
            for r in (large, small, after)
        ],
    )


def run():
    os.environ.update(
        DATABASE_URL="sqlite:///:memory:",
        ENABLE_OPENAI_CLIENT="false",
        ENVIRONMENT="local",
        API_KEYS="{}",
        OPERATOR_IDS="[]",
        LOCAL_EMBEDDING_PATH="",
        LOCAL_CHAT_PATH="",
        USE_LLM_SUMMARY="false",
        ASYNC_SUMMARIES="false",
        SPACY_MATCHER_ENABLED="false",
        MEMORY_GATE_PRETRAINED_ENABLED="false",
        MEMORY_EXTRACTION_ENABLED="true",
        LLM_MEMORY_EXTRACTOR_ENABLED="false",
        ENABLE_SEMANTIC_CACHE="false",
        SUMMARY_INTERVAL="10",
        RETRIEVAL_TOP_K="12",
        SEARCH_METHOD="fusion",
        CONTEXT_WINDOW="4096",
        MAX_OUTPUT_TOKENS="512",
    )
    from fastapi.testclient import TestClient

    from app.db.session import Base, engine
    from app.main import app

    assert engine.url.database == ":memory:"
    Base.metadata.create_all(engine)
    with TestClient(app) as client:
        return exercise(client)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
