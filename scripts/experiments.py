"""Process-local fixtures, manifests and atomic, resumable result rows."""

import hashlib
import json
import os
import re
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from time import perf_counter_ns
from uuid import NAMESPACE_URL, uuid5

from scripts.local_assets import CACHE, MODEL

ROOT = CACHE.parent
BASE = CACHE / "experiments"


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(
        json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def run_dir(key):
    if not re.fullmatch("[a-zA-Z0-9_-]{1,64}", key):
        raise ValueError("Use a short local run ID")
    return BASE / key


def source_hash():
    # Freeze computation and scoring, independently of UI, docs and report-only edits.
    files = sorted(
        list((ROOT / "app" / "services").glob("*.py"))
        + [
            ROOT / name
            for name in (
                "app/core/config.py",
                "app/api/routes.py",
                "app/db/models.py",
                "scripts/experiments.py",
                "scripts/chat.py",
                "scripts/prepare_answer_eval.py",
                "scripts/evaluate_answers.py",
                "scripts/benchmark_chat.py",
                "scripts/real_conversations.py",
            )
        ]
    )
    return digest({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def startup():
    from scripts.chat import configure

    if not MODEL.exists():
        raise SystemExit("Missing local GGUF. No online fallback.")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    configure(BASE / "unused.sqlite3")
    os.environ["DATABASE_URL"] = "sqlite:///:memory:"
    start = perf_counter_ns()
    from app.api import routes
    from app.db.session import Base, engine
    from app.services.local_chat import LocalChat

    if (
        not isinstance(routes.llm_client, LocalChat)
        or engine.url.database != ":memory:"
        or routes.settings.enable_openai_client
    ):
        raise RuntimeError("Start in a fresh offline Python process")
    Base.metadata.create_all(engine)
    ms = (perf_counter_ns() - start) / 1e6
    print("Offline CPU", MODEL.name, "in-memory SQLite", BASE, flush=True)
    return routes.compiler, ms


def event_id(case, i):
    return uuid5(NAMESPACE_URL, f"cc-v1/{case}/{i}")


@contextmanager
def fixture(case, history):
    from sqlalchemy import event

    from app.api.routes import event_store
    from app.db import models
    from app.db.session import SessionLocal
    from app.services.comparison import snapshot
    from app.services.state import preferences

    with SessionLocal() as db:

        @event.listens_for(db, "before_flush")
        def stable(session, *_):
            for obj in session.new:
                if isinstance(obj, models.Memory):
                    obj.memory_id = uuid5(event_uuid, obj.canonical_key)
                    obj.created_at = when
                elif isinstance(obj, models.EventChunk):
                    obj.chunk_id = uuid5(event_uuid, str(obj.chunk_index))

        for i, text in enumerate(history):
            event_uuid = event_id(case, i)
            when = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=i)
            item = event_store.prepare(db, "fixture", case, ("user", "assistant")[i % 2], text)
            item[0].id = event_uuid
            item[0].created_at = when
            for candidate in item[2]:
                candidate.source_event_id = str(event_uuid)
            event_store.persist(db, item)
        assert preferences(db, "fixture").enable_memory
        yield db, snapshot(db, "fixture", case)
        db.rollback()


def current(db, snap, q, budget, output):
    from app.api.routes import prepare_context
    from app.schemas.models import ChatRequest

    return lambda: prepare_context(
        ChatRequest(
            user_id=snap.user,
            session_id=snap.session,
            message=q,
            input_budget_tokens=budget,
            max_output_tokens=output,
        ),
        db,
    )


def smoke():
    compiler, _ = startup()
    from app.services.comparison import compare

    for i in range(10):
        with fixture(str(i), ["My project is Birch.", "Understood."] * i) as (db, snap):
            q = "Which project?"
            pair = compare(
                compiler,
                snap,
                q,
                256,
                methods=("recent", "current"),
                generate=False,
                current=current(db, snap, q, 256, 384),
            )
            assert pair["comparable"]
            for t in pair["trials"]:
                assert t["input"] <= 256
    print("10 isolated pairs passed")


if __name__ == "__main__":
    smoke()
