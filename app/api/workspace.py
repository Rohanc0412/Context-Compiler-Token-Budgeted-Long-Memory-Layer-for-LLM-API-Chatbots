"""Read-only views for the local chat client."""

import json
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.api.compare import router as comparison_router
from app.core.access import check_owner, principal
from app.db import models
from app.db.session import get_db
from app.services.state import preferences

router = APIRouter()
router.include_router(comparison_router)
ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "app" / "web"


def workspace(user_id: str, identity: str | None = Depends(principal), db: Session = Depends(get_db)):
    check_owner(user_id, identity)
    if not preferences(db, user_id).enable_memory:
        raise HTTPException(409, "Memory disabled")
    return user_id


@router.get("/", include_in_schema=False)
def index():
    return FileResponse(
        WEB / "index.html",
        headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; style-src 'self' 'unsafe-inline'",
        },
    )


@router.get("/ui/capacity", include_in_schema=False)
def capacity(request: Request):
    from app.core.limits import Admission

    layer = request.app.middleware_stack
    while hasattr(layer, "app"):
        if isinstance(layer, Admission) and layer.local:
            q = layer.local
            return dict(active=q.active, peak_waiting=q.peak, capacity=q.capacity)
        layer = layer.app
    raise HTTPException(503, "Local queue disabled")


@router.get("/ui/ready", include_in_schema=False)
def local_ready(db: Session = Depends(get_db)):
    import os

    from fastapi.responses import JSONResponse
    from sqlalchemy import text

    from app.api.compare import get_compiler

    get_compiler()
    db.execute(text("SELECT epoch FROM user_configs LIMIT 1"))
    return JSONResponse(
        {"model": "ready", "database": "ready"},
        headers={"x-instance": os.getenv("CC_TEST_INSTANCE", "local"), "Cache-Control": "no-store"},
    )


_PORTFOLIO = {
    "portfolio.html",
    "walkthrough.mp4",
    "compare.png",
    "walkthrough.md",
    "local-comparison.html",
    "studies/v2/protocol.md",
}


@router.get("/ui/portfolio/{name:path}", include_in_schema=False)
def local_portfolio(name: str):
    if name not in _PORTFOLIO:
        raise HTTPException(404, "Unknown portfolio artifact")
    path = ROOT / "docs" / name
    if not path.is_file() or path.is_symlink():
        raise HTTPException(404, "Artifact unavailable")
    return FileResponse(
        path,
        headers={
            "Content-Security-Policy": "default-src 'none'; media-src 'self'; img-src 'self'; style-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/ui/study", include_in_schema=False)
def study():
    path = ROOT / "docs" / "local-comparison.html"
    if not path.is_file():
        raise HTTPException(404, "No aggregate comparison has been exported yet.")
    return FileResponse(
        path,
        headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'",
        },
    )


@router.get("/ui/report")
def report():
    data = json.loads((ROOT / "docs" / "real-results.json").read_text(encoding="utf8"))
    return {
        name: {k: value for k, value in values.items() if k != "rows"}
        for name, values in data["datasets"].items()
    }


@router.get("/ui/sessions")
def sessions(user: str = Depends(workspace), db: Session = Depends(get_db)):
    event = models.Event
    ranked = (
        db.query(
            event.session_id,
            event.text,
            event.created_at,
            func.row_number()
            .over(partition_by=event.session_id, order_by=(event.created_at, event.id))
            .label("pos"),
        )
        .filter_by(user_id=user, role="user")
        .subquery()
    )
    items = (
        db.query(
            ranked.c.session_id,
            func.max(ranked.c.created_at),
            func.max(ranked.c.text).filter(ranked.c.pos == 1),
        )
        .group_by(ranked.c.session_id)
        .order_by(func.max(ranked.c.created_at).desc())
        .limit(100)
    )
    return [
        dict(id=sid, updated=updated, title=" ".join(title.split())[:90]) for sid, updated, title in items
    ]


@router.get("/ui/sessions/{session_id}")
def conversation(session_id: str, user: str = Depends(workspace), db: Session = Depends(get_db)):
    event = models.Event
    rows = (
        db.query(event)
        .filter_by(user_id=user, session_id=session_id)
        .order_by(event.created_at.desc(), event.id.desc())
        .limit(200)
        .all()
    )
    return [
        dict(
            id=e.id,
            role=e.role,
            text=e.text,
            visible=e.visible,
            created=e.created_at,
            trace_id=(e.metadata_json or {}).get("trace_id") if e.role == "assistant" else None,
        )
        for e in reversed(rows)
    ]


@router.get("/ui/sessions/{session_id}/traces/{trace_id}")
def trace(session_id: str, trace_id: UUID, user: str = Depends(workspace), db: Session = Depends(get_db)):
    row = (
        db.query(models.PromptTrace)
        .filter_by(user_id=user, session_id=session_id, request_id=trace_id)
        .first()
    )
    if not row:
        raise HTTPException(404, "Unknown trace")
    ids = row.included_ids
    chunk_ids = [UUID(x) for x in ids["retrieved_chunk_ids"]]
    chunks = (
        db.query(models.EventChunk)
        .join(models.Event)
        .filter(
            models.Event.user_id == user,
            models.Event.session_id == session_id,
            models.EventChunk.chunk_id.in_(chunk_ids),
        )
        .all()
    )
    sources = {str(c.chunk_id): str(c.event_id) for c in chunks}
    return dict(
        id=row.request_id,
        count=row.total_input_tokens,
        sections=row.section_token_counts,
        accounting=row.accounting,
        usage=row.provider_usage,
        selected=ids,
        dropped=row.dropped_items,
        prompt=row.messages,
        sources=sources,
    )
