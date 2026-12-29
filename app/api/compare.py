"""Local, stateless comparison against one read-only snapshot."""

import asyncio
from threading import Event
from typing import Literal
from uuid import NAMESPACE_URL, uuid5

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.access import check_owner, principal
from app.core.config import get_settings
from app.core.local_queue import check_deadline, remaining
from app.core.telemetry import record_request, record_step
from app.db.session import get_db
from app.services.comparison import Snapshot, Turn, compare, snapshot
from app.services.redaction import redact
from app.services.state import preferences

router = APIRouter()
DEMO = {
    "recall": dict(
        name="Long-range recall",
        question="What was the launch codename? Give just the name.",
        messages=["The launch codename is Periwinkle.", "Understood."]
        + [
            part
            for item in [
                "desk lamps",
                "coffee cups",
                "meeting rooms",
                "travel receipts",
                "printer trays",
                "badge clips",
                "name tags",
            ]
            for part in [
                f"How should I organize the {item} for our workshop?",
                f"Group the {item} by team, check the quantities and label each set before the workshop.",
            ]
        ],
    ),
    "correction": dict(
        name="Changed plans",
        question="When and where is my design review?",
        messages=[
            "My design review is scheduled for Friday at 3 PM in Bristol.",
            "Friday in Bristol.",
            "My design review has been rescheduled to Tuesday at 11 AM in York.",
            "Understood.",
        ],
    ),
    "rewrite": dict(
        name="Short follow-up",
        question="Make that shorter, in one sentence.",
        messages=[
            "Write a brief invitation for a community garden opening.",
            "We are delighted to invite you to celebrate the opening of the new community garden this Saturday. Come meet your neighbors and plant the first seedlings together.",
        ],
    ),
}


class ComparisonRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=200)
    session_id: str = Field(..., min_length=1, max_length=200)
    message: str = Field(..., min_length=1, max_length=8000)
    input_budget_tokens: Literal[256, 512, 1024, 2048, 3072] = 512
    strategy: Literal["adaptive", "adaptive_v2"] = "adaptive"
    example: Literal["recall", "correction", "rewrite"] | None = None


@router.get("/ui/examples")
def examples():
    return DEMO


def demo_snapshot(payload, epoch):
    key = payload.example
    events = tuple(
        Turn(uuid5(NAMESPACE_URL, f"sample/{key}/{i}"), ("user", "assistant")[i % 2], text)
        for i, text in enumerate(DEMO[key]["messages"])
    )
    return Snapshot("fixture", key, epoch, events, (), "fixture-" + key, 0)


def get_compiler():
    from app.api.routes import compiler

    if not get_settings().local_chat_path or compiler.counter.unit != "qwen2":
        raise HTTPException(503, "Start local chat with the CPU model to compare replies.")
    return compiler


def public_result(result):
    for row in result["trials"]:
        row.pop("snapshot", None)
        if row.get("answer"):
            row["answer"] = redact(row["answer"])
        audit = row.pop("audit", {})
        row["choices"] = audit.get("choices", [])
        row["excluded"] = audit.get("excluded", [])
        row["outside_suffix"] = audit.get("outside_suffix", 0)
        for source in row["source"]:
            source["text"] = redact(source["text"])
        for message in row.get("prompt", []):
            message["content"] = redact(message["content"])
    return result


@router.post("/ui/compare")
async def compare_local(
    payload: ComparisonRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    identity: str | None = Depends(principal),
    compiler=Depends(get_compiler),
):
    with record_request("/ui/compare"):
        return await run_comparison(payload, request, response, db, identity, compiler)


async def run_comparison(payload, request, response, db, identity, compiler):
    check_owner(payload.user_id, identity)
    response.headers["Cache-Control"] = "no-store"
    if not payload.message.strip():
        raise HTTPException(422, "Type a question first.")

    def capture():
        # Release the read transaction before inference so deletion is never blocked.
        try:
            cfg = preferences(db, payload.user_id)
            if not cfg.enable_memory:
                raise PermissionError
            if payload.example:
                return demo_snapshot(payload, cfg.epoch)
            return snapshot(db, payload.user_id, payload.session_id)
        finally:
            db.rollback()

    try:
        with record_step("compare_snapshot"):
            snap = await run_in_threadpool(capture)
    except PermissionError:
        raise HTTPException(409, "Comparison is unavailable with memory off.") from None
    if not payload.example and not snap.turns:
        raise HTTPException(404, "No visible history. Select a sample or open an existing chat.")
    stop = Event()
    job = asyncio.create_task(
        run_in_threadpool(
            compare,
            compiler,
            snap,
            payload.message.strip(),
            payload.input_budget_tokens,
            methods=("recent", payload.strategy),
            output=128,
            cancelled=lambda: stop.is_set() or remaining() <= 0,
        )
    )
    with record_step("compare_pair"):
        try:
            while not job.done():
                await asyncio.wait([job], timeout=0.25)
                if await request.is_disconnected():
                    stop.set()
                    await job
                    raise HTTPException(499, "Comparison cancelled")
                if remaining() <= 0:
                    stop.set()
            result = await job
            check_deadline()
        finally:
            stop.set()
    try:
        latest = await run_in_threadpool(capture)
    except PermissionError:
        raise HTTPException(409, "Memory changed. Comparison discarded.") from None
    if latest.digest != snap.digest or latest.epoch != snap.epoch:
        raise HTTPException(409, "Chat changed during comparison. Please retry.")
    return public_result(result)
