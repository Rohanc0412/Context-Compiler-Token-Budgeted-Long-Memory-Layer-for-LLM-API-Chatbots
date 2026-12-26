from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy.orm import Session

from app.core.access import check_owner, principal
from app.core.config import get_settings
from app.core.telemetry import record_request, record_step
from app.db import models
from app.db.session import get_db
from app.schemas import models as schemas
from app.services.cache import ResponseCache
from app.services.compiler import BudgetError, CompilerInput, ContextCompiler
from app.services.eval_harness import EvalHarness
from app.services.event_store import EventStore
from app.services.llm_client import get_llm_client
from app.services.retrieval import RetrievalService
from app.services.summary import SummaryService

router = APIRouter(dependencies=[Depends(principal)])

event_store = EventStore()
retrieval_service = RetrievalService()
summary_service = SummaryService()
compiler = ContextCompiler()
llm_client = get_llm_client()
response_cache = ResponseCache()
eval_harness = EvalHarness()
settings = get_settings()


@router.post("/events", response_model=schemas.EventResponse)
def post_event(
    payload: schemas.EventCreate, db: Session = Depends(get_db), identity: str | None = Depends(principal)
):
    check_owner(payload.user_id, identity)
    with record_request("/events"):
        with record_step("store_event"):
            ev = event_store.store_event(
                db,
                user_id=payload.user_id,
                session_id=payload.session_id,
                role=payload.role,
                text=payload.text,
                metadata_json=payload.metadata_json,
            )
        return schemas.EventResponse(event_id=ev.id)


def _scoped(db, model, user_id, session_id=None):
    query = db.query(model).filter_by(user_id=user_id)
    if session_id is not None:
        query = query.filter_by(session_id=session_id)
    return query


def _compile(payload, db):
    # Read prior state first. A rejected budget must not write a user event.
    user, session = payload.user_id, payload.session_id
    events = (
        _scoped(db, models.Event, user, session)
        .order_by(models.Event.created_at.desc(), models.Event.id.desc())
        .limit(10)
        .all()[::-1]
    )
    summary = (
        _scoped(db, models.Summary, user, session)
        .order_by(models.Summary.created_at.desc(), models.Summary.summary_id.desc())
        .first()
    )
    with record_step("retrieval"):
        chunks, memories = retrieval_service.retrieve(db, user, session, payload.message)
        # Evidence from superseded turns must not override an explicit correction.
        retired = _scoped(db, models.Memory, user, session).filter_by(status="outdated").all()
        retired_ids = {str(event_id) for m in retired for event_id in m.source_event_ids}
        if retired_ids:
            chunks = [c for c in chunks if str(c.event_id) not in retired_ids]
            events = [e for e in events if str(e.id) not in retired_ids]
            # Historical summaries can still include the old wording.
            if summary and any(event_id in str(summary.summary_json) for event_id in retired_ids):
                summary = None
    data = CompilerInput(
        user,
        session,
        payload.message,
        chunks,
        memories,
        events,
        summary,
        model_name=getattr(llm_client, "model", "mock-llm"),
        input_budget_tokens=payload.input_budget_tokens,
        max_output_tokens=payload.max_output_tokens,
    )
    try:
        with record_step("compile"):
            prompt, trace = compiler.compile(db, data)
            return prompt, trace, compiler.budget(data)
    except BudgetError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/chat", response_model=schemas.ChatResponse)
def chat(
    payload: schemas.ChatRequest, db: Session = Depends(get_db), identity: str | None = Depends(principal)
):
    check_owner(payload.user_id, identity)
    with record_request("/chat"):
        user, session = payload.user_id, payload.session_id
        prompt, trace, budget = _compile(payload, db)
        limit = payload.max_output_tokens or settings.max_output_tokens
        key = response_cache.key(user, session, trace.model_name, prompt, limit)
        response = response_cache.get(key)
        if response is None:
            with record_step("llm_call"):
                response = llm_client.chat(prompt, limit)
            response_cache.put(key, response)

        event_store.store_event(db, user, session, "user", payload.message)
        assistant = event_store.store_event(db, user, session, "assistant", response)
        turns = _scoped(db, models.Event, user, session).filter_by(role="user").count()
        previous = (
            _scoped(db, models.PromptTrace, user, session)
            .filter(models.PromptTrace.request_id != trace.request_id)
            .order_by(models.PromptTrace.created_at.desc())
            .first()
        )
        high = trace.total_input_tokens / budget > settings.summary_high_utilization
        was_low = (
            previous is None or previous.total_input_tokens / budget < settings.summary_low_utilization
        )
        if turns % settings.summary_interval == 0 or (high and was_low):
            if settings.async_summaries:
                from app.worker import run_summary_job

                run_summary_job.send(user, session, str(assistant.id))
            else:
                summary_service.generate_summary(db, user, session)
        return schemas.ChatResponse(response_text=response, request_id=trace.request_id)


@router.post("/compile", response_model=schemas.CompileResponse)
def compile_only(
    payload: schemas.CompileRequest,
    db: Session = Depends(get_db),
    identity: str | None = Depends(principal),
):
    check_owner(payload.user_id, identity)
    with record_request("/compile"):
        prompt, trace, budget = _compile(payload, db)
        return schemas.CompileResponse(
            compiled_prompt=prompt,
            trace_id=trace.request_id,
            token_counts=trace.section_token_counts,
            total_input_tokens=trace.total_input_tokens,
            count_unit=compiler.counter.unit,
            effective_budget=budget,
            included_ids=trace.included_ids,
            dropped_ids=trace.dropped_items,
        )


@router.post("/summaries/run", response_model=schemas.SummaryRunResponse)
def run_summary(
    payload: schemas.SummaryRunRequest,
    db: Session = Depends(get_db),
    identity: str | None = Depends(principal),
):
    check_owner(payload.user_id, identity)
    summary = summary_service.generate_summary(db, payload.user_id, payload.session_id)
    return schemas.SummaryRunResponse(summary_id=summary.summary_id, summary_json=summary.summary_json)


@router.get("/memory/export", response_model=schemas.MemoryExportResponse)
def memory_export(
    user_id: str,
    session_id: str | None = None,
    db: Session = Depends(get_db),
    identity: str | None = Depends(principal),
):
    check_owner(user_id, identity)
    memories = _scoped(db, models.Memory, user_id, session_id).order_by(models.Memory.created_at).all()
    summaries = _scoped(db, models.Summary, user_id, session_id).all()
    return schemas.MemoryExportResponse(
        memories=[
            {
                "memory_id": str(m.memory_id),
                "type": m.type,
                "value": m.value_json,
                "status": m.status,
                "source_event_ids": [str(i) for i in m.source_event_ids],
            }
            for m in memories
        ],
        summaries=[{"summary_id": str(s.summary_id), "summary": s.summary_json} for s in summaries],
    )


@router.post("/memory/delete")
def memory_delete(
    payload: schemas.MemoryDeleteRequest,
    db: Session = Depends(get_db),
    identity: str | None = Depends(principal),
):
    check_owner(payload.user_id, identity)
    user, session = payload.user_id, payload.session_id
    events = _scoped(db, models.Event, user, session)
    event_ids = events.with_entities(models.Event.id)
    chunks = db.query(models.EventChunk).filter(models.EventChunk.event_id.in_(event_ids))
    chunk_ids = chunks.with_entities(models.EventChunk.chunk_id)
    for model in (models.Memory, models.Summary, models.PromptTrace):
        _scoped(db, model, user, session).delete(synchronize_session=False)
    db.query(models.Embedding).filter(models.Embedding.chunk_id.in_(chunk_ids)).delete(
        synchronize_session=False
    )
    chunks.delete(synchronize_session=False)
    events.delete(synchronize_session=False)
    db.commit()
    response_cache.clear_scope(user, session)
    return {"status": "deleted"}


@router.post("/eval/run", response_model=schemas.EvalRunResponse)
def eval_run(payload: schemas.EvalRunRequest, db: Session = Depends(get_db)):
    try:
        result = eval_harness.run(db, suite_name=payload.suite_name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return schemas.EvalRunResponse(scorecard=result)


@router.get("/metrics")
def metrics():
    data = generate_latest()
    return Response(content=data, media_type=CONTENT_TYPE_LATEST)
