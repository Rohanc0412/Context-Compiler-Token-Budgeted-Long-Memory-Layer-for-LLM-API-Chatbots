import time
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy.orm import Session

from app.core.access import check_owner, operator, principal
from app.core.config import get_settings
from app.core.local_queue import check_deadline
from app.core.telemetry import BUDGET_ERRORS, DROPS, ERROR_COUNTER, record_request, record_step
from app.db import models
from app.db.session import get_db
from app.schemas import models as schemas
from app.services.cache import ResponseCache
from app.services.compiler import BudgetError, CompilerInput, ContextCompiler
from app.services.eval_harness import EvalHarness
from app.services.event_store import EventStore
from app.services.llm_client import get_llm_client
from app.services.local_context import select_context
from app.services.local_profile import preference_only, prior_statements, profile_reply, recall_question
from app.services.local_schedule import schedule_sources, schedule_update
from app.services.local_tasks import task_intent, task_reply
from app.services.retrieval import RetrievalService
from app.services.state import Retry, lock_owner, preferences
from app.services.summary import SummaryService
from app.services.visibility import active, history

router = APIRouter(dependencies=[Depends(principal)])

event_store = EventStore()
retrieval_service = RetrievalService()
summary_service = SummaryService()
compiler = ContextCompiler()
llm_client = get_llm_client()
response_cache = ResponseCache()
eval_harness = EvalHarness()
settings = get_settings()


retry_key = Header(None, alias="Idempotency-Key", min_length=1, max_length=128)


def _enabled(db, user):
    cfg = preferences(db, user)
    if not cfg.enable_memory:
        raise HTTPException(409, "Memory disabled")
    return cfg


@router.post("/events", response_model=schemas.EventResponse)
def post_event(
    payload: schemas.EventCreate,
    db: Session = Depends(get_db),
    identity: str | None = Depends(principal),
    key: str | None = retry_key,
):
    check_owner(payload.user_id, identity)
    with record_request("/events"):
        cfg = _enabled(db, payload.user_id)
        retry = Retry(payload, key)
        if previous := retry.previous(db):
            return previous
        prepared = event_store.prepare(db, **payload.dict(), redact_input=cfg.redaction_enabled)
        lock_owner(db, payload.user_id, cfg.epoch)
        if previous := retry.previous(db):
            return previous
        event = event_store.persist(db, prepared)
        pending = db.get(models.PendingSummary, (event.user_id, event.session_id))
        if pending:
            pending.event_id = event.id
            pending.due = time.time()
            pending.attempts = 0
        result = schemas.EventResponse(event_id=event.id)
        retry.save(db, result)
        db.commit()
        return result


def _scoped(db, model, user_id, session_id=None):
    query = db.query(model).filter_by(user_id=user_id)
    if session_id is not None:
        query = query.filter_by(session_id=session_id)
    return query


def _compile(payload, db):
    try:
        return _build(payload, db)
    except BudgetError as exc:
        BUDGET_ERRORS.inc()
        raise HTTPException(422, detail={"code": "infeasible_budget", "message": str(exc)}) from exc


def prepare_context(payload, db):
    # Read prior state first. A rejected budget must not write a user event.
    user, session = payload.user_id, payload.session_id
    cfg = preferences(db, user)
    events, chunks, memories, summary = [], [], [], None
    audit = {}
    mandatory = active(db, user, session, only_constraints=True) if cfg.enable_memory else []
    compiler.assemble(
        CompilerInput(
            user,
            session,
            payload.message,
            [],
            mandatory,
            [],
            None,
            model_name=getattr(llm_client, "model", "mock-llm"),
            input_budget_tokens=payload.input_budget_tokens,
            max_output_tokens=payload.max_output_tokens,
        )
    )
    local = cfg.enable_memory and bool(settings.local_chat_path)
    intent = task_intent(payload.message) if local else None
    if intent:
        memories = (
            mandatory
            if intent == "tasks_added"
            else [m for m in active(db, user, session) if m.type in {"constraint", "task"}]
        )
        audit.update(method="task_state", intent=intent, selected=[])
    elif local and recall_question(payload.message):
        # No assistant guesses, summaries or generic keyword matches for personal recall.
        memories = [
            m
            for m in active(db, user, session)
            if m.type in {"constraint", "preference"}
            or (m.type == "fact" and (m.subject or "").startswith("profile."))
        ]
        events = prior_statements(db, user, session, memories, redact_input=cfg.redaction_enabled)
        audit.update(method="user_profile", selected=[str(e.id) for e in events])
    elif local and (update := schedule_update(payload.message)):
        memories = mandatory
        audit.update(method="schedule_update", selected=[])
    elif local and (chunks := schedule_sources(db, user, session, payload.message)):
        # Old replies and old summaries may still quote a superseded time.
        memories = [
            m
            for m in active(db, user, session)
            if m.type in {"constraint", "preference"}
            or (m.type == "fact" and (m.subject or "").startswith("profile."))
            or (m.type == "task" and "task" in payload.message.casefold())
        ]
        events = prior_statements(db, user, session, memories, redact_input=cfg.redaction_enabled)
        audit.update(method="current_schedule", selected=[str(c.chunk_id) for c in chunks])
    elif cfg.enable_memory:
        events = history(db, user, session, 10)
        summary = (
            _scoped(db, models.Summary, user, session)
            .order_by(models.Summary.created_at.desc(), models.Summary.summary_id.desc())
            .first()
        )
        with record_step("retrieval"):
            chunks, memories = retrieval_service.retrieve(
                db,
                user,
                session,
                payload.message,
                redact_input=cfg.redaction_enabled,
                audit=audit,
                user_evidence_only=bool(settings.local_chat_path),
            )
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
    if local and audit.get("method") != "user_profile":
        select_context(data, audit)
    def reply(included_ids):
        if intent:
            return ("tasks", task_reply(intent, payload.message, memories, included_ids))
        if audit.get("method") == "user_profile":
            return ("profile", profile_reply(events, memories, included_ids))
        if audit.get("method") == "schedule_update":
            detail = update[0][3:].strip().rstrip(".!")
            return ("schedule", f"Got it. Your {detail}.")
        if local and preference_only(payload.message):
            return ("preference", "Got it. I'll follow that preference in my replies.")
        return None

    return data, audit, cfg, reply


def _build(payload, db):
    if settings.local_chat_path and settings.local_context_policy in {"adaptive","adaptive_v2"} and preferences(db, payload.user_id).enable_memory:
        from app.services.comparison import request_for, snapshot
        from app.services.selection import direct_answer, select

        cfg = preferences(db, payload.user_id)
        snap = snapshot(db, payload.user_id, payload.session_id)
        data = request_for(snap, payload.message, payload.input_budget_tokens, llm_client.model, payload.max_output_tokens)
        compiler.assemble(data)
        with record_step("adaptive_selection"):
            data, audit = select(compiler, data, snap, version=settings.local_context_policy)
        reply = None
    else:
        data, audit, cfg, reply = prepare_context(payload, db)
    with record_step("compile"):
        trace = compiler.assemble(data)
        trace.request_id = uuid4()
        trace.accounting["search"] = audit
        trace.direct_reply = (
            reply(trace.included_ids) if reply else direct_answer(snap, payload.message, trace, data.recent_events)
        )
        for reason, items in trace.dropped_items.items():
            if items:
                DROPS.labels(section=reason).inc(len(items))
        return trace.compiled_prompt, trace, compiler.budget(data), cfg


def _schedule(db, user, session, assistant, trace, budget):
    turns = _scoped(db, models.Event, user, session).filter_by(role="user").count()
    previous = (
        _scoped(db, models.PromptTrace, user, session)
        .filter(models.PromptTrace.request_id != trace.request_id)
        .order_by(models.PromptTrace.created_at.desc())
        .first()
    )
    high = trace.total_input_tokens / budget > settings.summary_high_utilization
    low = (
        previous is None
        or previous.total_input_tokens / (previous.accounting or {}).get("effective", budget)
        < settings.summary_low_utilization
    )
    pending = db.get(models.PendingSummary, (user, session))
    if pending is None and turns % settings.summary_interval and not (high and low):
        return False
    if not settings.async_summaries and not settings.use_llm_summary:
        summary_service.generate_summary(db, user, session)
        if pending:
            db.delete(pending)
        return False
    now = time.time()
    if not pending:
        pending = models.PendingSummary(user_id=user, session_id=session, created=now)
        db.add(pending)
    pending.event_id = assistant.id
    pending.due = now + settings.outbox_delay
    pending.attempts = 0
    return True


@router.post("/chat", response_model=schemas.ChatResponse)
def chat(
    payload: schemas.ChatRequest,
    db: Session = Depends(get_db),
    identity: str | None = Depends(principal),
    idempotency_key: str | None = retry_key,
):
    check_owner(payload.user_id, identity)
    with record_request("/chat"):
        user, session = payload.user_id, payload.session_id
        retry = Retry(payload, idempotency_key)
        if preferences(db, user).enable_memory and (previous := retry.previous(db)):
            return previous
        prompt, trace, budget, cfg = _compile(payload, db)
        limit = payload.max_output_tokens or settings.max_output_tokens
        generation = response_cache.generation if cfg.enable_memory else None
        key = response_cache.key(user, session, trace.model_name, prompt, limit) + (cfg.epoch,)
        response = response_cache.get(key) if cfg.enable_memory else None
        if trace.direct_reply:
            mode, answer = trace.direct_reply
            size = compiler.counter.count(answer)
            if size <= limit:
                response = answer
                trace.provider_usage = {"mode": mode, "completion_tokens": size}
        check_deadline()
        if response is None:
            with record_step("llm_call"):
                response, trace.provider_usage = llm_client.generate(trace.outbound, limit)
        check_deadline()
        result = schemas.ChatResponse(response_text=response, request_id=trace.request_id)
        if not cfg.enable_memory:
            return result
        inputs = [
            event_store.prepare(db, user, session, role, text, redact_input=cfg.redaction_enabled)
            for role, text in (("user", payload.message), ("assistant", response))
        ]
        lock_owner(db, user, cfg.epoch)
        if previous := retry.previous(db):
            return previous
        db.add(trace)
        event_store.persist(db, inputs[0])
        inputs[1][0].metadata_json = {"trace_id":str(trace.request_id)}
        assistant = event_store.persist(db, inputs[1])
        event_id = str(assistant.id)
        send = _schedule(db, user, session, assistant, trace, budget)
        retry.save(db, result)
        check_deadline()
        db.commit()
        response_cache.put(key, response, generation=generation)
        if send:
            try:
                from app.worker import run_summary_job

                if settings.async_summaries:
                    run_summary_job.send(user, session, event_id)
                else:
                    run_summary_job(user, session, event_id)
            except Exception:
                # Committed jobs remain recoverable even if the broker is down.
                ERROR_COUNTER.labels(endpoint="summary_dispatch").inc()
        return result


@router.post("/compile", response_model=schemas.CompileResponse)
def compile_only(
    payload: schemas.CompileRequest,
    db: Session = Depends(get_db),
    identity: str | None = Depends(principal),
):
    check_owner(payload.user_id, identity)
    with record_request("/compile"):
        prompt, trace, budget, cfg = _compile(payload, db)
        if cfg.enable_memory:
            lock_owner(db, payload.user_id, cfg.epoch)
            db.add(trace)
            db.commit()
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
    _enabled(db, payload.user_id)
    summary = summary_service.generate_summary(db, payload.user_id, payload.session_id)
    db.commit()
    return schemas.SummaryRunResponse(summary_id=summary.summary_id, summary_json=summary.summary_json)


@router.get("/memory/export", response_model=schemas.MemoryExportResponse)
def memory_export(
    user_id: str,
    session_id: str | None = None,
    db: Session = Depends(get_db),
    identity: str | None = Depends(principal),
):
    check_owner(user_id, identity)
    _enabled(db, user_id)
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


@router.get("/memory/settings", response_model=schemas.MemorySettings)
def memory_settings(user_id: str, db: Session = Depends(get_db), identity: str | None = Depends(principal)):
    check_owner(user_id, identity)
    cfg = preferences(db, user_id)
    return schemas.MemorySettings(
        user_id=user_id, enable_memory=cfg.enable_memory, redaction_enabled=cfg.redaction_enabled
    )


@router.put("/memory/settings", response_model=schemas.MemorySettings)
def configure_memory(
    payload: schemas.MemorySettings,
    db: Session = Depends(get_db),
    identity: str | None = Depends(principal),
):
    check_owner(payload.user_id, identity)
    cfg = lock_owner(db, payload.user_id)
    cfg.enable_memory = payload.enable_memory
    cfg.redaction_enabled = payload.redaction_enabled
    cfg.epoch += 1
    if not cfg.enable_memory:
        _scoped(db, models.PendingSummary, payload.user_id).delete(synchronize_session=False)
    db.commit()
    response_cache.clear_scope(payload.user_id)
    return payload


@router.delete("/v2/memory/sessions/{session_id}")
def delete_session(
    user_id: str, session_id: str, db: Session = Depends(get_db), identity: str | None = Depends(principal)
):
    return memory_delete(schemas.MemoryDeleteRequest(user_id=user_id, session_id=session_id), db, identity)


@router.post("/v2/memory/delete")
@router.post("/memory/delete", deprecated=True)
def memory_delete(
    payload: schemas.MemoryDeleteRequest,
    db: Session = Depends(get_db),
    identity: str | None = Depends(principal),
):
    check_owner(payload.user_id, identity)
    user, session = payload.user_id, payload.session_id
    lock_owner(db, user).epoch += 1
    events = _scoped(db, models.Event, user, session)
    event_ids = events.with_entities(models.Event.id)
    chunks = db.query(models.EventChunk).filter(models.EventChunk.event_id.in_(event_ids))
    chunk_ids = chunks.with_entities(models.EventChunk.chunk_id)
    for model in (models.Receipt, models.PendingSummary, models.Memory, models.Summary, models.PromptTrace):
        _scoped(db, model, user, session).delete(synchronize_session=False)
    db.query(models.Embedding).filter(models.Embedding.chunk_id.in_(chunk_ids)).delete(
        synchronize_session=False
    )
    chunks.delete(synchronize_session=False)
    events.delete(synchronize_session=False)
    db.commit()
    response_cache.clear_scope(user, session)
    return {"status": "deleted"}


@router.post("/eval/run", dependencies=[Depends(operator)], response_model=schemas.EvalRunResponse)
def eval_run(payload: schemas.EvalRunRequest, db: Session = Depends(get_db)):
    try:
        result = eval_harness.run(db, suite_name=payload.suite_name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return schemas.EvalRunResponse(scorecard=result)


@router.get("/metrics", dependencies=[Depends(operator)])
def metrics():
    data = generate_latest()
    return Response(content=data, media_type=CONTENT_TYPE_LATEST)
