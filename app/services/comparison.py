"""Read-only paired inference. Snapshots never contain other owners or sessions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from time import perf_counter_ns
from uuid import UUID

from app.core.telemetry import record_step
from app.db.models import Event
from app.services.compiler import MODELS, BudgetError, CompilerInput
from app.services.state import preferences
from app.services.visibility import active


@dataclass(frozen=True)
class Turn:
    id: UUID
    role: str
    text: str


@dataclass(frozen=True)
class Fact:
    memory_id: UUID
    type: str
    subject: str
    text: str
    source_event_ids: tuple
    status: str = "active"

    @property
    def value_json(self):
        return {"text": self.text}


@dataclass(frozen=True)
class Snapshot:
    user: str
    session: str
    epoch: int
    turns: tuple[Turn, ...]
    facts: tuple[Fact, ...]
    digest: str
    read_ms: float


def elapsed(start):
    return (perf_counter_ns() - start) / 1e6


def snapshot(db, user, session):
    start = perf_counter_ns()
    cfg = preferences(db, user)
    if not cfg.enable_memory:
        raise PermissionError("Memory is disabled")
    rows = (
        db.query(Event.id, Event.role, Event.text)
        .filter_by(user_id=user, session_id=session, visible=True)
        .order_by(Event.created_at, Event.id)
    )
    turns = tuple(Turn(*row) for row in rows)
    facts = tuple(
        Fact(m.memory_id, m.type, m.subject, m.value_json["text"], tuple(map(str, m.source_event_ids)))
        for m in active(db, user, session)
    )
    signature = sha256(repr((user, session, cfg.epoch, turns, facts)).encode()).hexdigest()
    return Snapshot(user, session, cfg.epoch, turns, facts, signature, elapsed(start))


def request_for(snap, question, budget, model, output):
    return CompilerInput(
        snap.user,
        snap.session,
        question,
        [],
        [m for m in snap.facts if m.type == "constraint"],
        [],
        None,
        model,
        budget,
        output,
        transcript_limit=None,
    )


def cost(compiler, data):
    return compiler.layout(compiler._sections(data), data.model_name)[1]


def control(compiler, data, snap, method):
    """Recent is a contiguous suffix of whole messages. Full never truncates."""
    audit = {"method": method}
    if method == "full":
        data = replace(
            data, recent_events=list(snap.turns), input_budget_tokens=MODELS[data.model_name].window
        )
        length = cost(compiler, data)
        if length > compiler.budget(data):
            raise FullWindow(length)
    elif method in ("recent", "legacy10"):
        limit = compiler.budget(data)
        turns = snap.turns[-10:] if method == "legacy10" else snap.turns
        # Exponential search then binary search avoids repeatedly tokenizing a very long transcript.
        lo, hi = 0, 1

        def fits(n):
            return cost(compiler, replace(data, recent_events=list(turns[-n:]))) <= limit

        while hi <= len(turns) and fits(hi):
            lo, hi = hi, hi * 2
        hi = min(hi, len(turns) + 1)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if fits(mid):
                lo = mid
            else:
                hi = mid
        data = replace(data, recent_events=list(turns[-lo:]) if lo else [])
        audit["outside_suffix"] = len(snap.turns) - lo
    else:
        raise ValueError("Unknown control")
    return data, audit


class FullWindow(BudgetError):
    def __init__(self, length):
        self.length = length
        super().__init__("Full history exceeds model window")


def source_rows(trace, data, snap):
    """Trace only the text actually packed, preserving the real event ID of each excerpt."""
    sid = trace.included_ids
    rows = []
    for e in data.recent_events:
        if str(e.id) in sid["recent_event_ids"]:
            rows.append(dict(id=str(e.id), role=e.role, text=e.text, kind="transcript"))
    for c in data.retrieved_chunks:
        if str(c.chunk_id) in sid["retrieved_chunk_ids"]:
            rows.append(dict(id=str(c.event_id), role="user", text=c.chunk_text, kind="retrieval"))
    for m in data.structured_memories:
        if str(m.memory_id) in sid["memory_ids"]:
            for source in m.source_event_ids:
                rows.append(
                    dict(
                        id=str(source),
                        role="user",
                        text=data.preference_text.get(str(m.memory_id), m.value_json["text"]),
                        kind=m.type,
                    )
                )
    if sid["summary_id"]:
        rows.append(
            dict(id=sid["summary_id"], role="summary", text="Compiled session summary", kind="summary")
        )
    order = {str(t.id): i + 1 for i, t in enumerate(snap.turns)}
    for r in rows:
        r["position"] = order.get(r["id"])
    return rows


def trial(
    compiler,
    snap,
    question,
    method,
    budget=512,
    *,
    output=384,
    seed=2718,
    mode="model-only",
    generate=True,
    current=None,
    options=None,
    cancelled=lambda: False,
):
    """current supplies the live, scoped preparation path, evaluated before generation."""
    start = perf_counter_ns()
    model = compiler.counter.model
    if mode not in ("model-only", "application"):
        raise ValueError("Unknown comparison mode")
    result = dict(
        strategy=method,
        snapshot=snap.digest,
        requested=budget,
        model=model,
        seed=seed,
        output_limit=output,
        mode=mode,
        status="ok",
        read_ms=snap.read_ms,
        source=[],
        answer=None,
    )
    data = request_for(snap, question, budget, model, output)
    direct = None
    try:
        if cancelled():
            return dict(result, status="cancelled")
        compiler.assemble(data)
        if method == "current":
            if current is None:
                raise ValueError("Current policy requires scoped session")
            data, audit, cfg, direct = current()
            if (
                data.user_id,
                data.session_id,
                cfg.epoch,
                data.latest_user_message,
                data.model_name,
                data.input_budget_tokens,
                data.max_output_tokens,
            ) != (
                snap.user,
                snap.session,
                snap.epoch,
                question,
                model,
                budget,
                output,
            ) or not cfg.enable_memory:
                raise PermissionError("Snapshot changed")
        elif method in ("adaptive", "adaptive_v2"):
            from app.services.selection import select

            with record_step("compare_selection"):
                data, audit = select(compiler, data, snap, version=method, **(options or {}))
        else:
            data, audit = control(compiler, data, snap, method)
        result["selection_ms"] = elapsed(start)
        packing = perf_counter_ns()
        with record_step("compare_packing"):
            trace = compiler.assemble(data)
        count = trace.total_input_tokens
        if count > trace.accounting["effective"] or count != sum(trace.section_token_counts.values()):
            raise AssertionError("Invalid prompt accounting")
        result.update(
            input=count,
            effective=trace.accounting["effective"],
            route=audit.get("route", method),
            audit=audit,
            packing_ms=elapsed(packing),
            compile_ms=snap.read_ms + elapsed(start),
            source=source_rows(trace, data, snap),
            sections=trace.section_token_counts,
            dropped=trace.dropped_items,
            prompt=trace.messages,
        )
        if not generate or cancelled():
            return dict(result, status="ok" if not generate else "cancelled")
        if mode == "application":
            if direct is None:
                from app.services.selection import direct_answer

                reply = direct_answer(snap, question, trace, data.recent_events)
            else:
                reply = direct(trace.included_ids)
            if reply and compiler.counter.count(reply[1]) <= output:
                return dict(
                    result,
                    answer=reply[1],
                    origin=reply[0],
                    generation_ms=0,
                    queue_ms=0,
                    output=compiler.counter.count(reply[1]),
                    total_ms=snap.read_ms + elapsed(start),
                )
        answer, usage = compiler.counter.generate(trace.outbound, output, seed=seed)
        if usage["prompt_tokens"] != count or usage["completion_tokens"] > output:
            raise AssertionError("Provider token count mismatch")
        return dict(
            result,
            answer=answer,
            origin="model",
            output=usage["completion_tokens"],
            generation_ms=usage["generation_ms"],
            queue_ms=usage["queue_ms"],
            encode_ms=usage["encode_ms"],
            total_ms=snap.read_ms + elapsed(start),
        )
    except FullWindow as e:
        return dict(result, status="window_excluded", full_input=e.length)
    except BudgetError:
        return dict(result, status="infeasible_budget")
    except TimeoutError:
        return dict(result, status="timeout")
    except RuntimeError:
        return dict(result, status="inference_error")


def compare(compiler, snap, question, budget, *, methods=("recent", "adaptive"), reverse=False, **kwargs):
    order = methods[::-1] if reverse else methods
    rows = [trial(compiler, snap, question, m, budget, **kwargs) for m in order]
    if reverse:
        rows.reverse()
    valid = all(r["status"] == "ok" for r in rows)
    return dict(
        order=list(order),
        trials=rows,
        comparable=valid,
        tokens_saved=rows[0]["input"] - rows[1]["input"] if valid else None,
    )
