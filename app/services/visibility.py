"""Use the same source visibility for search, history, summaries and evaluation."""

from uuid import UUID

from app.db.models import Event, Memory, Summary


def history(db, user, session, limit):
    return (
        db.query(Event)
        .filter_by(user_id=user, session_id=session, visible=True)
        .order_by(Event.created_at.desc(), Event.id.desc())
        .limit(limit)
        .all()[::-1]
    )


def active(db, user, session, limit=128, *, only_constraints=False):
    base = db.query(Memory).filter_by(user_id=user, session_id=session, status="active")
    order = (Memory.created_at.desc(), Memory.memory_id.desc())
    constraints = base.filter_by(type="constraint").order_by(*order).limit(limit + 1).all()
    if len(constraints) > limit:
        from app.services.compiler import BudgetError

        raise BudgetError("Too many mandatory constraints. Resolve old constraints first.")
    if only_constraints:
        return constraints[::-1]
    others = base.filter(Memory.type != "constraint").order_by(*order).limit(limit).all()
    return constraints[::-1] + others[::-1]


def retire(db, memory, when, status="outdated"):
    memory.status = status
    memory.value_json = {**memory.value_json, "valid_until": when}
    # Structured facts from the same event remain independently selectable.
    ids = [UUID(str(i)) for i in memory.source_event_ids]
    scope = dict(user_id=memory.user_id, session_id=memory.session_id)
    db.query(Event).filter_by(**scope).filter(Event.id.in_(ids)).update(
        {"visible": False}, synchronize_session="fetch"
    )
    # A generated summary may omit provenance. Invalidate every older snapshot.
    db.query(Summary).filter_by(**scope).delete(synchronize_session="fetch")
    db.flush()
