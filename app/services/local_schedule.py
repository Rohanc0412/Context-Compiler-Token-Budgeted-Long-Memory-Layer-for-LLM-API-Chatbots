"""Select current, user-supplied calendar evidence for local recall questions."""

import re

from app.db.models import Event, EventChunk

_UPDATE = re.compile(
    r"my (?P<title>[\w -]{1,60}?) (?:is|was|has been) (?P<change>re)?scheduled "
    r"(?:for|to|on|at) [^.!?;\n]{1,100}[.!]?",
    re.I,
)
_CANCEL_OLD = re.compile(
    r"\s+the (?:previous|old) (?:schedule|appointment|time) is cancel(?:l)?ed[.!]?$", re.I
)
_SIMPLE = re.compile(
    r"my (?P<title>[\w -]{1,60}?) is (?:now )?(?:on|at|tomorrow|today|next) [^?!;\n]{1,100}[.!]?", re.I
)
_TIME = re.compile(r"\b(?:when|where|what (?:time|day|date)|schedule|timing|venue|location)\b", re.I)
_STOP = set(
    "my your what when where for is was time the which are current latest schedule day and date".split()
)


def schedule_update(message):
    """Recognize a standalone update, including an explicit cancellation of the old time."""
    text = _CANCEL_OLD.sub("", message.strip())
    if re.search(
        r"\b(?:please|can you|could you|help|show|write|tell|give|suggest|explain|and|but)\b", text, re.I
    ):
        return None
    return _UPDATE.fullmatch(text)


def schedule_sources(db, user, session, query):
    """Resolve a short reschedule title only when exactly one earlier event matches."""
    if not _TIME.search(query) or not re.search(r"\bmy\b", query, re.I):
        return []
    if not re.search(r"\b(?:when|where|what|which|tell|remind|show|list)\b", query, re.I):
        return []
    terms = set(re.findall(r"\w+", query.casefold())) - _STOP
    if not terms:
        return []
    rows = (
        db.query(EventChunk)
        .join(Event, Event.id == EventChunk.event_id)
        .filter(
            Event.user_id == user,
            Event.session_id == session,
            Event.visible.is_(True),
            Event.role == "user",
            EventChunk.chunk_index == 0,
            EventChunk.chunk_text.ilike("my %"),
        )
        .order_by(Event.created_at.desc(), Event.id.desc())
        .limit(200)
        .all()
    )
    return resolve_schedule(reversed(rows), terms, lambda row: row.chunk_text)


def resolve_schedule(rows, terms, text):
    latest = {}
    for chunk in rows:
        value = text(chunk)
        update = schedule_update(value)
        match = update or _SIMPLE.fullmatch(value)
        if not match:
            continue
        title = " ".join(match["title"].casefold().split())
        if update and update["change"] and title not in latest:
            similar = [key for key in latest if key.endswith(" " + title)]
            if len(similar) == 1:
                title = similar[0]
        latest[title] = chunk
    # Prefer the most specific title requested. A generic lookup can return multiple events.
    scored = [
        (len(terms.intersection(title.split())), chunk)
        for title, chunk in latest.items()
        if title.split()[-1] in terms
    ]
    best = max((n for n, _ in scored), default=0)
    return [chunk for n, chunk in scored if n == best]
