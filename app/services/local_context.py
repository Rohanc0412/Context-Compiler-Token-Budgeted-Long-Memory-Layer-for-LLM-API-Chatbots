"""Select programming context per turn, without changing stored user preferences."""

import json
import re
from dataclasses import dataclass
from uuid import UUID

from app.services.local_profile import Excerpt

_SNIPPET = re.compile(
    r"```|^\s*(?:import \w+|from \S+ import |def \w+\(|class \w+[:(]|console\.log\()"
    r"|\b(?:code snippets?|source code)\b",
    re.I | re.M,
)
_LANGUAGE = re.compile(r"\b(?:python|javascript|typescript|java|sql|programming|coding)\b", re.I)
_EXAMPLE = re.compile(r"\b(?:examples?|snippets?|code|programs?|scripts?)\b", re.I)
_REQUEST = re.compile(
    r"\b(?:implement|debug|refactor|pseudocode|write (?:me )?(?:an? )?(?:function|script|program|query)"
    r"|(?:show|give|write|generate|provide|fix|use|run|explain|review)\b.{0,40}\b(?:code|program|snippet|script)"
    r"|(?:in|using|with) (?:python|javascript|typescript|java|sql))\b",
    re.I,
)
_PLAIN = re.compile(
    r"\b(?:(?:no|without|avoid|skip) (?:any )?(?:code|examples?|programs?)|plain english)\b", re.I
)
_FOLLOWUP = re.compile(
    r"^(?:continue|go on|(?:please )?(?:fix|explain|rewrite|simplify|optimize|debug) (?:it|that|this)|make it)\b",
    re.I,
)
_STYLE = re.compile(
    r"^(?:short|concise|brief|detailed|simple|practical) (?:answers|responses|replies)\b", re.I
)


def refers_to_prior_code(message):
    return bool(
        _FOLLOWUP.match(message.strip())
        or re.search(
            r"\b(?:it|above|previous|earlier|same|your code|the code|another example|(?:this|that) (?:code|example|program|function|script|snippet))\b",
            message,
            re.I,
        )
    )


def use_code(message, recent):
    if _PLAIN.search(message):
        return False
    if (
        _REQUEST.search(message)
        or _SNIPPET.search(message)
        or (_LANGUAGE.search(message) and _EXAMPLE.search(message))
    ):
        return True
    if _FOLLOWUP.match(message.strip()) or re.fullmatch(
        r"(?:please )?(?:show|give)(?: me)? (?:an?|another) example[.!?]?", message.strip(), re.I
    ):
        return bool(recent and (_SNIPPET.search(recent[-1].text) or _LANGUAGE.search(recent[-1].text)))
    return False


@dataclass(frozen=True)
class ChunkExcerpt:
    chunk_id: UUID
    event_id: UUID
    chunk_text: str


def select_context(data, audit):
    """Filter every history path before deduplication and token budgeting."""
    query = data.latest_user_message
    programming = use_code(query, data.recent_events)
    audit["programming_context"] = programming
    # Needing a coding style and needing a specific previous program are distinct.
    followup = refers_to_prior_code(query) and (programming or bool(_EXAMPLE.search(query)))
    audit["prior_code"] = followup

    # Preserve mandatory constraints. A language/example preference is conditional,
    # while its length preference can be useful even on unrelated turns.
    asking_preferences = re.search(r"\b(?:my preferences|i prefer|i like)\b", query, re.I)
    keep = []
    for memory in data.structured_memories:
        text = memory.value_json["text"]
        if (
            not programming
            and not asking_preferences
            and memory.type == "preference"
            and (_LANGUAGE.search(text) or _EXAMPLE.search(text) or _SNIPPET.search(text))
        ):
            style = _STYLE.match(text)
            if not style:
                continue
            data.preference_text[str(memory.memory_id)] = style.group()
        keep.append(memory)
    data.structured_memories = keep
    audit["shortened_preferences"] = list(data.preference_text)

    def relevant(text):
        if _SNIPPET.search(text):
            return followup
        # Keep facts such as "My Python interview is on Friday". The language
        # name alone is not evidence that this is a program or a request for one.
        preference = re.search(r"\b(?:i prefer|preference|prefer to)\b", text, re.I)
        if preference and (_LANGUAGE.search(text) or _EXAMPLE.search(text)):
            return False  # The active structured preference is already available.
        return followup or not (_REQUEST.search(text) or (_LANGUAGE.search(text) and _EXAMPLE.search(text)))

    def excerpt(text):
        if relevant(text):
            return text
        if _SNIPPET.search(text):
            return ""
        # A single message may also contain a location or time we still need.
        return " ".join(s for s in re.split(r"(?<=[.!?])\s+", text) if relevant(s))

    events = []
    for event in data.recent_events:
        if event.role != "user":
            if relevant(event.text):
                events.append(event)
        elif value := excerpt(event.text):
            events.append(Excerpt(event.id, value))
    data.recent_events = events
    data.retrieved_chunks = [
        ChunkExcerpt(c.chunk_id, c.event_id, value)
        for c in data.retrieved_chunks
        if (value := excerpt(c.chunk_text))
    ]
    audit["selected"] = [str(c.chunk_id) for c in data.retrieved_chunks]
    if data.summary and not relevant(json.dumps(data.summary.summary_json)):
        # The local rules summary duplicates raw memories and recent turns.
        data.summary = None
        audit["excluded_summary"] = "unrelated_examples"
