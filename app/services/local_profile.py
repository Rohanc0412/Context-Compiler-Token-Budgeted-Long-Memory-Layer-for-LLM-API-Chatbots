"""Personal recall for local chat, including chats predating structured profile facts."""

import re
from dataclasses import dataclass
from uuid import UUID

from app.db.models import Event
from app.services.redaction import redact

_RECALL = re.compile(
    r"(?:what (?:all )?(?:do you (?:already )?(?:know|remember)|have you (?:learned|learnt)) about me"
    r"|what (?:have i|did i) (?:told|tell|shared|share) (?:you )?about (?:me|myself)"
    r"|(?:tell me|summari[sz]e) (?:what you (?:know|remember) about me|my (?:profile|details))"
    r"|who am i)"
    r"(?: so far| from (?:this|our) (?:chat|conversation))?[?!.]*",
    re.I,
)
_FIELDS = {
    "name": r"my name is",
    "goal": r"i(?: am|'m) (?:preparing|applying) for|my (?:career goal|target role) is",
    "project": r"my (?:current )?project is(?: called)?|i(?: am|'m) (?:currently )?working on",
    "location": r"i live in|i(?: am|'m) based in",
    "occupation": r"i work as|my job title is",
}


def recall_question(text):
    return bool(_RECALL.fullmatch(" ".join(text.split()).replace("’", "'")))


def statements(text):
    """Take explicit statements only. An update replaces just its own field."""
    result = {}
    for sentence in re.split(r"(?<=[.!?])\s+|[;\n]", text):
        sentence = re.sub(r"^(?:correction|update):\s*", "", sentence.strip(), flags=re.I)
        if "?" in sentence or not 1 <= len(sentence) <= 120:
            continue
        for field, cue in _FIELDS.items():
            if re.fullmatch(rf"(?:{cue})\s+(?!not\b)\w.*", sentence.replace("’", "'"), re.I):
                result["profile." + field] = sentence.rstrip(".!")
                break
    return result


@dataclass(frozen=True)
class Excerpt:
    id: UUID
    text: str
    role: str = "user"


def prior_statements(db, user, session, memories, *, redact_input):
    """Keep source IDs for older chats without changing their stored events or traces."""
    covered = {m.subject for m in memories if m.type == "fact"}
    rows = (
        db.query(Event.id, Event.text)
        .filter_by(user_id=user, session_id=session, visible=True, role="user")
        .order_by(Event.created_at.desc(), Event.id.desc())
        .limit(200)
    )
    excerpts = []
    for event_id, text in rows:
        fields = statements(redact(text) if redact_input else text)
        fresh = [value for field, value in fields.items() if field not in covered]
        if fresh:
            excerpts.append(Excerpt(event_id, ". ".join(fresh)))
            covered.update(fields)
    return excerpts[::-1]


def profile_reply(events, memories, included):
    """Render only evidence that survived the compiler's input budget."""
    fields = {}
    preferences = []
    for event in events:
        if str(event.id) in included["recent_event_ids"]:
            fields.update(statements(event.text))
    for memory in memories:
        if str(memory.memory_id) not in included["memory_ids"]:
            continue
        text = memory.value_json["text"]
        if memory.type == "fact":
            fields.update(statements(text))
        elif memory.type == "preference":
            preferences.append(text)
    lines = []
    for key, cue in _FIELDS.items():
        statement = fields.get("profile." + key)
        if statement:
            value = re.sub(rf"^(?:{cue})\s+", "", statement.replace("’", "'"), flags=re.I)
            lines.append(f"- {key.capitalize()}: {value}")
    lines.extend("- Preference: " + value for value in preferences)
    if not lines:
        return "I don't see any profile details or preferences in the context available for this chat."
    return "Here’s what you’ve shared in this chat.\n\n" + "\n".join(lines)


def preference_only(text):
    # Do not intercept follow-up questions or requests for actual examples.
    return bool(
        re.fullmatch(
            r"i prefer (?:short|concise|brief|detailed|practical|simple) (?:answers|responses|replies)"
            r"(?: with (?:practical )?(?:\w+ )?examples)?[.!]?",
            text.strip(),
            re.I,
        )
    )
