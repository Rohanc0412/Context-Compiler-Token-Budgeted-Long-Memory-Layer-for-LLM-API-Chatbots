"""Selection and scoped direct replies for local experiments."""

import os
import re
from dataclasses import replace
from functools import lru_cache
from time import perf_counter_ns

from app.services.comparison import cost, elapsed
from app.services.local_context import select_context
from app.services.local_profile import preference_only, profile_reply, recall_question
from app.services.local_schedule import resolve_schedule, schedule_update
from app.services.local_tasks import task_intent, task_reply


def direct_answer(snap, question, trace, sources):
    ids = trace.included_ids
    if recall_question(question):
        selected = set(ids["recent_event_ids"])
        events = [t for t in sources if t.role == "user" and str(t.id) in selected]
        return "profile", profile_reply(events, snap.facts, ids)
    if match := schedule_update(question):
        return "schedule", "Got it. Your " + match[0][3:].strip().rstrip(".!") + "."
    if preference_only(question):
        return "preference", "Got it. I'll follow that preference in my replies."
    intent = task_intent(question)
    if intent:
        return "tasks", task_reply(intent, question, snap.facts, ids)
    return None


_SKIP = set(
    "the what then with them from have that this there would could about which were your has how can you please any where are did does and who was for our why tell give should will they now when make just".split()
)
_REFERENCE = re.compile(
    r"\b(?:that|this|these|those|it|above|previous|former|latter|same|more|another|continue|again|rewrite|shorter|expand|elaborate|simplify|them|instead|translate|explain further)\b",
    re.I,
)
_PROFILE = re.compile(r"\b(?:my|mine|i am|i'm|about me|remember me|who am i)\b", re.I)
_SUMMARY = re.compile(r"\b(?:recap|summari[sz]e|summary|progress so far)\b", re.I)
_LOOKUP = re.compile(
    r"\b(?:earlier|original|first|ago|remember|decide|decided|we choose|we chose|our|was|remind|previously)\b",
    re.I,
)


def terms(text):
    return {
        w for w in re.findall(r"[^\W_]+", text.casefold()) if (len(w) > 2 or w.isdigit()) and w not in _SKIP
    }


@lru_cache(maxsize=1)
def encoder(path):
    from app.services.local_vectors import LocalVectors

    return LocalVectors(path)


def rank(turns, query, depth, audit, disabled):
    targets = terms(query)
    words = [terms(t.text) for t in turns]
    scores = [len(targets & w) / (1 + 0.01 * len(w)) for w in words]
    order = sorted((i for i, v in enumerate(scores) if v), key=lambda i: (scores[i], i), reverse=True)
    path = os.environ.get("CC_ENCODER_PATH")
    audit["dense"] = "disabled" if "dense" in disabled else "unconfigured"
    if path and "dense" not in disabled and turns:
        try:
            enc = encoder(path)
            # Bound optional embedding work on very long histories.
            pool = sorted(set(order[:32]) | set(range(max(0, len(turns) - 32), len(turns))))
            sims = enc.batch([turns[i].text for i in pool]) @ enc.batch([query], query=True)[0]
            dense = [
                pool[i] for i in sorted(range(len(pool)), key=lambda j: -float(sims[j])) if sims[i] > 0.45
            ]
            fusion = {}
            for lane in [order, dense]:
                for n, i in enumerate(lane):
                    fusion[i] = fusion.get(i, 0) + 1 / (61 + n)
            order = sorted(fusion, key=lambda i: (fusion[i], i), reverse=True)
            audit["dense"] = "fusion"
        except (OSError, RuntimeError, ValueError, ImportError):
            audit["dense"] = "lexical_fallback"
    return [turns[i] for i in order[:depth]]


def select(compiler, data, snap, *, reserve=0.75, depth=2, disabled=(), version="adaptive"):
    """Pack whole sources by intent. Exact ChatML recounts protect mandatory content."""
    start = perf_counter_ns()
    q = data.latest_user_message
    lower = q.casefold()
    target = terms(q)
    profile = recall_question(q)
    task = task_intent(q)
    user = [t for t in snap.turns if t.role == "user"]
    schedule = (
        resolve_schedule(user, target, lambda t: t.text)
        if _PROFILE.search(q) and re.search(r"\b(?:when|where|schedule|day|time|date|location)\b", lower)
        else []
    )
    personal = bool(_PROFILE.search(q))
    follow = bool(_REFERENCE.search(q))
    # Short, connected exchanges often rely on the assistant's immediately preceding text.
    if snap.turns and not personal and len(snap.turns) <= 8:
        follow = follow or bool(target & terms(snap.turns[-1].text))
    route = (
        "profile"
        if profile
        else "tasks"
        if task
        else "schedule"
        if schedule
        else "update"
        if schedule_update(q) or preference_only(q)
        else "summary"
        if _SUMMARY.search(q) and "summary" not in disabled
        else "personal"
        if personal
        else "recall"
        if _LOOKUP.search(q)
        else "followup"
        if follow or len(q.split()) < 7
        else "general"
    )
    v2 = version == "adaptive_v2"
    if v2:
        # A direct edit of an answer is different from a personal lookup.
        edit = bool(
            re.search(
                r"\b(rewrite|shorten|shorter|rephrase|translate|summari[sz]e (?:this|that)|expand (?:it|that)|continue)\b",
                lower,
            )
        )
        # "Help me improve my draft" refers to content, unlike "What is my name?".
        if route == "personal" and not re.search(
            r"\b(?:who|where|what|when|which|how much|how old|recall|remember|tell me|do you know|did i|have i)\b.{0,48}\b(?:my|mine|me|i)\b",
            lower,
        ):
            route = "followup"
        if edit and route not in {"profile", "tasks", "schedule", "update"}:
            route = "followup"
        elif route == "general" and re.search(
            r"\b(owns?|owner|assigned|responsible|codename|name of|what did|which project)\b", lower
        ):
            route = "recall"
        elif route == "personal" and re.search(r"\b(what did i|did i give|did i say)\b", lower):
            route = "recall"
    if "routing" in disabled:
        route = "general"
    audit = dict(method=version, route=route, depth=depth, reserve=reserve, choices=[], excluded=[])
    candidates = replace(
        data, structured_memories=list(snap.facts), recent_events=list(snap.turns), preference_text={}
    )
    if route != "profile":
        select_context(candidates, audit)
        if (
            v2
            and route == "followup"
            and edit
            and snap.turns
            and snap.turns[-1].role == "assistant"
            and not any(t.id == snap.turns[-1].id for t in candidates.recent_events)
            and not re.search(r"\b(?:no|without|avoid|skip) (?:any )?code\b", lower)
        ):
            candidates.recent_events.append(snap.turns[-1])
    data = replace(data, transcript_limit=None, preference_text=candidates.preference_text)
    available = compiler.budget(data)
    used = cost(compiler, data)
    allowance = int((available - used) * reserve)
    ordered = {t.id: i for i, t in enumerate(snap.turns)}
    seen = set()
    picked = set()

    def take(item, reason, *, ceiling=None, excerpt=True):
        nonlocal data, used
        memory = hasattr(item, "memory_id")
        identifier = str(item.memory_id if memory else item.id)
        text = item.text
        normalized = " ".join(text.casefold().split())
        if identifier in picked:
            return False
        if "dedup" not in disabled and normalized in seen:
            audit["excluded"].append([identifier, "duplicate"])
            return False
        if memory:
            proposed = replace(data, structured_memories=[*data.structured_memories, item])
        else:
            proposed = replace(
                data, recent_events=sorted([*data.recent_events, item], key=lambda t: ordered[t.id])
            )
        total = cost(compiler, proposed)
        if (
            v2
            and total > available
            and excerpt
            and not memory
            and "excerpts" not in disabled
            and reason in {"direct_reference", "reference_question", "ranked_evidence"}
        ):
            # Never split a sentence mid-quantity, owner or negation.
            sentences = list(re.finditer(r"\S.*?(?:[.!?](?=\s|$)|\Z)", text, re.S))
            if len(sentences) > 1:
                best = max(sentences, key=lambda m: len(terms(m[0]) & target))
                if take(replace(item, text=best[0]), reason + "_excerpt", ceiling=ceiling, excerpt=False):
                    return True
        if (
            not v2
            and total > available
            and excerpt
            and not memory
            and reason
            in {
                "direct_reference",
                "reference_question",
                "ranked_evidence",
                "recent_reserve",
                "recent_fill",
            }
            and available - used >= 40
            and "excerpts" not in disabled
        ):
            # Retain a contiguous source excerpt. Never merge across unrelated sentences.
            room = min(ceiling or available, available) - used
            if room >= 40:
                parts = list(re.finditer(r"\S+", text))
                if parts:
                    hit = next((i for i, m in enumerate(parts) if terms(m[0]) & target), 0)
                    size = min(len(parts), max(5, int(room * len(parts) / max(total - used, 1) * 0.88)))
                    while size >= 5:
                        left = min(max(0, hit - size // 3), len(parts) - size)
                        piece = text[parts[left].start() : parts[left + size - 1].end()]
                        if take(
                            replace(item, text=piece), reason + "_excerpt", ceiling=ceiling, excerpt=False
                        ):
                            return True
                        size = int(size * 0.74)
        if total > available or (ceiling is not None and total > ceiling):
            audit["excluded"].append([identifier, "budget" if total > available else "reserve"])
            return False
        audit["choices"].append(dict(id=identifier, reason=reason, tokens=total - used))
        data, used = proposed, total
        seen.add(normalized)
        picked.add(identifier)
        return True

    active = [m for m in candidates.structured_memories if m.type != "constraint"]
    if "structured" in disabled:
        active = []
    if v2 and "recent_first" not in disabled and route in {"general", "followup", "recall"}:
        safe = candidates.recent_events
        # Avoid bringing obsolete schedule or task state back through transcript packing.
        state = any(
            re.search(r"\b(rescheduled|cancelled|completed|done:|correction:)\b", t.text, re.I)
            for t in user
        )
        if (
            not state
            and len(safe) <= 12
            and not active
            and cost(compiler, replace(data, recent_events=safe)) <= available
        ):
            for t in safe:
                take(t, "recent_complete")
            audit["selection_ms"] = elapsed(start)
            return data, audit
        if route == "followup" and safe and "recency" not in disabled:
            take(safe[-1], "direct_reference")
            if len(safe) > 1:
                take(safe[-2], "reference_question")
    # Latest corrections and mixed personal questions get first claim on space.
    for t in schedule:
        take(t, "current_schedule")
    wants_tasks = bool(re.search(r"\b(?:tasks?|pending|to-do|todo)\b", lower))
    for m in reversed(active):
        if m.type == "task" and (route == "tasks" or wants_tasks):
            take(m, "open_task")
        elif (
            m.type == "fact"
            and route in {"profile", "personal", "schedule", "recall", "summary"}
            and (profile or (m.subject or "").split(".")[-1] in target or target & terms(m.text))
        ):
            take(m, "active_fact")
        elif m.type == "decision" and (route == "summary" or target & terms(m.text)):
            take(m, "decision")

    if route == "profile":
        from app.services.local_profile import statements

        known = {m.subject for m in active if m.type == "fact"}
        for t in reversed(user[-200:]):
            fields = statements(t.text)
            extra = [v for k, v in fields.items() if k not in known]
            if extra:
                take(replace(t, text=". ".join(extra)), "legacy_profile")
                known.update(fields)
    for m in reversed(active):
        if m.type == "preference" and (
            profile
            or str(m.memory_id) in data.preference_text
            or target & terms(m.text)
            or re.search(
                r"\b(?:short|detailed|brief|concise) (?:answers|replies|responses)\b", m.text, re.I
            )
        ):
            take(m, "style" if not profile else "preference")
    if route in {"profile", "tasks", "update", "schedule"}:
        audit["selection_ms"] = elapsed(start)
        return data, audit

    turns = candidates.recent_events
    if v2 and route in {"recall", "general"} and "old_evidence" not in disabled:
        before = perf_counter_ns()
        ranked = rank([t for t in turns if t.role == "user"], q, depth, audit, disabled)
        audit["ranking_ms"] = elapsed(before)
        audit["ranked"] = [str(t.id) for t in ranked]
        # A low-overlap match alone cannot evict the immediately preceding exchange.
        strong = [t for t in ranked if len(terms(t.text) & target) >= 2 or route == "recall"]
        for t in strong:
            take(t, "ranked_evidence")
        if route == "recall" and strong:
            audit["selection_ms"] = elapsed(start)
            return data, audit
        for t in reversed(turns[-12:]):
            if not take(t, "recent_fill") and str(t.id) not in picked:
                break
        audit["selection_ms"] = elapsed(start)
        return data, audit
    if route == "followup" and snap.turns and not v2:
        turns = (
            list(snap.turns)
            if "code" in lower
            or re.search(r"\b(?:shorter|rewrite|translate|continue|simplify)\b", lower)
            or (
                audit.get("programming_context")
                and not re.search("preference|i prefer", snap.turns[-1].text, re.I)
            )
            else turns
        )
    if route == "followup" and turns and "recency" not in disabled:
        take(turns[-1], "direct_reference")
        if len(turns) > 1:
            take(turns[-2], "reference_question")
    if route == "summary" and user:
        # Extractive summary with individual source IDs, no generated guesses.
        for idx in sorted({0, len(user) // 2, len(user) - 1}, reverse=True):
            t = user[idx]
            take(replace(t, text=re.split(r"(?<=[.!?])\s+", t.text)[0][:240]), "summary_excerpt")
    if "recency" not in disabled and route in {"general", "followup"}:
        ceiling = used + allowance
        for t in reversed(turns[-6:]):
            if not take(t, "recent_reserve", ceiling=ceiling) and str(t.id) not in picked:
                break
    before = perf_counter_ns()
    ranked = rank([t for t in turns if t.role == "user"], q, depth, audit, disabled)
    audit["ranking_ms"] = elapsed(before)
    audit["ranked"] = [str(t.id) for t in ranked]
    for t in ranked:
        take(t, "ranked_evidence")
    if route == "followup" or route == "summary" or (route == "general" and ranked):
        for t in reversed(turns[-12:]):
            if available - used < 6:
                break
            take(t, "recent_fill")
    audit["selection_ms"] = elapsed(start)
    return data, audit
