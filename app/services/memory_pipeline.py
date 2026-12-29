import re
from datetime import datetime, timezone
from typing import List

from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db import models
from app.services.llm_structured_memory_extractor import LLMStructuredMemoryExtractor
from app.services.local_profile import statements
from app.services.local_tasks import completion, match_task
from app.services.memory_candidate_extractor import (
    Candidate,
    MemoryCandidateExtractor,
    canonical_key,
)
from app.services.memory_gate import GateResult, MemoryGate, RuleGate
from app.services.memory_verifier import verify_candidates
from app.services.visibility import retire


class MemoryPipeline:
    def __init__(self, *, offline=False):
        self.settings = get_settings()
        self.offline = offline
        if offline:
            self.settings = Settings(
                memory_extraction_enabled=True,
                memory_extract_roles="user",
                memory_gate_enabled=True,
                memory_gate_threshold=0.55,
                llm_memory_extractor_enabled=False,
            )
        self.gate = RuleGate() if offline else MemoryGate()
        self.extractor = MemoryCandidateExtractor(offline=offline)
        self.llm_extractor = None if offline else LLMStructuredMemoryExtractor()

    def _role_allowed(self, role: str) -> bool:
        roles = {r.strip().lower() for r in self.settings.memory_extract_roles.split(",")}
        return role.lower() in roles

    def store(self, db, event, candidates):
        stored = []
        scope = dict(user_id=event.user_id, session_id=event.session_id)
        when = (event.created_at or datetime.now(timezone.utc)).isoformat()
        for cand in candidates:
            base = db.query(models.Memory).filter_by(**scope, status="active", type=cand.type)
            value = cand.value.casefold()
            subject = cand.metadata.get("subject", value)
            polarity = True
            if cand.type == "constraint":
                polarity = not value.startswith(("avoid ", "do not ", "never "))
                subject = re.sub(r"^(avoid |do not |never )| (are|is) okay now$", "", value)
            if cand.metadata.get("action") == "complete":
                match = (
                    match_task(base.all(), subject)
                    if self.settings.local_chat_path
                    else base.filter_by(subject=subject).first()
                )
                if match:
                    retire(db, match, when, "done")
                continue
            matches = base.filter_by(subject=subject).limit(2).all()
            same = base.filter_by(canonical_key=cand.canonical_key).first()
            conflict = None
            if cand.metadata.get("replaces"):
                conflict = base.filter_by(subject=cand.metadata["replaces"]).first()
                db.query(models.Event).filter_by(id=event.id).update({"visible": False})
                if conflict and conflict is not same:
                    retire(db, conflict, when)
            if same:
                if conflict and conflict is not same:
                    same.value_json = {**same.value_json, "supersedes": str(conflict.memory_id)}
                sources = {str(i): i for i in same.source_event_ids}
                sources[str(event.id)] = event.id
                same.source_event_ids = list(sources.values())
                stored.append(same)
                continue
            if len(matches) == 1 and (
                cand.type == "fact"
                or (cand.type == "constraint" and matches[0].value_json.get("polarity") != polarity)
            ):
                conflict = matches[0]
            data = dict(
                text=cand.value,
                canonical_key=cand.canonical_key,
                metadata={k: v for k, v in cand.metadata.items() if k != "replaces"},
                extractor=cand.extractor,
                subject=subject,
                polarity=polarity,
                valid_from=when,
                valid_until=None,
            )
            if conflict:
                if conflict.status == "active":
                    retire(db, conflict, when)
                data["supersedes"] = str(conflict.memory_id)
            mem = models.Memory(
                **scope,
                type=cand.type,
                subject=subject,
                canonical_key=cand.canonical_key,
                value_json=data,
                status="active",
                confidence=cand.confidence,
                source_event_ids=[event.id],
            )
            if self.offline:
                from uuid import uuid5

                mem.memory_id = uuid5(event.id, cand.canonical_key)
            db.add(mem)
            db.flush()
            stored.append(mem)
        return stored

    def extract(self, db: Session, event: models.Event) -> List[Candidate]:
        if not self.settings.memory_extraction_enabled:
            return []
        if not self._role_allowed(event.role):
            return []
        gate_result: GateResult = (
            self.gate.predict(event.text) if self.settings.memory_gate_enabled else GateResult(worthy=True)
        )
        scope = f"{event.user_id}:{event.session_id}"
        updates = []
        if self.settings.local_chat_path and event.role == "user":
            target = completion(event.text)
            if target:
                return [
                    Candidate(
                        "task",
                        target,
                        0.95,
                        event.text,
                        str(event.id),
                        canonical_key("task", target, scope),
                        {"action": "complete"},
                    )
                ]
            for subject, value in statements(event.text).items():
                updates.append(
                    Candidate(
                        "fact",
                        value,
                        0.95,
                        value,
                        str(event.id),
                        canonical_key("fact", value, scope),
                        {"subject": subject},
                    )
                )
        for clause in re.split(r"[.;]| and ", event.text):
            clause = clause.strip()
            code = re.fullmatch(
                r"(?:(?:correction|update):\s*)?(?:the )?([\w-]+ shipment code) is (?:now )?([\w-]+)",
                clause,
                re.I,
            )
            done = re.fullmatch(r"(?:completed(?: task)?|done|task completed):\s*(.+)", clause, re.I)
            if code and len(code[0]) <= 120:
                subject = code[1].casefold()
                value = f"{subject} is {code[2]}"
                updates.append(
                    Candidate(
                        "fact",
                        value,
                        0.95,
                        clause,
                        str(event.id),
                        canonical_key("fact", value, scope),
                        {"subject": subject},
                    )
                )
            if done:
                value = done[1].casefold()
                updates.append(
                    Candidate(
                        "task",
                        value,
                        0.95,
                        clause,
                        str(event.id),
                        canonical_key("task", value, scope),
                        {"action": "complete"},
                    )
                )
        if updates and not gate_result.worthy:
            return verify_candidates(updates, set())
        if not gate_result.worthy:
            return []

        candidates = self.extractor.extract(event.text, str(event.id), scope)
        for cand in candidates:
            if cand.type == "preference" and " instead of " in cand.value:
                cand.value, old = cand.value.split(" instead of ", 1)
                cand.metadata["replaces"] = old
                cand.canonical_key = canonical_key(cand.type, cand.value, scope)
        if any(c.metadata.get("action") == "complete" for c in updates):
            candidates = [c for c in candidates if c.type != "task"]
        candidates.extend(updates)
        # adjust confidence by gate type probs if available
        for cand in candidates:
            if gate_result.probs:
                cand.confidence *= max(0.5, gate_result.probs.get(cand.type, 0.0))

        existing_keys = set()
        # Repeated evidence must reach store so its source ID is retained.
        candidates = verify_candidates(candidates, set())

        # LLM fallback if enabled and needed
        if self.settings.llm_memory_extractor_enabled:
            best_conf = max([c.confidence for c in candidates], default=0.0)
            if (
                not candidates or best_conf < self.settings.llm_memory_extractor_min_conf
            ) and gate_result.worthy:
                llm_cands = self.llm_extractor.extract(
                    event.text, event.user_id, event.session_id, str(event.id), existing_keys
                )
                candidates.extend(llm_cands)

        if not candidates:
            return []
        # Deduplicate across all candidates by canonical_key, keeping highest confidence
        dedup: dict[str, Candidate] = {}
        for cand in candidates:
            if cand.canonical_key not in dedup or dedup[cand.canonical_key].confidence < cand.confidence:
                dedup[cand.canonical_key] = cand

        return list(dedup.values())

    def run(self, db, event):
        candidates = self.extract(db, event)
        return self.store(db, event, candidates) if candidates else []
