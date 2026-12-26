from typing import List, Set

from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db import models
from app.services.llm_structured_memory_extractor import LLMStructuredMemoryExtractor
from app.services.memory_candidate_extractor import (
    Candidate,
    MemoryCandidateExtractor,
    canonical_key,
)
from app.services.memory_gate import GateResult, MemoryGate, RuleGate
from app.services.memory_verifier import verify_candidates


class MemoryPipeline:
    def __init__(self, *, offline=False):
        self.settings = get_settings()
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

    def _existing_active(self, db: Session, user_id: str, session_id: str) -> List[models.Memory]:
        return (
            db.query(models.Memory)
            .filter(
                models.Memory.user_id == user_id,
                models.Memory.session_id == session_id,
                models.Memory.status == "active",
            )
            .all()
        )

    def _store(self, db: Session, event: models.Event, candidates: List[Candidate]) -> List[models.Memory]:
        stored: List[models.Memory] = []
        existing = self._existing_active(db, event.user_id, event.session_id)
        existing_by_key = {
            m.value_json.get(
                "canonical_key",
                canonical_key(m.type, m.value_json.get("text", ""), f"{event.user_id}:{event.session_id}"),
            ): m
            for m in existing
        }
        for cand in candidates:
            existing_mem = existing_by_key.get(cand.canonical_key)
            if existing_mem:
                # upsert: extend source_event_ids
                ids = {str(item): item for item in existing_mem.source_event_ids or []}
                ids[str(event.id)] = event.id
                existing_mem.source_event_ids = list(ids.values())
                existing_mem.value_json = {
                    **existing_mem.value_json,
                    "text": cand.value,
                    "canonical_key": cand.canonical_key,
                    "metadata": cand.metadata,
                }
                existing_mem.confidence = cand.confidence
                db.add(existing_mem)
                stored.append(existing_mem)
                continue

            mem = models.Memory(
                user_id=event.user_id,
                session_id=event.session_id,
                type=cand.type,
                value_json={
                    "text": cand.value,
                    "canonical_key": cand.canonical_key,
                    "metadata": cand.metadata,
                    "extractor": cand.extractor,
                },
                status="active",
                confidence=cand.confidence,
                source_event_ids=[event.id],
            )

            conflict = self._find_conflict(existing, mem)
            if conflict:
                conflict.status = "outdated"
                mem.value_json["supersedes"] = str(conflict.memory_id)
                db.add(conflict)

            db.add(mem)
            stored.append(mem)
        db.commit()
        return stored

    def _find_conflict(self, existing: List[models.Memory], new_mem: models.Memory):
        if new_mem.type not in ("constraint", "preference"):
            return None
        new_text = (new_mem.value_json.get("text") or "").lower()

        def subject(text):
            for prefix in ("avoid ", "do not ", "never "):
                if text.startswith(prefix):
                    return text[len(prefix) :], False
            for suffix in (" are okay now", " is okay now"):
                if text.endswith(suffix):
                    return text[: -len(suffix)], True
            return text, None

        target, allowed = subject(new_text)
        if allowed is None:
            return None
        for mem in existing:
            if mem.type != new_mem.type or mem.status != "active":
                continue
            old_target, old_allowed = subject(mem.value_json["text"].lower())
            if old_target == target and old_allowed is not None and allowed != old_allowed:
                return mem
        return None

    def run(self, db: Session, event: models.Event) -> List[models.Memory]:
        if not self.settings.memory_extraction_enabled:
            return []
        if not self._role_allowed(event.role):
            return []
        gate_result: GateResult = (
            self.gate.predict(event.text) if self.settings.memory_gate_enabled else GateResult(worthy=True)
        )
        if not gate_result.worthy:
            return []

        scope = f"{event.user_id}:{event.session_id}"
        candidates = self.extractor.extract(event.text, str(event.id), scope)
        # adjust confidence by gate type probs if available
        for cand in candidates:
            if gate_result.probs:
                cand.confidence *= max(0.5, gate_result.probs.get(cand.type, 0.0))

        existing = self._existing_active(db, event.user_id, event.session_id)
        existing_keys: Set[str] = {
            m.value_json.get("canonical_key", canonical_key(m.type, m.value_json.get("text", ""), scope))
            for m in existing
        }
        # Repeated evidence must reach _store so its source ID is retained.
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

        return self._store(db, event, list(dedup.values()))
