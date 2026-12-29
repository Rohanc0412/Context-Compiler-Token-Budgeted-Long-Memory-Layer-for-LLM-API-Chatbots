import json
from collections import defaultdict
from typing import Any, Dict, List
from uuid import UUID

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db import models
from app.services.llm_client import get_llm_client
from app.services.visibility import active, history


class SummaryService:
    def __init__(self):
        self.settings = get_settings()
        self.llm = get_llm_client()

    def _stringify_uuids(self, obj: Any) -> Any:
        if isinstance(obj, UUID):
            return str(obj)
        if isinstance(obj, list):
            return [self._stringify_uuids(x) for x in obj]
        if isinstance(obj, dict):
            return {k: self._stringify_uuids(v) for k, v in obj.items()}
        return obj

    def generate_summary(self, db, user_id, session_id):
        from fastapi import HTTPException

        from app.services.state import lock_owner, preferences

        cfg = preferences(db, user_id)
        if not cfg.enable_memory:
            raise HTTPException(409, "Memory disabled")
        scope = dict(user_id=user_id, session_id=session_id)

        def version():
            row = (
                db.query(models.Event.id)
                .filter_by(**scope)
                .order_by(models.Event.created_at.desc(), models.Event.id.desc())
                .first()
            )
            return row[0] if row else None

        original = version()
        if self.settings.use_llm_summary:
            content = self.generate_summary_llm(db, user_id, session_id)
        else:
            content = self.rules(db, user_id, session_id)
        lock_owner(db, user_id, cfg.epoch)
        if version() != original:
            raise HTTPException(409, "History changed during summarization")
        previous = db.query(models.Summary).filter_by(**scope, last_event_id=original).first()
        if previous:
            return previous
        summary = models.Summary(**scope, summary_json=content, last_event_id=original)
        db.add(summary)
        db.flush()
        return summary

    def rules(self, db, user_id, session_id):
        memories = active(db, user_id, session_id)
        grouped: Dict[str, List[dict]] = defaultdict(list)
        for mem in memories:
            grouped[mem.type].append(
                {"value": mem.value_json, "source_event_ids": mem.source_event_ids, "status": mem.status}
            )
        events = history(db, user_id, session_id, 5)[::-1]
        key_context = [{"event_id": str(ev.id), "role": ev.role, "text": ev.text} for ev in events][::-1]
        summary_json = {
            "preferences": grouped.get("preference", []),
            "active_constraints": grouped.get("constraint", []),
            "open_tasks": grouped.get("task", []),
            "facts": grouped.get("fact", []),
            "decisions": grouped.get("decision", []),
            "key_context": key_context,
        }
        return self._stringify_uuids(summary_json)

    def generate_summary_llm(self, db: Session, user_id: str, session_id: str) -> dict:
        # Pull recent events for context
        events = history(db, user_id, session_id, self.settings.summary_window_events)
        memories = active(db, user_id, session_id)
        transcript = "\n".join([f"{ev.role}: {ev.text}" for ev in events])
        memory_lines = "\n".join([f"{m.type}: {m.value_json.get('text')}" for m in memories])
        prompt = (
            "You are a summarizer. Extract a compact, factual JSON summary from the conversation.\n"
            "Return JSON with keys: preferences, active_constraints, open_tasks, decisions, key_context.\n"
            "Each list item should include a brief text and source_event_ids if clear. Do not invent facts.\n"
            f"Existing structured memory:\n{memory_lines or 'None'}\n\n"
            f"Transcript:\n{transcript}\n"
        )
        llm_text = self.llm.chat(prompt, max_tokens=self.settings.summary_max_output_tokens)
        summary_json: Dict[str, object]
        try:
            summary_json = json.loads(llm_text)
            if not isinstance(summary_json, dict):
                raise ValueError("Expected object")
        except Exception:
            summary_json = {
                "model_summary": llm_text,
                "preferences": [],
                "active_constraints": [],
                "open_tasks": [],
                "decisions": [],
                "key_context": [
                    {"event_id": str(ev.id), "role": ev.role, "text": ev.text} for ev in events[-5:]
                ],
            }

        return self._stringify_uuids(summary_json)
