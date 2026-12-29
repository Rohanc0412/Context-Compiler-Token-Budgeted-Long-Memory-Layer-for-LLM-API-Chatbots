from typing import List
from uuid import uuid4

from app.core.config import get_settings
from app.core.telemetry import record_step
from app.db import models
from app.services.compiler import WhitespaceTokenCounter
from app.services.embedding import MockEmbeddingProvider, get_embedding_provider
from app.services.memory_pipeline import MemoryPipeline
from app.services.redaction import redact


class EventStore:
    def __init__(self):
        self.settings = get_settings()
        self.embedder = get_embedding_provider()
        self.token_counter = WhitespaceTokenCounter()
        self.memory_pipeline = MemoryPipeline()

    redact = staticmethod(redact)

    def chunk_text(self, text: str, target_tokens: int = 300) -> List[str]:
        words = text.split()
        chunks: List[str] = []
        current: List[str] = []
        current_tokens = 0
        for word in words:
            current.append(word)
            current_tokens += 1
            if current_tokens >= target_tokens:
                chunks.append(" ".join(current))
                current = []
                current_tokens = 0
        if current:
            chunks.append(" ".join(current))
        return chunks or [text]

    def prepare(self, db, user_id, session_id, role, text, metadata_json=None, *, redact_input=True):
        event = models.Event(
            id=uuid4(),
            user_id=user_id,
            session_id=session_id,
            role=role,
            text=text,
            metadata_json=metadata_json,
        )
        with record_step("chunk_and_embed"):
            clean = self.redact(text) if redact_input and self.settings.redact_before_embedding else text
            parts = [(part, self.embedder.embed(part)) for part in self.chunk_text(clean)]
        with record_step("memory_extraction"):
            candidates = self.memory_pipeline.extract(db, event)
        return event, parts, candidates

    def persist(self, db, prepared):
        event, parts, candidates = prepared
        db.add(event)
        db.flush()
        for idx, (part, vector) in enumerate(parts):
            chunk = models.EventChunk(
                event_id=event.id,
                chunk_text=part,
                chunk_index=idx,
                token_count=self.token_counter.count(part),
            )
            db.add(chunk)
            db.flush()
            model = (
                "mock-embedding"
                if isinstance(self.embedder, MockEmbeddingProvider)
                else getattr(self.embedder, "model", self.settings.embedding_model_name)
            )
            db.add(models.Embedding(chunk_id=chunk.chunk_id, embedding_vector=vector, model_name=model))
        db.flush()
        if candidates:
            self.memory_pipeline.store(db, event, candidates)
        return event

    def store_event(self, db, user_id, session_id, role, text, metadata_json=None):
        from app.services.state import lock_owner, preferences

        cfg = preferences(db, user_id)
        if not cfg.enable_memory:
            raise ValueError("Memory disabled")
        prepared = self.prepare(
            db, user_id, session_id, role, text, metadata_json, redact_input=cfg.redaction_enabled
        )
        lock_owner(db, user_id, cfg.epoch)
        return self.persist(db, prepared)
