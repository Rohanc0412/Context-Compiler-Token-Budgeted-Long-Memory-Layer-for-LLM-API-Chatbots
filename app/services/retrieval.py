"""Tenant-scoped lexical and vector search with reciprocal rank fusion."""

import re

from pgvector.sqlalchemy import Vector
from sqlalchemy import case, cast, func, literal_column
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db import models
from app.services.embedding import (
    BaseEmbeddingProvider,
    MockEmbeddingProvider,
    get_embedding_provider,
)
from app.services.redaction import redact

Chunk, Event, Embedding = models.EventChunk, models.Event, models.Embedding
STOP = set("a the is it of i in for my what which do did where how to on was are about please me".split())


def fuse(rankings, k):
    scores, records = {}, {}
    for ranking in rankings:
        seen = set()
        for rank, chunk in enumerate(ranking, 1):
            key = " ".join(chunk.chunk_text.casefold().split())
            if key in seen:
                continue
            seen.add(key)
            records.setdefault(key, chunk)
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
    return [records[key] for key in sorted(scores, key=lambda s: (-scores[s], s))[:k]]


class RetrievalService:
    def __init__(self, provider: BaseEmbeddingProvider | None = None):
        self.settings = get_settings()
        self.provider = provider or get_embedding_provider()

    @staticmethod
    def _lexical(base, text, postgres, limit):
        terms = list(dict.fromkeys(t for t in re.findall(r"[^\W_]+", text.casefold()) if t not in STOP))[
            :12
        ]
        if not terms:
            return []
        if postgres:
            config = literal_column("'simple'::regconfig")
            document = func.to_tsvector(config, Chunk.chunk_text)
            query = func.to_tsquery(config, " | ".join(terms))
            score = func.ts_rank_cd(document, query)
            base = base.filter(document.op("@@")(query))
        else:
            score = sum(case((func.lower(Chunk.chunk_text).contains(t), 1), else_=0) for t in terms)
            base = base.filter(score > 0)
        return base.order_by(score.desc(), Event.created_at.desc(), Chunk.chunk_id).limit(limit).all()

    @staticmethod
    def _dense(base, vector, model, limit):
        # Only compare like models. A fixed-size cast matches the partial HNSW index.
        distance = cast(Embedding.embedding_vector, Vector(len(vector))).cosine_distance(vector)
        return (
            base.join(Embedding, Embedding.chunk_id == Chunk.chunk_id)
            .filter(
                Embedding.model_name == model, func.vector_dims(Embedding.embedding_vector) == len(vector)
            )
            .order_by(distance)
            .limit(limit)
            .all()
        )

    def retrieve(
        self, db: Session, user_id: str, session_id: str, query_text: str, top_k: int | None = None
    ):
        k = max(1, min(top_k or self.settings.retrieval_top_k, 100))
        limit = 4 * k
        text = redact(query_text) if self.settings.redact_before_embedding else query_text
        base = (
            db.query(Chunk)
            .join(Event, Event.id == Chunk.event_id)
            .filter(Event.user_id == user_id, Event.session_id == session_id)
        )
        postgres = db.get_bind().dialect.name == "postgresql"
        rankings = [self._lexical(base, text, postgres, limit)]
        if postgres and not isinstance(self.provider, MockEmbeddingProvider):
            rankings.append(
                self._dense(base, self.provider.embed(text), self.settings.embedding_model_name, limit)
            )
        if not any(rankings):
            rankings.append(base.order_by(Event.created_at.desc(), Chunk.chunk_id).limit(limit).all())
        structured = (
            db.query(models.Memory)
            .filter_by(user_id=user_id, session_id=session_id, status="active")
            .order_by(models.Memory.created_at, models.Memory.memory_id)
            .all()
        )
        return fuse(rankings, k), structured
