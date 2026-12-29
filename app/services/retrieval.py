"""Tenant-scoped lexical and vector search with reciprocal rank fusion."""

import re
import time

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
from app.services.visibility import active

Chunk, Event, Embedding = models.EventChunk, models.Event, models.Embedding
STOP = set("a the is it of i in for my what which do did where how to on was are about please me".split())


def search_terms(text):
    return {t for t in re.findall(r"[^\W_]+", text.casefold()) if len(t) > 2 and t not in STOP}


def fuse(rankings, k, *, diverse=False, audit=None):
    ranks = {}
    scores, records = {}, {}
    for lane, ranking in enumerate(rankings):
        seen = set()
        for rank, chunk in enumerate(ranking, 1):
            key = " ".join(chunk.chunk_text.casefold().split())
            if key in seen:
                continue
            seen.add(key)
            ranks.setdefault(key, {})[str(lane)] = rank
            records.setdefault(key, chunk)
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
    ordered = sorted(scores, key=lambda s: (-scores[s], s))
    if audit is not None:
        audit["candidates"] = [
            dict(id=str(records[key].chunk_id), ranks=ranks[key], score=scores[key]) for key in ordered
        ]
    if diverse:
        # Greedy novelty penalty on normalized word overlap, bounded by the pool.
        chosen = []
        terms = {key: set(key.split()) for key in ordered}
        while ordered and len(chosen) < k:

            def adjusted(key):
                overlap = max(
                    (
                        len(terms[key] & terms[prior]) / max(1, len(terms[key] | terms[prior]))
                        for prior in chosen
                    ),
                    default=0,
                )
                return scores[key] * (1 - 0.45 * overlap)

            best = max(ordered, key=adjusted)
            ordered.remove(best)
            chosen.append(best)
        ordered = chosen
    return [records[key] for key in ordered[:k]]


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
    def _dense(base, vector, model, limit, *, exact=False):
        # Only compare like models. A fixed-size cast matches the partial HNSW index.
        distance = cast(Embedding.embedding_vector, Vector(len(vector))).cosine_distance(vector)
        return (
            base.join(Embedding, Embedding.chunk_id == Chunk.chunk_id)
            .filter(
                Embedding.model_name == model, func.vector_dims(Embedding.embedding_vector) == len(vector)
            )
            .order_by(distance + 0.0 if exact else distance)
            .limit(limit)
            .all()
        )

    def retrieve(
        self,
        db: Session,
        user_id: str,
        session_id: str,
        query_text: str,
        top_k: int | None = None,
        *,
        redact_input=True,
        method=None,
        pool=None,
        audit=None,
        exclude_events=(),
        include_memories=True,
        user_evidence_only=False,
    ):
        started = time.perf_counter()
        method = method or self.settings.search_method
        if method not in {"lexical", "exact", "approximate", "fusion", "diverse"}:
            raise ValueError("Unknown search method")
        k = max(1, min(top_k or self.settings.retrieval_top_k, 100))
        limit = min(400, max(k, pool or self.settings.candidate_pool or 4 * k))
        text = redact(query_text) if redact_input and self.settings.redact_before_embedding else query_text
        base = (
            db.query(Chunk)
            .join(Event, Event.id == Chunk.event_id)
            .filter(Event.user_id == user_id, Event.session_id == session_id, Event.visible.is_(True))
        )
        if user_evidence_only:
            base = base.filter(Event.role == "user")
        if exclude_events:
            base = base.filter(~Event.id.in_(list(exclude_events)))
        postgres = db.get_bind().dialect.name == "postgresql"
        dense = postgres and not isinstance(self.provider, MockEmbeddingProvider)
        if method in {"exact", "approximate"} and not dense:
            raise ValueError("Dense retrieval requires PostgreSQL and a compatible embedding provider")
        rankings = []
        lanes = []
        fallback = False
        if method not in {"exact", "approximate"}:
            hits = self._lexical(base, text, postgres, limit)
            if user_evidence_only and not postgres:
                # SQLite substring matching also returns e.g. "at" in "tokenization".
                terms = search_terms(text)
                hits = [c for c in hits if terms & search_terms(c.chunk_text)]
            rankings.append(hits)
            lanes.append("lexical")
        if dense and method != "lexical":
            query = getattr(self.provider, "query", self.provider.embed)
            vector = query(text)
            model = getattr(self.provider, "model", self.settings.embedding_model_name)
            candidates = self._dense(base, vector, model, limit, exact=method == "exact")
            if method in {"fusion", "diverse"} and len(candidates) < k:
                # Small scopes are cheap to scan even when post-filtered ANN underfills.
                bound = self.settings.exact_fallback_limit
                if bound and base.limit(bound + 1).count() <= bound:
                    candidates = self._dense(base, vector, model, limit, exact=True)
                    fallback = True
            rankings.append(candidates)
            lanes.append("dense")
        if not user_evidence_only and not any(rankings) and method not in {"exact", "approximate"}:
            rankings.append(base.order_by(Event.created_at.desc(), Chunk.chunk_id).limit(limit).all())
            lanes.append("recent")
        structured = active(db, user_id, session_id) if include_memories else []
        result = fuse(rankings, k, diverse=method == "diverse", audit=audit)
        if audit is not None:
            audit.update(
                method=method,
                lanes=lanes,
                pool=limit,
                k=k,
                exact_fallback=fallback,
                count=len(audit["candidates"]),
                selected=[str(c.chunk_id) for c in result],
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )
        return result, structured
