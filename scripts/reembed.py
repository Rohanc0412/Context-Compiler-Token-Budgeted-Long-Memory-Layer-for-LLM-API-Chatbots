"""Explicit, restartable local re-indexing for a single synthetic test tenant."""

import argparse
import os

from sqlalchemy import func, or_
from sqlalchemy.dialects.postgresql import insert

from app.db.models import Embedding, Event, EventChunk
from app.db.session import SessionLocal, engine
from app.services.redaction import redact
from app.services.state import lock_owner, preferences


def reembed(user, batch=32, *, max_batches=None):
    if (
        engine.dialect.name != "postgresql"
        or engine.url.database != "compiler_ci"
        or os.getenv("ALLOW_TEST_DATABASE") != "1"
    ):
        raise RuntimeError("Use the disposable compiler_ci database")
    from app.services.embedding import local_provider

    provider = local_provider(os.environ["LOCAL_EMBEDDING_PATH"])
    if not 1 <= batch <= 128:
        raise ValueError("Batch must be 1 to 128")
    processed = 0
    with SessionLocal() as db:
        while True:
            cfg = preferences(db, user)
            if not cfg.enable_memory:
                return processed
            rows = (
                db.query(EventChunk)
                .join(Event)
                .outerjoin(Embedding)
                .filter(
                    Event.user_id == user,
                    Event.visible.is_(True),
                    or_(
                        Embedding.chunk_id.is_(None),
                        Embedding.model_name != provider.model,
                        Embedding.embedding_vector.is_(None),
                        func.vector_dims(Embedding.embedding_vector) != provider.dim,
                    ),
                )
                .order_by(EventChunk.chunk_id)
                .limit(batch)
                .all()
            )
            if not rows:
                return processed
            vectors = provider.batch([redact(r.chunk_text) for r in rows])
            lock_owner(db, user, cfg.epoch)
            for row, vector in zip(rows, vectors):
                values = dict(embedding_vector=vector.tolist(), model_name=provider.model)
                stmt = insert(Embedding).values(chunk_id=row.chunk_id, **values)
                db.execute(stmt.on_conflict_do_update(index_elements=["chunk_id"], set_=values))
            db.commit()
            processed += len(rows)
            if max_batches is not None and processed >= batch * max_batches:
                return processed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("user")
    reembed(parser.parse_args().user)
