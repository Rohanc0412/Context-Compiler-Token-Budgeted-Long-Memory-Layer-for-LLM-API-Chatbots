"""Scoped PostgreSQL retrieval timings on deterministic geometric fixtures."""

import gzip
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
from sqlalchemy import event, text

from app.core.config import get_settings
from app.db.session import SessionLocal, engine
from app.services.retrieval import RetrievalService

MODEL = "scale-fixture-32-v1"
SCOPES = ("large", "medium", "small")
METHODS = ("lexical", "exact", "approximate", "fusion", "diverse")


class Geometry:
    model = MODEL

    def embed(self, query):
        return np.random.default_rng(int(query.split()[-1])).normal(size=32).tolist()


def seed(db, previous, n):
    # A stable UUID maps each chunk back to a known principal for isolation assertions.
    db.execute(
        text("""INSERT INTO events (id,user_id,session_id,role,text)
      SELECT lpad(to_hex(i),32,'0')::uuid,
        CASE WHEN i%100=0 THEN 'small' WHEN i%5=0 THEN 'medium' ELSE 'large' END,
        'office','user', 'Aspen project '||(i%71)||' reference '||i
      FROM generate_series(:lo,:hi) AS t(i)"""),
        {"lo": previous + 1, "hi": n},
    )
    db.execute(
        text("""INSERT INTO event_chunks (chunk_id,event_id,chunk_text,chunk_index,token_count)
        SELECT id,id,text,0,5 FROM events WHERE session_id='office' ON CONFLICT DO NOTHING""")
    )
    db.execute(
        text("""INSERT INTO embeddings(chunk_id,model_name,embedding_vector)
        SELECT lpad(to_hex(i),32,'0')::uuid, 'scale-fixture-32-v1',
        ARRAY(SELECT sin(i*0.013*j*j+cos(i*j*1.719))::real FROM generate_series(1,32) AS u(j))::vector
        FROM generate_series(:lo,:hi) AS t(i)"""),
        {"lo": previous + 1, "hi": n},
    )
    if not previous:
        db.execute(
            text("""CREATE INDEX ix_scale ON embeddings USING hnsw
          ((embedding_vector::vector(32)) vector_cosine_ops)
          WHERE model_name='scale-fixture-32-v1' AND vector_dims(embedding_vector)=32""")
        )
    for table in ("events", "event_chunks", "embeddings"):
        db.execute(text("ANALYZE " + table))
    db.commit()


def measure(db, n):
    search = RetrievalService(Geometry())
    rows = []
    plans = {}
    counts = dict(db.execute(text("SELECT user_id,count(*) FROM events GROUP BY user_id")).all())
    assert sum(counts.values()) == n
    for scope in SCOPES:
        for i in range(-2, 20):
            for method in METHODS:
                audit = {}

                def explain(conn, cursor, statement, params, ctx, many):
                    if "<=>" in statement or "ts_rank_cd" in statement:
                        cursor.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + statement, params)
                        plans.setdefault(scope + "/" + method, []).append(cursor.fetchone()[0][0])

                if i == -2:
                    event.listen(engine, "before_cursor_execute", explain)
                start = perf_counter()
                try:
                    chunks, _ = search.retrieve(
                        db,
                        scope,
                        "office",
                        f"Aspen {i + 10}",
                        top_k=5,
                        pool=20,
                        method=method,
                        audit=audit,
                        include_memories=False,
                    )
                finally:
                    if i == -2:
                        event.remove(engine, "before_cursor_execute", explain)
                elapsed = (perf_counter() - start) * 1000
                ids = [row.event_id.int for row in chunks]
                assert all(
                    scope == ("small" if v % 100 == 0 else "medium" if v % 5 == 0 else "large") for v in ids
                )
                if method == "exact":
                    truth = set(ids)
                    assert len(truth) == 5
                if i >= 0:
                    rows.append(
                        dict(
                            method=method,
                            scope=scope,
                            sample=i,
                            ms=elapsed,
                            ids=ids,
                            recall_at_5=len(truth.intersection(ids)) / 5
                            if method == "approximate"
                            else None,
                            fallback=audit["exact_fallback"],
                            candidate_count=audit["count"],
                        )
                    )
    assert len(plans) == 15
    return dict(
        chunks=n,
        scope_counts=counts,
        bytes=db.scalar(text("SELECT pg_database_size(current_database())")),
        plans=plans,
        samples=rows,
    )


def main():
    if (
        engine.url.database != "compiler_ci"
        or os.getenv("ALLOW_TEST_DATABASE") != "1"
        or os.getenv("ISOLATED_SCALE") != "1"
        or get_settings().enable_openai_client
    ):
        raise RuntimeError("Run via scripts.compose_smoke --scale on a fresh scratch database")
    with SessionLocal() as db:
        if db.scalar(text("SELECT count(*) FROM events")):
            raise RuntimeError("Scale database must be empty")
        report = dict(
            cpu=platform.machine(),
            cpus=os.cpu_count(),
            postgres=db.scalar(text("SHOW server_version")),
            pgvector=db.scalar(text("SELECT extversion FROM pg_extension WHERE extname='vector'")),
            model=MODEL,
            dimensions=32,
            k=5,
            pool=20,
            warmups=2,
            cache="warm database, response cache off",
            runs=[],
        )
        previous = 0
        for n in (1000, 10000, 50000):
            seed(db, previous, n)
            report["runs"].append(measure(db, n))
            print("Measured", n, "chunks", flush=True)
            previous = n
        Path("/tmp/scale.json.gz").write_bytes(gzip.compress(json.dumps(report).encode(), mtime=0))


if __name__ == "__main__":
    main()
