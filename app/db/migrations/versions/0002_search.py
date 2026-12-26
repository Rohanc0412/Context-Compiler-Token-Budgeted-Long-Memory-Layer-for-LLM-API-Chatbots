"""Add scoped history, full text and model-specific vector indexes."""

from alembic import op

revision = "0002_search"
down_revision = "0001_init"
branch_labels = None
depends_on = None


def upgrade():
    op.create_index("ix_history_scope", "events", ["user_id", "session_id", "created_at"])
    op.create_index("ix_memory_scope", "memories", ["user_id", "session_id", "status"])
    op.execute(
        "CREATE INDEX ix_chunk_fts ON event_chunks USING gin (to_tsvector('simple'::regconfig, chunk_text))"
    )
    op.execute("""CREATE INDEX ix_embedding_small ON embeddings USING hnsw
        ((embedding_vector::vector(1536)) vector_cosine_ops)
        WHERE model_name = 'text-embedding-3-small' AND vector_dims(embedding_vector) = 1536""")


def downgrade():
    for index in ("ix_embedding_small", "ix_chunk_fts", "ix_memory_scope", "ix_history_scope"):
        op.drop_index(index)
