"""Dedicated partial HNSW index for the pinned 768-dimensional local model."""

from alembic import op

revision = "0005_local_index"
down_revision = "0004_budget"


def upgrade():
    op.execute("""CREATE INDEX ix_embedding_nomic ON embeddings USING hnsw
       ((embedding_vector::vector(768)) vector_cosine_ops)
       WHERE model_name='nomic-embed-text-v1.5@e9b6763023c676ca8431644204f50c2b100d9aab'
       AND vector_dims(embedding_vector)=768""")
    op.create_index("ix_outbox_due", "pending_summaries", ["due"])


def downgrade():
    op.drop_index("ix_outbox_due", table_name="pending_summaries")
    op.drop_index("ix_embedding_nomic", table_name="embeddings")
