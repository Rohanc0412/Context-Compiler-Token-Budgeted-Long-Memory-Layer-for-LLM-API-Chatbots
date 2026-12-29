"""Atomic writes, opt-out, idempotency and summary outbox."""

import sqlalchemy as sa
from alembic import op

revision = "0003_atomic"
down_revision = "0002_search"


def upgrade():
    op.add_column("events", sa.Column("visible", sa.Boolean(), nullable=False, server_default=sa.true()))
    op.add_column("memories", sa.Column("subject", sa.String()))
    op.execute("""UPDATE events SET visible=false WHERE id IN
        (SELECT unnest(source_event_ids) FROM memories WHERE status!='active')""")
    op.execute("UPDATE memories SET subject=lower(value_json->>'text')")
    op.execute("""UPDATE memories SET subject=
      regexp_replace(lower(value_json->>'text'), '^(avoid |do not |never )| (are|is) okay now$', '', 'g')
      WHERE type='constraint'""")
    op.add_column("user_configs", sa.Column("epoch", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("memories", sa.Column("canonical_key", sa.String()))
    op.execute("UPDATE memories SET canonical_key=value_json->>'canonical_key'")
    # Fail without silently discarding conflicting legacy rows.
    op.create_index(
        "uq_active_memory",
        "memories",
        ["user_id", "session_id", "canonical_key"],
        unique=True,
        postgresql_where=sa.text("status='active'"),
    )
    op.create_index("uq_summary_event", "summaries", ["last_event_id"], unique=True)
    op.create_table(
        "receipts",
        sa.Column("user_id", sa.String(), primary_key=True),
        sa.Column("session_id", sa.String(), primary_key=True),
        sa.Column("operation", sa.String(), primary_key=True),
        sa.Column("key", sa.String(128), primary_key=True),
        sa.Column("fingerprint", sa.String(), nullable=False),
        sa.Column("result", sa.JSON(), nullable=False),
    )
    op.create_table(
        "pending_summaries",
        sa.Column("user_id", sa.String(), primary_key=True),
        sa.Column("session_id", sa.String(), primary_key=True),
        sa.Column("event_id", sa.Uuid(), sa.ForeignKey("events.id"), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("due", sa.Float(), nullable=False),
        sa.Column("created", sa.Float(), nullable=False),
    )


def downgrade():
    op.drop_column("events", "visible")
    op.drop_column("memories", "subject")
    op.drop_table("pending_summaries")
    op.drop_table("receipts")
    op.drop_index("uq_summary_event", table_name="summaries")
    op.drop_index("uq_active_memory", table_name="memories")
    op.drop_column("memories", "canonical_key")
    op.drop_column("user_configs", "epoch")
