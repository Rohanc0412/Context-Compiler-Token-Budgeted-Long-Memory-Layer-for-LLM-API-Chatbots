"""Record exact wire messages, input accounting and separate provider usage."""

import sqlalchemy as sa
from alembic import op

revision = "0004_budget"
down_revision = "0003_atomic"


def upgrade():
    for name in ("messages", "accounting", "provider_usage"):
        op.add_column("prompt_traces", sa.Column(name, sa.JSON()))


def downgrade():
    for name in ("messages", "accounting", "provider_usage"):
        op.drop_column("prompt_traces", name)
