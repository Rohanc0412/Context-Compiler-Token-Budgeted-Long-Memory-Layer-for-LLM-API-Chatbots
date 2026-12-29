import uuid
from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    DDL,
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy import Uuid as UUID
from sqlalchemy import event as sqlalchemy_event
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.db.session import Base


class Event(Base):
    __tablename__ = "events"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(String, index=True, nullable=False)
    session_id = Column(String, index=True, nullable=False)
    visible = Column(Boolean, nullable=False, default=True, server_default="true")
    role = Column(String, nullable=False)  # user or assistant
    text = Column(Text, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        nullable=False,
    )
    metadata_json = Column(JSON().with_variant(JSONB, "postgresql"), nullable=True)

    chunks = relationship("EventChunk", back_populates="event", cascade="all, delete-orphan")


class EventChunk(Base):
    __tablename__ = "event_chunks"
    chunk_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    event_id = Column(UUID(as_uuid=True), ForeignKey("events.id"), nullable=False, index=True)
    chunk_text = Column(Text, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    token_count = Column(Integer, nullable=False)

    event = relationship("Event", back_populates="chunks")
    embedding = relationship(
        "Embedding", back_populates="chunk", uselist=False, cascade="all, delete-orphan"
    )


class Embedding(Base):
    __tablename__ = "embeddings"
    chunk_id = Column(UUID(as_uuid=True), ForeignKey("event_chunks.chunk_id"), primary_key=True)
    # Allow variable dimensions by omitting a fixed size in Vector
    embedding_vector = Column(Vector().with_variant(JSON(), "sqlite"))
    model_name = Column(String, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        nullable=False,
    )

    chunk = relationship("EventChunk", back_populates="embedding")


class Memory(Base):
    __tablename__ = "memories"
    memory_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(String, index=True, nullable=False)
    session_id = Column(String, index=True, nullable=False)
    type = Column(String, nullable=False)  # constraint, preference, decision, task
    subject = Column(String)
    canonical_key = Column(String)
    value_json = Column(JSON().with_variant(JSONB, "postgresql"), nullable=False)
    status = Column(String, nullable=False, default="active")
    confidence = Column(Float, nullable=False, default=0.5)
    source_event_ids = Column(
        ARRAY(UUID(as_uuid=True)).with_variant(JSON(), "sqlite"),
        nullable=False,
        default=list,
    )
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        nullable=False,
    )
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class Summary(Base):
    __tablename__ = "summaries"
    summary_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(String, index=True, nullable=False)
    session_id = Column(String, index=True, nullable=False)
    summary_json = Column(JSON().with_variant(JSONB, "postgresql"), nullable=False)
    last_event_id = Column(UUID(as_uuid=True), ForeignKey("events.id"), nullable=True)
    verified_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        nullable=False,
    )


class PromptTrace(Base):
    __tablename__ = "prompt_traces"
    request_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(String, nullable=False)
    session_id = Column(String, nullable=False)
    accounting = Column(JSON)
    messages = Column(JSON)
    provider_usage = Column(JSON)
    compiled_prompt = Column(Text, nullable=False)
    section_token_counts = Column(JSON().with_variant(JSONB, "postgresql"), nullable=False)
    included_ids = Column(JSON().with_variant(JSONB, "postgresql"), nullable=False)
    dropped_items = Column(JSON().with_variant(JSONB, "postgresql"), nullable=False)
    total_input_tokens = Column(Integer, nullable=False)
    model_name = Column(String, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        nullable=False,
    )


class EvalRun(Base):
    __tablename__ = "eval_runs"
    run_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    suite_name = Column(String, nullable=False)
    metrics_json = Column(JSON().with_variant(JSONB, "postgresql"), nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        nullable=False,
    )


class UserConfig(Base):
    __tablename__ = "user_configs"
    user_id = Column(String, primary_key=True)
    epoch = Column(Integer, nullable=False, default=0, server_default="0")
    enable_memory = Column(Boolean, nullable=False, default=True)
    redaction_enabled = Column(Boolean, nullable=False, default=True)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


# Ensure pgvector extension is available
sqlalchemy_event.listen(
    Base.metadata,
    "before_create",
    DDL("CREATE EXTENSION IF NOT EXISTS vector").execute_if(dialect="postgresql"),
)


Index(
    "uq_active_memory",
    Memory.user_id,
    Memory.session_id,
    Memory.canonical_key,
    unique=True,
    sqlite_where=Memory.status == "active",
    postgresql_where=Memory.status == "active",
)
Index("uq_summary_event", Summary.last_event_id, unique=True)


class Receipt(Base):
    __tablename__ = "receipts"
    user_id = Column(String, primary_key=True)
    session_id = Column(String, primary_key=True)
    operation = Column(String, primary_key=True)
    key = Column(String(128), primary_key=True)
    fingerprint = Column(String, nullable=False)
    result = Column(JSON, nullable=False)


class PendingSummary(Base):
    __tablename__ = "pending_summaries"
    user_id = Column(String, primary_key=True)
    session_id = Column(String, primary_key=True)
    event_id = Column(UUID(as_uuid=True), ForeignKey("events.id"), nullable=False)
    attempts = Column(Integer, nullable=False, default=0)
    due = Column(Float, nullable=False)
    created = Column(Float, nullable=False)
