import os

import pytest

os.environ.update(
    ENVIRONMENT="local",
    API_KEYS="{}",
    ASYNC_SUMMARIES="false",
    DATABASE_URL="sqlite:///:memory:",
    ENABLE_OPENAI_CLIENT="false",
    MEMORY_GATE_PRETRAINED_ENABLED="false",
    LLM_MEMORY_EXTRACTOR_ENABLED="false",
    SPACY_MATCHER_ENABLED="false",
    USE_LLM_SUMMARY="false",
    ENABLE_SEMANTIC_CACHE="false",
    SUMMARY_INTERVAL="10",
    CONTEXT_WINDOW="4096",
    INPUT_TOKEN_BUDGET="3000",
    MAX_OUTPUT_TOKENS="512",
)
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.db.session import Base, get_db, make_engine
from app.main import app


@pytest.fixture
def engine():
    engine = make_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(engine):
    connection = engine.connect()
    transaction = connection.begin()
    SessionTesting = sessionmaker(bind=connection, autocommit=False, autoflush=False, future=True)
    session = SessionTesting()
    yield session
    session.close()
    transaction.rollback()
    connection.close()


@pytest.fixture
def client(db_session):
    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as c:
            yield c
    finally:
        app.dependency_overrides.clear()
