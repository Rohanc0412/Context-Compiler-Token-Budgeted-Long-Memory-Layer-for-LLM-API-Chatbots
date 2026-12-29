import json
from uuid import UUID

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from app.core.config import get_settings

settings = get_settings()


def _json_value(value):
    if isinstance(value, UUID):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def make_engine(url: str):
    options = {"hide_parameters": True}
    if url.startswith("sqlite"):
        options["connect_args"] = {"check_same_thread": False}
        options["json_serializer"] = lambda data: json.dumps(data, default=_json_value)
        if ":memory:" in url:
            from sqlalchemy.pool import StaticPool

            options["poolclass"] = StaticPool
    return create_engine(url, future=True, **options)


engine = make_engine(settings.database_url)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)

Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
