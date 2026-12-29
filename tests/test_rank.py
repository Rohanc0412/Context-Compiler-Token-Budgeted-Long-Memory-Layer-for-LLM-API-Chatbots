import pytest

from app.services.event_store import EventStore
from app.services.retrieval import RetrievalService


def test_bounded_audit(db_session):
    store = EventStore()
    for i in range(12):
        store.store_event(db_session, "u", "s", "user", f"receipt number {i}")
    for method in ("fusion", "lexical", "diverse"):
        audit = {}
        rows, _ = RetrievalService().retrieve(
            db_session, "u", "s", "receipt", method=method, top_k=2, pool=4, audit=audit
        )
        assert len(rows) == 2 and audit["count"] == 4
        assert audit["candidates"][0]["ranks"] == {"0": 1}
        assert "receipt" not in str(audit)
    with pytest.raises(ValueError):
        RetrievalService().retrieve(db_session, "u", "s", "q", method="exact")
