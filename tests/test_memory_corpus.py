import pytest

from scripts.experiments import event_id
from scripts.prepare_memory_eval import imported, screen, synthetic


def test_frozen_cases():
    rows = list(synthetic())
    assert len(rows) == 240 and rows == list(synthetic())
    assert len({r["group"] for r, _ in rows}) == 240
    assert len({tuple(r["history"]) for r, _ in rows}) == 240
    assert sum(r["split"] == "test" for r, _ in rows) == 120
    for row, label in rows:
        history = {str(event_id(row["key"], i)): t for i, t in enumerate(row["history"])}
        for item in label["required"]:
            assert item["aliases"][0] in history[item["sources"][0]]
        assert "required" not in row and "reference" not in row


def test_never_import_live_data(tmp_path):
    with pytest.raises(ValueError):
        imported(tmp_path / "chat.sqlite3", [])
    assert screen("Please rewrite that") == "reference_signal"
