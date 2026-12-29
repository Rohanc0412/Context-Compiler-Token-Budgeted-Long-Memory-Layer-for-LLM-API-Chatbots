import json
from pathlib import Path

import pytest

from app.services.compiler import ContextCompiler, WhitespaceTokenCounter
from app.services.heldout import holdout
from app.services.paired_eval import prepare, trial
from scripts.report_study import read, scale_summary, stable, summarize


def test_holdout_has_independent_seed():
    for length in (20, 100, 1000):
        cases = list(holdout(length))
        assert len({c.key for c in cases}) == 144
        assert all(c.key.startswith("7309/") for c in cases)
        assert sum(c.answer is None for c in cases) == 24


def test_disabled_retriever_loses_source(db_session):
    case = next(c for c in holdout(100) if c.family == "location" and c.position == "early")
    data, source = prepare(db_session, case)
    compiler = ContextCompiler(WhitespaceTokenCounter())
    assert trial(compiler, case, data, source, 128, "lexical")["retained"]
    data.retrieved_chunks = []
    assert not trial(compiler, case, data, source, 128, "lexical")["retained"]


def test_raw_report():
    report = read("docs/study.json.gz")
    results = summarize(report["rows"])
    assert all(r["violations"] == 0 for r in results.values())
    assert all(r["answer_exact"] is None for r in results.values())
    assert all(r["retained"] is None for r in report["rows"] if not r["answerable"])
    assert "retrieval_ms" not in stable(report)[0]
    with pytest.raises(ValueError):
        summarize(report["rows"][:-1])
    if Path("docs/study-results.json").exists():
        assert json.loads(json.dumps(results)) == json.loads(Path("docs/study-results.json").read_text())
    assert len(scale_summary(read("docs/scale.json.gz"))) == 45


def test_no_duplicate_chunk_in_history(client):
    data = dict(user_id="demo", session_id="d")
    client.post("/events", json=dict(data, role="user", text="The room is Cedarwood.")).raise_for_status()
    result = client.post("/compile", json=dict(data, message="Which room?")).json()
    assert result["compiled_prompt"].count("Cedarwood") == 1
