from datetime import datetime, timedelta

import pytest

from app.db import models
from app.services.comparison import compare, snapshot, trial
from app.services.compiler import ContextCompiler, WhitespaceTokenCounter


class Fake(WhitespaceTokenCounter):
    model = "mock-llm"

    def generate(self, messages, limit, *, seed):
        return str(seed), dict(
            prompt_tokens=self.count(messages[0].content),
            completion_tokens=1,
            encode_ms=0,
            generation_ms=1,
            queue_ms=0,
        )


@pytest.fixture
def sample(db_session):
    db_session.add_all(
        [
            models.Event(
                user_id="u",
                session_id="s",
                role="user",
                text=f"turn{i}",
                created_at=datetime(2020, 1, 1) + timedelta(seconds=i),
            )
            for i in range(17)
        ]
    )
    for user, session, visible in [("x", "s", True), ("u", "b", True), ("u", "s", False)]:
        db_session.add(
            models.Event(user_id=user, session_id=session, visible=visible, role="user", text="private")
        )
    db_session.commit()
    return ContextCompiler(Fake()), snapshot(db_session, "u", "s")


def test_frozen_read_only(sample, db_session):
    cc, s = sample
    assert len(s.turns) == 17
    before = db_session.query(models.Event).count()
    pair = compare(cc, s, "repeat", 512, methods=("recent", "legacy10"), reverse=True)
    a, b = pair["trials"]
    assert pair["order"] == ["legacy10", "recent"] and a["answer"] == b["answer"] == "2718"
    assert len(a["source"]) == 17 and len(b["source"]) == 10
    assert "private" not in str(pair)
    assert snapshot(db_session, "u", "s").digest == s.digest
    assert db_session.query(models.Event).count() == before
    assert db_session.query(models.PromptTrace).count() == 0
    db_session.add(models.UserConfig(user_id="u", enable_memory=False))
    db_session.commit()
    with pytest.raises(PermissionError):
        snapshot(db_session, "u", "s")


def test_failure_accounting(sample):
    cc, s = sample
    assert trial(cc, s, "hello", "recent", 1)["status"] == "infeasible_budget"
    assert trial(cc, s, "hello " * 4096, "full")["status"] == "infeasible_budget"
    assert trial(cc, s, "hello", "recent", cancelled=lambda: True)["status"] == "cancelled"
    pair = compare(cc, s, "hi", 1, methods=("recent", "legacy10"))
    assert not pair["comparable"] and pair["tokens_saved"] is None
    assert trial(cc, s, "hi", "recent", 60, generate=False)["source"][-1]["text"] == "turn16"


def test_full_never_truncated(sample):
    cc, s = sample
    from dataclasses import replace

    s = replace(s, turns=s.turns * 200)
    full = trial(cc, s, "ask", "full", generate=False)
    assert full["status"] == "window_excluded" and full["full_input"] > 4096


def test_cancellation_between_generations(sample):
    cc, snap = sample
    from unittest.mock import patch

    with patch.object(cc.counter, "generate", wraps=cc.counter.generate) as generate:
        pair = compare(cc, snap, "Which turn?", 512, cancelled=lambda: generate.call_count > 0)
    assert generate.call_count == 1 and not pair["comparable"]
    assert [r["status"] for r in pair["trials"]] == ["ok", "cancelled"]
    assert pair["tokens_saved"] is None
