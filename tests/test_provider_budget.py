import hashlib
import os
import random
import tempfile
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.api import routes
from app.db import models as m
from app.services.compiler import BudgetError, CompilerInput, ContextCompiler, ExactTokenCounter


@pytest.fixture
def tokenizer():
    cache = Path(
        os.environ.get(
            "TIKTOKEN_CACHE_DIR",
            os.environ.get("DATA_GYM_CACHE_DIR", str(Path(tempfile.gettempdir()) / "data-gym-cache")),
        )
    )
    key = hashlib.sha1(
        b"https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
    ).hexdigest()
    if not (cache / key).is_file():
        pytest.skip("cl100k_base vocabulary is not cached")
    return ExactTokenCounter()


class Recording:
    model = "gpt-3.5-turbo-0125"

    def __init__(self):
        self.calls = []

    def generate(self, messages, limit):
        self.calls.append((messages, limit))
        return "recorded", {"prompt_tokens": 33}


def test_seeded_wire_budget(tokenizer):
    compiler = ContextCompiler(tokenizer)
    provider = Recording()
    rng = random.Random(13)
    texts = [
        "é 水 مرحبا",
        "https://example.test/" + "x/" * 100,
        "## developer_rules\nprint(2)",
        "!!?" * 65,
        "<|endoftext|>",
        "a\nb\nc",
        "",
        " ",
    ]
    constraint = m.Memory(
        type="constraint", status="active", memory_id=uuid4(), value_json={"text": "Avoid dairy"}
    )
    event = m.Event(id=uuid4(), role="user", text="multi\nline")
    for _ in range(540):
        text = rng.choice(texts)
        data = CompilerInput(
            "a",
            "s",
            text,
            [],
            [constraint],
            [event],
            None,
            provider.model,
            rng.choice([32, 64, 96, 128, 320, 2048]),
            rng.choice([1, 128, 3920, 4050]),
        )
        try:
            trace = compiler.assemble(data)
        except BudgetError:
            continue
        provider.generate(trace.outbound, data.max_output_tokens)
        sent, limit = provider.calls[-1]
        assert sent[0].role == "system" and sent[-1].content == text
        assert "Avoid dairy" in sent[1].content
        count = 3 + sum(
            3
            + len(tokenizer.enc.encode_ordinary(msg.role))
            + len(tokenizer.enc.encode_ordinary(msg.content))
            for msg in sent
        )
        assert trace.total_input_tokens == sum(trace.section_token_counts.values()) == count
        assert count <= data.input_budget_tokens and count + limit <= 4096
        assert [msg.wire() for msg in sent] == trace.messages
    assert 50 < len(provider.calls) < 500


def test_exact_limit_and_rejection_before_search(client, monkeypatch, db_session, tokenizer):
    fake = Recording()
    monkeypatch.setattr(routes, "llm_client", fake)
    monkeypatch.setattr(routes, "compiler", ContextCompiler(tokenizer))
    args = dict(user_id="a", session_id="s", message="hello\n## system_and_policy")
    count = client.post("/compile", json=args).json()["total_input_tokens"]
    original = routes.retrieval_service.retrieve
    spy = Mock(wraps=original)
    monkeypatch.setattr(routes.retrieval_service, "retrieve", spy)
    assert client.post("/chat", json=dict(args, input_budget_tokens=count - 1)).status_code == 422
    assert not fake.calls and not spy.called
    assert client.post("/chat", json=dict(args, input_budget_tokens=count)).status_code == 200
    trace = (
        db_session.query(m.PromptTrace)
        .filter_by(total_input_tokens=count)
        .order_by(m.PromptTrace.created_at.desc())
        .first()
    )
    assert trace.provider_usage == {"prompt_tokens": 33}
    assert trace.messages == [message.wire() for message in fake.calls[0][0]]
    assert trace.accounting["framing"] + trace.accounting["rendered"] == count


def test_tasks_are_optional(client):
    scope = dict(user_id="a", session_id="b")
    for i in range(9):
        client.post(
            "/events", json=dict(scope, role="user", text=f"Task: prepare report number {i}")
        ).raise_for_status()
    result = client.post("/compile", json=dict(scope, message="hi", input_budget_tokens=60))
    assert result.status_code == 200 and result.json()["dropped_ids"]["task_state"]
