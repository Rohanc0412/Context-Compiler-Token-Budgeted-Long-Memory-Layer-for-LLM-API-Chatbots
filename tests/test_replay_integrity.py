"""Prove held-out references cannot change either prompt, including on resume."""

from argparse import Namespace
from contextlib import contextmanager

import pytest

from app.services.comparison import Snapshot, Turn
from app.services.compiler import ContextCompiler, WhitespaceTokenCounter
from scripts import evaluate_answers as evaluator
from scripts.experiments import event_id, read, save


def test_missing_pair_resume_and_reference_isolation(tmp_path, monkeypatch):
    class Model(WhitespaceTokenCounter):
        model = "mock-llm"
        calls = 0

        def generate(self, messages, limit, *, seed):
            self.calls += 1
            return "Blue", dict(
                prompt_tokens=self.count(messages[0].content),
                completion_tokens=1,
                encode_ms=0,
                generation_ms=1,
                queue_ms=0,
            )

    model = Model()
    cc = ContextCompiler(model)
    path = tmp_path / "dummy-model"
    path.write_bytes(b"mock")
    cases = [
        dict(
            key=key,
            history=["The door was blue.", "I see."],
            query="What color was the door?",
            source="sample",
            group=key,
        )
        for key in ("one", "two")
    ]

    @contextmanager
    def fixture(key, history):
        turns = tuple(
            Turn(event_id(key, i), role, text)
            for i, (role, text) in enumerate(zip(("user", "assistant"), history))
        )
        yield None, Snapshot("fixture", key, 1, turns, (), key, 0)

    refs = {"one": "Blue", "two": "Green"}
    monkeypatch.setattr(evaluator, "MODEL", path)
    monkeypatch.setattr(evaluator, "corpus", lambda split: (cases.copy(), {"split": split}))
    monkeypatch.setattr(evaluator, "references", lambda manifest: refs)
    monkeypatch.setattr(evaluator, "startup", lambda: (cc, 0))
    monkeypatch.setattr(evaluator, "fixture", fixture)
    monkeypatch.setattr(evaluator, "current", lambda *args: None)
    monkeypatch.setattr(evaluator, "run_dir", lambda name: tmp_path / name)
    args = Namespace(
        run_id="original",
        split="dev",
        seed=2718,
        pairs=2,
        budget=512,
        output=30,
        mode="model-only",
        resume=True,
        opponent="adaptive",
        labels=None,
    )
    evaluator.evaluate(args)
    root = tmp_path / "original"
    first = read(root / "answers/one.json")
    assert len(first["trials"]) == 2 and model.calls == 4
    assert read(root / "answers/two.json")["order"] == first["order"][::-1]
    sheet = read(root / "blind/one.json")
    assert "strategy" not in sheet and "reference" not in sheet
    sheet["reviewers"] = [dict(reviewer="test")]
    save(root / "blind/one.json", sheet)
    (root / "answers/two.json").unlink()
    evaluator.evaluate(args)
    assert read(root / "answers/one.json") == first and model.calls == 6
    assert read(root / "blind/one.json") == sheet
    refs["one"] = "unseen contrasting reply"
    args.run_id = "different"
    evaluator.evaluate(args)
    second = read(tmp_path / "different/answers/one.json")
    for a, b in zip(first["trials"], second["trials"]):
        assert a["prompt"] == b["prompt"] and a["source"] == b["source"] and a["input"] == b["input"]

    def scores(name):
        return [
            row["proxy_f1"] for row in read(tmp_path / name / "answer-scores.json") if row["key"] == "one"
        ]

    assert scores("original") == [1, 1] and scores("different") == [0, 0]
    args.budget = 256
    with pytest.raises(SystemExit, match="Frozen"):
        evaluator.evaluate(args)
