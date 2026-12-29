import pytest

from scripts.memory_study import run
from scripts.report_memory import analyze, binary, exact


def test_exact_and_missing():
    assert exact(5, 0) == 0.0625 and exact(0, 0) == 1
    rows = [("a", True, False), ("b", False, True), ("c", False, True)]
    m = binary(rows)
    assert m["wins"] == 2 and m["losses"] == 1 and m["delta"]["n"] == 3
    assert binary([])["recent"] is None


def test_failed_pairs_count_as_failures():
    trial = dict(status="timeout", strategy="recent", phrase=False, answer=None)
    pair = dict(
        trials=[trial, dict(trial, strategy="adaptive_v2")],
        group="a",
        comparable=False,
        ref=None,
        human=None,
        label={"unknown": True},
    )
    data = analyze([pair])
    assert data["phrase"]["both_fail"] == 1
    assert data["savings_full"] is None and data["independent"]["n"] == 0


def test_freeze_mismatch(monkeypatch):
    monkeypatch.setattr("scripts.memory_study.freeze", lambda *a: {})
    with pytest.raises(ValueError, match="Freeze"):
        run(dict(run="xx", corpus="demo", output=96))
