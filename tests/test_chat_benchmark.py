import pytest

from scripts.evaluate_answers import check_manifest
from scripts.experiments import save
from scripts.report_chat import compile_stats, dist, paired, reviews


def row(strategy, count, key="a", status="ok"):
    return dict(
        key=key,
        group=key,
        status=status,
        strategy=strategy,
        requested=512,
        input=count,
        retention=0.5,
        source="fixture",
        compile_ms=0.8,
    )


def test_timing_and_negative_savings():
    assert dist(range(99))["p95"] is None
    assert dist(range(1, 101))["p95"] == 95
    rows = [
        row("recent", 80),
        row("adaptive", 100),
        row("full", 120),
        row("adaptive", 5, "b", "timeout"),
        row("recent", 200, "b"),
        row("full", None, "b", "window_excluded"),
    ]
    group = compile_stats(rows)["512"]["all"]
    delta = group["comparison"]["recent"]
    assert delta["savings"] == -0.25 and delta["excluded"] == 1
    assert group["comparison"]["full"]["pairs"] == 1
    assert paired([row("recent", 0), row("adaptive", 2)], "recent", "retention")["savings"] is None


def test_manifest_and_blind_review(tmp_path):
    dest = tmp_path / "manifest.json"
    check_manifest(dest, dict(seed=1))
    with pytest.raises(SystemExit):
        check_manifest(dest, dict(seed=2))
    vote = {
        "reviewer": "one",
        "choice": "A",
        "reason": "Uses the right date",
        "A": dict(correct=True, unsupported=False),
        "B": dict(correct=False, unsupported=True),
    }
    save(tmp_path / "blind" / "1.json", dict(reviewers=[vote, dict(vote, reviewer="two", choice="tie")]))
    save(tmp_path / "mapping" / "1.json", ["adaptive", "recent"])
    result = reviews(tmp_path, ["1"])
    assert result["reviewers"] == 2 and result["disagreements"] == 1
    assert result["votes"]["adaptive"] == 1 and result["unsupported_by_vote"]["recent"] == 1


def test_static_report_handles_failures_and_empty_scores():
    from scripts.comparison_html import render
    from scripts.report_chat import histogram

    assert histogram([{"compile_ms": x} for x in [0, 1, 199, 200, None]])["counts"] == [
        1,
        1,
        0,
        0,
        0,
        0,
        0,
        1,
        1,
    ]
    rows = [row("recent", 80), row("adaptive", 120), row("full", None, status="window_excluded")]
    sample = dict(
        environment=dict(cpu="unknown", threads=1, model="local", python="3"),
        cases=1,
        compile_trials=3,
        scale={},
        violations=0,
        statuses={"ok": 2, "window_excluded": 1},
        source_digest="abc",
    )
    html = render(dict(sample, budgets=compile_stats(rows)))
    assert "-50.0%" in html and "window excluded" in html and "<svg" in html
    for r in rows:
        r.update(status="timeout", retention=None, input=None)
    sample["statuses"] = {"timeout": 3}
    html = render(dict(sample, budgets=compile_stats(rows)))
    assert "timeout" in html and "—" in html and "<svg" not in html


def test_rubric_subgroups_hide_labels_and_reject_changes(tmp_path):
    from scripts.experiments import digest
    from scripts.report_chat import rubric_results

    labels = {"a": {"superseded": ["Friday"]}, "b": {"unknown": True}}
    manifest = {"labels": digest(labels), "keys": ["a", "b"]}
    save(
        tmp_path / "answers/a.json",
        {
            "trials": [
                {"strategy": "adaptive", "source": [{"text": "Tuesday"}]},
                {"strategy": "recent", "source": [{"text": "Friday"}]},
            ]
        },
    )
    rows = [
        dict(row(method, 80, key), rubric_pass=method == "adaptive")
        for key in labels
        for method in ["recent", "adaptive"]
    ]
    report = rubric_results(tmp_path, manifest, rows, labels)
    assert report["corrections"]["cases"] == report["unknown"]["cases"] == 1
    assert report["stale_sources"] == {"recent": 1}
    assert "Friday" not in str(report)
    with pytest.raises(ValueError):
        rubric_results(tmp_path, manifest, rows, {})
