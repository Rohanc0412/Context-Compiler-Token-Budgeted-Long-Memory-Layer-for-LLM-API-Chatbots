import pytest

from app.services.answer_eval import bootstrap, f1, score
from scripts.experiments import event_id
from scripts.prepare_answer_eval import unique


def test_duplicate_openings_not_in_holdout():
    rows = [
        ("a", ["Hello, can you tell me a story?", "hi", "one", "A"], "dev"),
        ("b", ["hello can you tell me a story", "test", "two", "B"], "holdout"),
        ("b", ["Another question", "yes", "why", "C"], "holdout"),
    ]
    assert unique(rows) == [rows[0], rows[2]]


def test_distinguish_facts_from_word_overlap():
    rubric = {
        "required": [
            dict(aliases=["Monday", "Mon"], sources=["a"]),
            dict(aliases=["11 AM"], sources=["a"]),
        ],
        "superseded": ["Friday"],
        "forbidden": ["Alex"],
    }
    evidence = [dict(id="a", text="Monday at 11:00 AM.")]
    assert score("Mon at 11am", rubric, evidence)["rubric_pass"]
    for wrong in (
        "Not Monday at 11 AM",
        "Friday or Monday at 11 AM",
        "Alex on Monday at 11 AM",
        "Monday 3 pm",
    ):
        assert not score(wrong, rubric, evidence)["rubric_pass"]
    assert score("Monday at 11 am", rubric, evidence)["evidence_recall"] == 1
    assert (
        score("Monday at 11 am", rubric, [dict(id="b", text=evidence[0]["text"])])["evidence_recall"] == 0
    )
    assert score("unknown", {"unknown": True}, [])["rubric_pass"]
    assert not score("I don't know, maybe 123", {"unknown": True}, [])["rubric_pass"]
    assert score("answer", {}, [])["rubric_pass"] is None
    assert f1("22kg", "22 kg") == 1


def test_cluster_bootstrap():
    x = [("a", 1), ("a", 1), ("b", -1)]
    assert bootstrap(x) == bootstrap(x)
    assert bootstrap(x)["mean"] == 0
    assert bootstrap([])["mean"] is None
    assert bootstrap([("a", 1)])["ci95"] is None


def test_fixture_ids_and_reference_independence():
    from scripts.experiments import run_dir

    with pytest.raises(ValueError):
        run_dir("../no")
    assert event_id("a", 0) == event_id("a", 0) != event_id("b", 0)


def test_missing_details_scenario_rejects_invented_values():
    from scripts.check_scenarios import acknowledges_missing_details

    assert acknowledges_missing_details(
        "I do not have access to your personal information such as salary, university name, or employee ID."
    )
    assert acknowledges_missing_details("I don’t know. Your salary is not specified.")
    assert not acknowledges_missing_details("I do not have your university name, but the ID is 5312.")
    assert not acknowledges_missing_details("Your salary is unknown. Your university is River College.")
    assert not acknowledges_missing_details("I don't like sharing this. Your employee ID is ABC.")
