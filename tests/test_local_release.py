import pytest

from scripts.doctor import check
from scripts.local_instance import instance
from scripts.report_load import summarize


def test_no_live_db(tmp_path):
    with pytest.raises(ValueError):
        with instance(tmp_path):
            pass


def test_doctor_missing_package(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.doctor.find_spec", lambda name: name != "llama_cpp")
    with pytest.raises(ValueError, match="^Missing packages llama_cpp$"):
        check(0, tmp_path / "missing", tmp_path)


def test_doctor_bad_asset(tmp_path, monkeypatch):
    # Exercise the real file checks even when optional chat packages aren't installed.
    monkeypatch.setattr("scripts.doctor.find_spec", lambda name: True)
    path = tmp_path / "missing"
    with pytest.raises(ValueError, match="Local Qwen model missing"):
        check(0, path, tmp_path)
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Model or tokenizer checksum differs"):
        check(0, path, tmp_path)


def test_load_denominators():
    good = dict(mode="model", status="ok", elapsed_ms=30)
    r = summarize(
        dict(
            rows=[good] * 98 + [dict(status="503", retry=True), dict(status="ok", mode="profile")],
            seconds=60,
        )
    )
    assert r["attempts"] == 100 and r["completed"] == 99 and r["model_calls"] == 98
    assert r["times"]["elapsed_ms"]["p95"] is None and not r["qualified"]
    assert summarize(dict(rows=[good] * 100, seconds=30))["qualified"]
