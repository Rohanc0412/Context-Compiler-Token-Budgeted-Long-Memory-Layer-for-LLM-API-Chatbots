import pytest

from scripts.study_files import destination, publish


def test_freeze(tmp_path):
    publish(tmp_path, {"x.json": {"n": 1}})
    publish(tmp_path, {"x.json": {"n": 1}})
    with pytest.raises(FileExistsError):
        publish(tmp_path, {"y.txt": "new", "x.json": {"n": 2}})
    assert not (tmp_path / "y.txt").exists()
    with pytest.raises(ValueError):
        destination("old", "docs")
    with pytest.raises(ValueError):
        destination("../v1")
