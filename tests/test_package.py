import pytest

from scripts.check_release import validate


def test_block_private_export():
    for value in [b'"query": "private"', b'"session_id": "s"', b"sk-" + b"x" * 40]:
        with pytest.raises(ValueError):
            validate("docs/studies/a.json", value)
    validate("docs/studies/a.json", b'{"completed":30}')
