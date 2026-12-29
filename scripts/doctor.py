"""Local checks without contacting providers, reading a live database, or installing packages."""

import argparse
import hashlib
import os
import shutil
import socket
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path

from scripts.local_assets import CACHE, MODEL

MODEL_SHA = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"


def check(port=8765, model=MODEL, folder=CACHE):
    if sys.version_info < (3, 11):
        raise ValueError("Use Python 3.11 or later")
    missing = [
        k for k in ("llama_cpp", "fastapi", "uvicorn", "sqlalchemy", "numpy", "httpx") if not find_spec(k)
    ]
    if missing:
        raise ValueError("Missing packages " + ", ".join(missing))
    if not model.is_file():
        raise ValueError("Local Qwen model missing")
    with model.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_SHA:
            raise ValueError("Model or tokenizer checksum differs")
    directory = Path(folder)
    directory.mkdir(exist_ok=True, parents=True)
    if (directory / "chat.sqlite3").is_dir():
        raise ValueError("Invalid database path")
    if shutil.disk_usage(directory).free < 128 * 1024**2:
        raise ValueError("Insufficient scratch space")
    with tempfile.TemporaryDirectory(dir=directory) as t:
        from scripts.chat import configure

        configure(Path(t) / "check.sqlite3")
        if os.environ.get("OPENAI_API_KEY") or os.environ.get("ENABLE_OPENAI_CLIENT") != "false":
            raise ValueError("Local mode required")
        (Path(t) / "probe").write_bytes(b"ok")
    with socket.socket() as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind(("127.0.0.1", port))
    print(
        "Offline preflight passed. Qwen GGUF and tokenizer verified. SQLite directory writable. Port available.",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true", required=True)
    p.add_argument("--port", type=int, default=8765)
    try:
        check(p.parse_args().port)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
