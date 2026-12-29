"""Loopback-only test process with explicit lifetime, model readiness and a private database."""

import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx


@contextmanager
def instance(folder, policy="current", name="test"):
    folder = Path(folder).resolve()
    path = folder / (name + ".sqlite3")
    if not (folder / ".isolated").is_file() or path.parent != folder or path.is_symlink():
        raise ValueError("Use an isolated test directory")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    root = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ,
        LOCAL_CONTEXT_POLICY=policy,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OPENAI_API_KEY="",
        CC_ENCODER_PATH="",
    )
    url = f"http://127.0.0.1:{port}"
    start = time.perf_counter()
    # Do not serve a request until the launched process has proved it owns this socket.
    import secrets

    launch_id = secrets.token_hex(20)
    env["CC_TEST_INSTANCE"] = launch_id
    with (folder / "server.log").open("ab") as log:
        child = subprocess.Popen(
            [sys.executable, "-m", "scripts.chat", "--port", str(port), "--database", str(path)],
            env=env,
            cwd=root,
            stdout=log,
            stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            with httpx.Client(base_url=url, trust_env=False, timeout=190) as client:
                while time.perf_counter() - start < 60:
                    if child.poll() is not None:
                        raise RuntimeError("Local server exited before startup")
                    try:
                        ready = client.get("/ui/ready", timeout=2)
                        if ready.status_code == 200 and ready.headers.get("x-instance") == launch_id:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.15)
                else:
                    raise TimeoutError("Local model not ready")
                yield client, child, (time.perf_counter() - start) * 1000
        finally:
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)

    # The venv launcher can exit slightly before the Windows interpreter.
    # Wait for its listening socket to disappear before cleaning up the test directory.
    if os.name == "nt":
        for _ in range(100):
            with socket.socket() as probe:
                probe.settimeout(0.2)
                if probe.connect_ex(("127.0.0.1", port)) != 0:
                    time.sleep(0.5)
                    break
            time.sleep(0.1)
        else:
            raise TimeoutError("Test server still listening after child exit")
