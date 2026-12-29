"""Crash, restart, retry, erase and restore using only an isolated local SQLite database."""

import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from scripts.local_instance import instance
from scripts.study_files import destination, publish


def run(folder):
    timings = []
    scope = dict(user_id="local", session_id="persist")
    headers = {"Idempotency-Key": "exactly-once"}
    payload = dict(scope, message="Explain why rain falls in five paragraphs.", max_output_tokens=80)

    def post(client):
        return client.post("/chat", json=payload, headers=headers)

    with instance(folder) as (client, child, cold):
        timings.append(cold)
        assert client.get("/live").is_success and client.get("/ready").is_success
        with ThreadPoolExecutor(1) as pool:
            call = pool.submit(post, client)
            for _ in range(100):
                if client.get("/ui/capacity").json()["active"]:
                    break
                time.sleep(0.02)
            else:
                raise AssertionError("Did not observe an active request")
            time.sleep(0.15)
            child.terminate()
            try:
                call.result()
            except httpx.TransportError:
                pass
            else:
                raise AssertionError("Expected interrupted HTTP call")
    with instance(folder) as (client, _, cold):
        timings.append(cold)
        first = post(client)
        first.raise_for_status()
        assert post(client).json() == first.json()
        assert len(client.get("/ui/sessions/persist", params=scope).json()) == 2
        client.post("/v2/memory/delete", json=scope).raise_for_status()
        client.post(
            "/events", json=dict(scope, session_id="retained", role="user", text="Keep Cedarwood")
        ).raise_for_status()
    with (
        closing(sqlite3.connect(folder / "test.sqlite3")) as src,
        closing(sqlite3.connect(folder / "copy.sqlite3")) as dst,
    ):
        src.backup(dst)
        assert dst.execute("pragma integrity_check").fetchone() == ("ok",)
        for (table,) in src.execute("select name from sqlite_master where type='table'"):
            sql = 'SELECT COUNT(*) FROM "' + table.replace('"', '""') + '"'
            assert src.execute(sql).fetchone() == dst.execute(sql).fetchone()
    with instance(folder, name="copy") as (client, _, cold):
        timings.append(cold)
        assert [s["id"] for s in client.get("/ui/sessions", params=scope).json()] == ["retained"]
        assert [s["text"] for s in client.get("/ui/sessions/retained", params=scope).json()] == [
            "Keep Cedarwood"
        ]
    return dict(cold_ms=timings, crash_retry=True, duplicate_writes=0, post_delete_restore=True)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / ".isolated").touch()
        result = run(folder)
        print(result)
        publish(destination("local-recovery-" + str(int(time.time()))), {"recovery.json": result})
