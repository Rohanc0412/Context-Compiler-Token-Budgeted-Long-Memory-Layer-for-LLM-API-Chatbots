"""Offline benchmark. The Node option uses a local vocabulary with no downloads."""

import argparse
import json
import os
import subprocess
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path


@contextmanager
def tokenizer(backend):
    if backend == "python":
        from app.services.compiler import ExactTokenCounter

        yield ExactTokenCounter()
        return
    if backend != "node":
        raise ValueError("Unsupported tokenizer")
    with subprocess.Popen(
        ["node", str(Path(__file__).with_name("token_counter.cjs"))],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    ) as proc:

        class Counter:
            unit = "cl100k_base"

            @lru_cache(maxsize=2048)
            def count(self, text):
                proc.stdin.write(json.dumps(text) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("Tokenizer failed. Check js-tiktoken installation.")
                return int(line)

        try:
            yield Counter()
        finally:
            proc.stdin.close()


def offline():
    os.environ.update(
        DATABASE_URL="sqlite:///:memory:",
        ENABLE_OPENAI_CLIENT="false",
        LOCAL_EMBEDDING_PATH="",
        LOCAL_CHAT_PATH="",
        SEARCH_METHOD="fusion",
        CONTEXT_WINDOW="4096",
        MAX_OUTPUT_TOKENS="512",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=["python", "node"], default="python")
    parser.add_argument("--output", type=Path, default=Path("paired.jsonl"))
    args = parser.parse_args()
    offline()
    from app.services.paired_eval import run

    with tokenizer(args.encoder) as counter, args.output.open("w", encoding="utf8") as out:
        for index, row in enumerate(run(counter), 1):
            out.write(json.dumps(row, sort_keys=True) + "\n")
            if index % 432 == 0:
                out.flush()
                print(index, flush=True)


if __name__ == "__main__":
    main()
