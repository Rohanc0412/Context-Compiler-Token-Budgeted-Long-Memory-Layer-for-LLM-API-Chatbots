"""Run from the repository root with python -m scripts.benchmark."""

import json
import os

os.environ.update(
    DATABASE_URL="sqlite:///:memory:",
    ENABLE_OPENAI_CLIENT="false",
    MAX_OUTPUT_TOKENS="512",
    CONTEXT_WINDOW="4096",
)

from app.services.eval_harness import EvalHarness

if __name__ == "__main__":
    harness = EvalHarness()
    print(
        json.dumps(
            [{"turns": n, "cases": harness.benchmark(turns=n)} for n in (20, 100, 1000)],
            indent=2,
            sort_keys=True,
        )
    )
