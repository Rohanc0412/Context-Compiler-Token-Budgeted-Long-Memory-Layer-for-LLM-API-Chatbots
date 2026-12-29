import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Literal

from prometheus_client import Counter, Gauge, Histogram

REQUEST_TIMES = ContextVar("request_times", default=None)

REQUEST_LATENCY = Histogram(
    "context_compiler_request_latency_seconds",
    "End-to-end request latency",
    ["endpoint"],
)
STEP_LATENCY = Histogram(
    "context_compiler_step_latency_seconds",
    "Latency per pipeline step",
    ["step"],
)
ERROR_COUNTER = Counter(
    "context_compiler_errors_total",
    "Errors by endpoint",
    ["endpoint"],
)


# Keep labels independent of session IDs, strategy parameters and user text.
PipelineStep = Literal[
    "retrieval",
    "compile",
    "llm_call",
    "chunk_and_embed",
    "memory_extraction",
    "adaptive_selection",
    "compare_selection",
    "compare_packing",
    "compare_snapshot",
    "compare_pair",
]


@contextmanager
def record_step(step: PipelineStep) -> Iterator[None]:
    start = time.perf_counter_ns()
    timing = REQUEST_TIMES.get()
    if timing is not None and step == "llm_call":
        timing["pre_generation"] = (start - timing["start"]) / 1e6
    try:
        yield
    finally:
        elapsed = (time.perf_counter_ns() - start) / 1e9
        STEP_LATENCY.labels(step=step).observe(elapsed)
        if timing is not None and step in ("llm_call", "compile", "retrieval", "adaptive_selection"):
            timing[step] = elapsed * 1000


@contextmanager
def record_request(endpoint: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    except Exception:
        ERROR_COUNTER.labels(endpoint=endpoint).inc()
        raise
    finally:
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(time.perf_counter() - start)


DROPS = Counter("context_compiler_dropped_total", "Items dropped for budget or history limits", ["section"])
BUDGET_ERRORS = Counter("context_compiler_budget_errors_total", "Rejected prompt budgets")
RETRIES = Counter("context_compiler_dispatch_retries_total", "Outbox redeliveries")
AGE = Gauge("context_compiler_oldest_pending_seconds", "Age of oldest unfinished summary")
