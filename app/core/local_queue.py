"""One active local model request. Queue time counts toward the same deadline."""

import asyncio
from contextvars import ContextVar
from time import monotonic, perf_counter_ns

from prometheus_client import Counter, Gauge, Histogram
from starlette.responses import JSONResponse

from app.core.telemetry import REQUEST_TIMES

_deadline = ContextVar("local_deadline", default=None)
WAITING = Gauge("cc_local_waiting", "Pending local CPU requests")
WAIT = Histogram("cc_local_queue_seconds", "Time waiting to run on the local CPU")
RESULT = Counter("cc_local_requests_total", "Local CPU outcomes", ["outcome"])


def remaining():
    deadline = _deadline.get()
    return float("inf") if deadline is None else deadline - monotonic()


def check_deadline():
    if remaining() <= 0:
        raise TimeoutError("Local inference deadline reached")


class LocalQueue:
    def __init__(self, capacity=4, timeout=180):
        self.capacity = capacity
        self.timeout = timeout
        self.active = 0
        self.peak = 0
        self.lock = asyncio.Lock()

    async def serve(self, app, scope, receive, send, body):
        async def reject(code, kind, message):
            RESULT.labels(kind).inc()
            await JSONResponse({"detail": message}, status_code=code, headers={"Retry-After": "2"})(
                scope, receive, send
            )

        if self.active >= self.capacity + 1:
            return await reject(503, "busy", "Local model busy. Please retry in a moment.")
        started = monotonic()
        deadline = _deadline.set(started + self.timeout)
        depth = self.active
        self.active += 1
        self.peak = max(self.peak, self.active - 1)
        WAITING.inc()
        acquired = False
        disconnect = asyncio.create_task(receive())
        try:
            # Keep a single watcher after the request body is consumed by Admission.
            while not acquired:
                if disconnect.done():
                    RESULT.labels("cancelled").inc()
                    return
                if remaining() <= 0:
                    return await reject(504, "expired", "Deadline expired in the local queue.")
                try:
                    await asyncio.wait_for(self.lock.acquire(), min(0.25, remaining()))
                    acquired = True
                except asyncio.TimeoutError:
                    continue
            WAITING.dec()
            wait = monotonic() - started
            WAIT.observe(wait)
            if disconnect.done():
                RESULT.labels("cancelled").inc()
                return
            sent = False

            async def replay():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": body, "more_body": False}
                if disconnect.done():
                    return {"type": "http.disconnect"}
                return await asyncio.shield(disconnect)

            async def respond(message):
                if message["type"] == "http.response.start":
                    message.setdefault("headers", []).append((b"x-queue-ms", f"{wait * 1000:.3f}".encode()))
                    message["headers"].append((b"x-queue-depth", str(depth).encode()))
                    for key, value in timing.items():
                        if key != "start":
                            message["headers"].append(
                                (("x-" + key.replace("_", "-") + "-ms").encode(), f"{value:.3f}".encode())
                            )
                    code = message["status"]
                    RESULT.labels(
                        "cancelled"
                        if code == 499
                        else "expired"
                        if code == 504
                        else "ok"
                        if code < 400
                        else "error"
                    ).inc()
                await send(message)

            timing = {"start": perf_counter_ns()}
            handle = REQUEST_TIMES.set(timing)
            try:
                await app(scope, replay, respond)
            finally:
                REQUEST_TIMES.reset(handle)
        finally:
            disconnect.cancel()
            if acquired:
                self.lock.release()
            else:
                WAITING.dec()
            self.active -= 1
            _deadline.reset(deadline)
