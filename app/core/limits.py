"""Per-process admission control. Read at most the configured body size."""

from collections import OrderedDict
from time import monotonic
from uuid import uuid4

from starlette.responses import JSONResponse


class Admission:
    def __init__(self, app, settings):
        self.app = app
        self.settings = settings
        self.requests = OrderedDict()
        self.inflight = 0
        self.local = None
        if getattr(settings, "local_chat_path", None):
            from app.core.local_queue import LocalQueue

            self.local = LocalQueue()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request_id = uuid4().hex

        async def respond(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).append((b"x-request-id", request_id.encode()))
            await send(message)

        async def reject(code, reason):
            await JSONResponse({"detail": reason, "request_id": request_id}, status_code=code)(
                scope, receive, respond
            )

        cfg = self.settings
        if self.inflight >= cfg.max_inflight:
            return await reject(503, "Busy")
        if cfg.api_keys or cfg.environment != "local":
            address = (scope.get("client") or ("unknown",))[0]
            now = monotonic()
            start, count = self.requests.pop(address, (now, 0))
            if now - start >= 60:
                start, count = now, 0
            self.requests[address] = start, count + 1
            if len(self.requests) > 4096:
                self.requests.popitem(last=False)
            if count >= cfg.requests_per_minute:
                return await reject(429, "Rate limit")
        self.inflight += 1
        try:
            body = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                if len(body) + len(message.get("body", b"")) > cfg.max_request_bytes:
                    return await reject(413, "Request too large")
                body.extend(message.get("body", b""))
                if not message.get("more_body"):
                    break
            if self.local and scope["path"] in ("/chat", "/ui/compare") and scope["method"] == "POST":
                return await self.local.serve(self.app, scope, receive, respond, bytes(body))
            sent = False

            async def replay():
                nonlocal sent
                if sent:
                    return await receive()
                sent = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}

            await self.app(scope, replay, respond)
        finally:
            self.inflight -= 1
