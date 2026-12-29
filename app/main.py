from contextlib import asynccontextmanager
from threading import Event, Thread

import uvicorn
from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.api.routes import router
from app.core.config import get_settings
from app.core.limits import Admission
from app.core.logging import setup_logging
from app.db.session import get_db
from app.services.outbox import poll


def create_app() -> FastAPI:
    setup_logging()
    settings = get_settings()
    if settings.search_method not in {"lexical", "fusion", "diverse", "exact", "approximate"}:
        raise RuntimeError("Unknown search method")
    if settings.search_method in {"exact", "approximate"} and not (
        settings.database_url.startswith("postgresql")
        and (settings.local_embedding_path or settings.enable_openai_client)
    ):
        raise RuntimeError("Dense search requires PostgreSQL and a configured encoder")

    @asynccontextmanager
    async def lifespan(app):
        stop = Event()
        worker = None
        if settings.async_summaries or settings.use_llm_summary:
            worker = Thread(target=poll, args=(stop,), daemon=True)
            worker.start()
        try:
            yield
        finally:
            stop.set()
            if worker:
                worker.join(timeout=3)

    app = FastAPI(title=settings.app_name, lifespan=lifespan, version="2.0")
    app.add_middleware(Admission, settings=settings)
    if set(settings.operator_ids) - set(settings.api_keys):
        raise RuntimeError("Operators must be configured principals")

    @app.get("/live")
    def live():
        return {"status": "live"}

    @app.get("/ready")
    def ready(db=Depends(get_db)):
        try:
            db.execute(text("SELECT epoch FROM user_configs LIMIT 1"))
            if settings.async_summaries:
                from redis import Redis

                with Redis.from_url(
                    settings.worker_broker, socket_connect_timeout=2, socket_timeout=2
                ) as client:
                    client.ping()
            return {"status": "ready"}
        except Exception:
            return JSONResponse({"status": "unavailable"}, status_code=503)

    if not settings.api_keys and settings.environment != "local":
        raise RuntimeError("Configure API_KEYS outside local development")
    if len(set(settings.api_keys.values())) != len(settings.api_keys) or any(
        not user.strip() or not key.isascii() or len(key.strip()) < 32
        for user, key in settings.api_keys.items()
    ):
        raise RuntimeError("Set distinct ASCII API keys with at least 32 characters")

    @app.exception_handler(TimeoutError)
    async def timeout(request, exc):
        return JSONResponse({"detail": "Provider timed out"}, status_code=504)

    app.include_router(router)
    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
