import uvicorn
from fastapi import FastAPI

from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import setup_logging


def create_app() -> FastAPI:
    setup_logging()
    settings = get_settings()
    app = FastAPI(title=settings.app_name)
    if not settings.api_keys and settings.environment != "local":
        raise RuntimeError("Configure API_KEYS outside local development")
    if len(set(settings.api_keys.values())) != len(settings.api_keys) or any(
        not user.strip() or not key.isascii() or len(key.strip()) < 32
        for user, key in settings.api_keys.items()
    ):
        raise RuntimeError("Set distinct ASCII API keys with at least 32 characters")
    app.include_router(router)
    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
