"""Local chat launcher. Binds only to loopback, ignores remote provider configuration."""

import argparse
import os
from pathlib import Path

from scripts.local_assets import CACHE, MODEL


def configure(path):
    os.environ.update(
        ENVIRONMENT="local",
        API_KEYS="{}",
        OPERATOR_IDS="[]",
        DATABASE_URL="sqlite:///" + Path(path).resolve().as_posix(),
        ENABLE_OPENAI_CLIENT="false",
        OPENAI_API_KEY="",
        LOCAL_CHAT_PATH=str(MODEL),
        ASYNC_SUMMARIES="false",
        USE_LLM_SUMMARY="false",
        ENABLE_SEMANTIC_CACHE="false",
        LOCAL_EMBEDDING_PATH="",
        LLM_MEMORY_EXTRACTOR_ENABLED="false",
        SPACY_MATCHER_ENABLED="false",
        MEMORY_GATE_PRETRAINED_ENABLED="false",
        MEMORY_EXTRACTION_ENABLED="true",
        MEMORY_EXTRACT_ROLES="user",
        INPUT_TOKEN_BUDGET="1024",
        CONTEXT_WINDOW="4096",
        MAX_OUTPUT_TOKENS="384",
        SEARCH_METHOD="lexical",
        RETRIEVAL_TOP_K="6",
        SUMMARY_INTERVAL="10",
    )


def create(path):
    if not MODEL.exists():
        raise SystemExit("Run python -m scripts.local_assets model first.")
    configure(path)
    from fastapi.staticfiles import StaticFiles
    from starlette.middleware.trustedhost import TrustedHostMiddleware

    from app.api.workspace import WEB, router
    from app.db.session import Base, engine
    from app.main import app

    if (
        engine.url.get_backend_name() != "sqlite"
        or Path(engine.url.database).resolve() != Path(path).resolve()
    ):
        raise RuntimeError("Start the chat launcher in a fresh process")
    Base.metadata.create_all(engine)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.include_router(router)
    app.mount("/assets", StaticFiles(directory=WEB), name="assets")
    return app


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--database", type=Path, default=CACHE / "chat.sqlite3")
    parser.add_argument("--open", action="store_true", help="Open local chat in the default browser")
    args = parser.parse_args()
    local_app = create(args.database)
    server = uvicorn.Server(uvicorn.Config(local_app, host="127.0.0.1", port=args.port, access_log=False))
    if args.open:
        import time
        import webbrowser
        from threading import Thread

        def open_tab():
            while not server.started and not server.should_exit:
                time.sleep(0.15)
            if server.started:
                webbrowser.open(f"http://127.0.0.1:{args.port}/")

        Thread(target=open_tab, daemon=True).start()
    server.run()
