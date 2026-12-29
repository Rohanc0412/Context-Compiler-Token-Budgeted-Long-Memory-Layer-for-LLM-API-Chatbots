"""Serve one local reviewer assignment. No cloud services or chat database."""

import argparse
import random
import secrets
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field, StrictBool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from scripts.experiments import read, run_dir, save

WEB = Path(__file__).parent / "review"


class Grade(BaseModel):
    correct: StrictBool
    unsupported: StrictBool
    stale: StrictBool
    abstains: StrictBool


class Rating(BaseModel):
    case: int = Field(ge=0)
    answerability: Literal["answerable", "missing", "ambiguous"]
    facts: str = Field(min_length=1, max_length=2000)
    choice: Literal["A", "B", "tie", "unjudgeable"]
    confidence: Literal["low", "medium", "high"]
    reason: str = Field(min_length=1, max_length=2000)
    A: Grade
    B: Grade


def assignment(keys, slot):
    order = keys[:]
    random.Random(2718).shuffle(order)
    return order[: (len(keys) + 3) // 4] if slot == "second" else order


def votes(root, key):
    return [read(f) for f in sorted((root / "reviews" / key).glob("*.json"))]


def create(root, slot, reviewer, token):
    if slot not in ("primary", "second", "author") or not reviewer.isalnum() or len(reviewer) > 32:
        raise ValueError("Use an alphanumeric reviewer alias")
    keys = assignment(read(root / "answers-manifest.json")["keys"], slot)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @app.middleware("http")
    async def private(request: Request, call_next):
        if request.url.path == "/sheet" and request.headers.get("x-session") != token:
            return Response(status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    @app.get("/")
    def index():
        return HTMLResponse((WEB / "index.html").read_text(encoding="utf8"))

    @app.get("/review.js")
    def js():
        return Response((WEB / "review.js").read_bytes(), media_type="application/javascript")

    def current():
        for i, key in enumerate(keys):
            if not (root / "reviews" / key / f"{slot}.json").exists():
                return i
        return len(keys)

    @app.get("/sheet")
    def sheet():
        i = current()
        if i == len(keys):
            return dict(done=True, total=i)
        data = read(root / "blind" / (keys[i] + ".json"))
        return dict(case=i, total=len(keys), **{k: data[k] for k in ("history", "query", "A", "B")})

    @app.post("/sheet")
    def record(rating: Rating):
        i = rating.case
        if i != current() or i >= len(keys):
            raise HTTPException(409, "Outdated or completed assignment")
        if not rating.reason.strip() or not rating.facts.strip():
            raise HTTPException(422, "Add evidence and a reason")
        for g in (rating.A, rating.B):
            if g.correct and (g.stale or g.unsupported):
                raise HTTPException(422, "Unsupported or stale replies cannot pass")
        key = keys[i]
        folder = root / "reviews" / key
        folder.mkdir(parents=True, exist_ok=True)
        lock = folder / ".saving"
        try:
            lock.mkdir()
        except FileExistsError:
            raise HTTPException(409, "Concurrent submission") from None
        try:
            prior = votes(root, key) + read(root / "blind" / (key + ".json")).get("reviewers", [])
            if any(v["reviewer"].casefold() == reviewer.casefold() or v.get("slot") == slot for v in prior):
                raise HTTPException(409, "Duplicate reviewer or assignment")
            save(folder / f"{slot}.json", dict(rating.dict(), reviewer=reviewer, slot=slot))
        finally:
            lock.rmdir()
        return {"saved": True}

    return app


if __name__ == "__main__":
    import uvicorn

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--loopback", action="store_true", required=True)
    p.add_argument("--slot", choices=["primary", "second", "author"], default="author")
    p.add_argument("--reviewer", required=True)
    p.add_argument("--port", type=int, default=8776)
    args = p.parse_args()
    token = secrets.token_hex(24)
    app = create(run_dir(args.run_id), args.slot, args.reviewer, token)
    print(f"Review privately at http://127.0.0.1:{args.port}/#{token}")
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)
