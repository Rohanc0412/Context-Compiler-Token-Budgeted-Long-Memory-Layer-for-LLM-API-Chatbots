"""Score synthetic prompts with a single free OpenRouter model. No imports from the serving app."""

import argparse
import hashlib
import json
import math
import os
import time
from decimal import Decimal
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv

MODEL = "google/gemma-4-31b-it:free"
ALTERNATE = "google/gemma-4-26b-a4b-it:free"
BASE = "https://openrouter.ai/api/v1"
ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "docs" / "pilot-prompts.json"
OUTPUT = ROOT / "pilot-results.jsonl"


def fingerprint(item, model=MODEL):
    return hashlib.sha256(json.dumps([model, item], sort_keys=True).encode()).hexdigest()


def verify_free(client, model=MODEL):
    response = client.get(BASE + "/models")
    response.raise_for_status()
    item = next((m for m in response.json()["data"] if m["id"] == model), None)
    if item is None or not model.endswith(":free"):
        raise RuntimeError("Pinned free model unavailable. No fallback.")
    prices = item["pricing"]
    for name in ("prompt", "completion", "request", "internal_reasoning"):
        default = "1" if name in ("prompt", "completion") else "0"
        if Decimal(str(prices.get(name, default))) != 0:
            raise RuntimeError("Model pricing could not be verified as free.")


def request_answer(client, key, item, model=MODEL):
    response = client.post(
        BASE + "/chat/completions",
        headers={"Authorization": "Bearer " + key},
        json={
            "model": model,
            "temperature": 0,
            "max_tokens": 128,
            "provider": {
                "allow_fallbacks": False,
                "max_price": {"prompt": 0, "completion": 0, "request": 0},
            },
            "messages": [{"role": "user", "content": item["prompt"]}],
        },
    )
    response.raise_for_status()
    result = response.json()
    if result.get("model") not in (model, model.removesuffix(":free")):
        raise RuntimeError("Unexpected response model")
    usage = result.get("usage") or {}
    if Decimal(str(usage.get("cost", 0))) != 0:
        raise RuntimeError("Unexpected usage cost. Stopping.")
    choice = result["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise RuntimeError("Incomplete model response. Resume later.")
    text = choice["message"]["content"]
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("No generated answer. Resume later.")
    answer = text.strip()
    return dict(
        id=fingerprint(item, model),
        model=model,
        case=item["case"],
        method=item["method"],
        answer=answer,
        answerable=item["expected"] is not None,
        correct=answer.casefold() == (item["expected"] or "UNKNOWN").casefold(),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        provider=result.get("provider"),
    )


def score(items, results, model=MODEL):
    methods = sorted({item["method"] for item in items})
    complete = {
        row["case"]
        for row in items
        if all(fingerprint(other, model) in results for other in items if other["case"] == row["case"])
    }
    table = {}
    for method in methods:
        rows = [
            results[fingerprint(i, model)] for i in items if i["case"] in complete and i["method"] == method
        ]
        table[method] = {}
        for label, flag in [("answer_accuracy", True), ("unknown_abstention", False)]:
            subset = [r for r in rows if r["answerable"] == flag]
            table[method][label] = {"correct": sum(r["correct"] for r in subset), "total": len(subset)}
    return {"model": model, "completed_pairs": len(complete), "methods": table}


def daily_remaining(client, key):
    response = client.get(BASE + "/key", headers={"Authorization": "Bearer " + key})
    response.raise_for_status()
    counter = response.json().get("data", {}).get("free_model_daily_requests") or {}
    remaining = counter.get("remaining")
    if isinstance(remaining, int):
        print(f"Free requests remaining today (UTC): {remaining}", flush=True)
        if remaining <= 0:
            raise RuntimeError("Daily free quota exhausted. Resume after 00:00 UTC.")
        return remaining
    return None


def retry_delay(response, attempt):
    value = response.headers.get("Retry-After", "").strip()
    if value.isdigit():
        return max(5, int(value))
    if value:
        try:
            return max(5, math.ceil(parsedate_to_datetime(value).timestamp() - time.time()))
        except (TypeError, ValueError, OverflowError):
            pass
    return (15, 30, 60, 120)[min(attempt, 3)]


def run(items, client, key, path, limit=48, pause=time.sleep):
    if len(items) != 48 or not 1 <= limit <= 48:
        raise ValueError("Expected 48 fixed prompts and an invocation limit of 1 to 48.")
    results = {}
    if path.exists():
        results = {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf8").splitlines())}
    models = {r["model"] for r in results.values()}
    if len(models) > 1 or not models.issubset({MODEL, ALTERNATE}):
        raise RuntimeError("Saved responses use incompatible models. No requests sent.")
    model = next(iter(models), MODEL)
    todo = [i for i in items if fingerprint(i, model) not in results][:limit]
    if not todo:
        return score(items, results, model)
    remaining = daily_remaining(client, key)
    verify_free(client, model)
    print(f"Using {model}. Pending prompts: {len(todo)}", flush=True)
    for n, item in enumerate(todo):
        if n:
            pause(5)
        for attempt in range(5):
            if remaining == 0:
                raise RuntimeError("Daily free quota exhausted. Resume after 00:00 UTC.")
            try:
                row = request_answer(client, key, item, model)
                if remaining is not None:
                    remaining -= 1
                break
            except httpx.HTTPStatusError as exc:
                response = exc.response
                if response.status_code != 429:
                    raise
                # Classify in memory only. Never print raw provider data or credentials.
                detail = response.text.lower()
                if any(
                    tag in detail
                    for tag in ("free-models-per-day", "daily limit", "per day", "daily quota")
                ):
                    raise RuntimeError("Daily free quota exhausted. Resume after 00:00 UTC.") from None
                remaining = daily_remaining(client, key)
                upstream = "upstream" in detail or "provider returned error" in detail
                label = "Provider busy" if upstream else "OpenRouter throttled the request"
                wait = retry_delay(response, attempt)
                if attempt == 4 or wait > 180:
                    raise RuntimeError(
                        f"{label}. Retry in at least {wait} seconds. Saved rows are safe."
                    ) from None
                if upstream and attempt == 1 and not results and model == MODEL:
                    verify_free(client, ALTERNATE)
                    model = ALTERNATE
                    print(f"No responses recorded. Switching the entire pilot to {model}.", flush=True)
                print(f"{label} (429). Retrying in {wait} seconds.", flush=True)
                pause(wait)
        with path.open("a", encoding="utf8") as out:
            out.write(json.dumps(row) + "\n")
        results[row["id"]] = row
        print(f"Recorded {n + 1} of {len(todo)} pending prompts.", flush=True)
    return score(items, results, model)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=48)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("Set OPENROUTER_API_KEY in the ignored project .env file first.")
    items = json.loads(FIXTURES.read_text(encoding="utf8"))
    try:
        with httpx.Client(timeout=90, follow_redirects=False) as client:
            print(json.dumps(run(items, client, key, OUTPUT, args.limit), indent=2))
    except RuntimeError as err:
        raise SystemExit(str(err)) from None
    except httpx.HTTPStatusError as err:
        stage = err.request.url.path.rsplit("/", 1)[-1]
        if err.response.status_code == 429:
            raise SystemExit(
                f"OpenRouter throttled {stage}. Retry in {retry_delay(err.response, 0)} seconds."
            ) from None
        raise SystemExit(
            f"OpenRouter HTTP {err.response.status_code}. Saved responses retained. Resume later."
        ) from None
    except httpx.RequestError:
        raise SystemExit("Network unavailable. Saved responses retained. Resume later.") from None


if __name__ == "__main__":
    main()
