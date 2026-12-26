# Context Compiler

A FastAPI memory layer that chooses what to send to a chatbot when the conversation no longer fits. Inspect which facts were included, which sources were dropped, and how much of the input budget each section consumed.

## Try the Context Inspector

Open [the interactive report](docs/inspector.html) locally. It contains synthetic data, works without a key and compares two measured prompts side by side. The selectors cover 36 examples at 100 turns, three input limits and three alternatives to recent history.

1. Select a recent location. At 256 tokens the recent transcript can retain it. Change to an early location and inspect the retrieved chunk.
2. Compare direct and paraphrased questions. A rule-based extractor can miss ordinary statements, and keyword retrieval can miss questions with little overlap.
3. Select a correction. Look for the stale-value warning. Both the new and old code may appear in a prompt.
4. Select an unknown question. Its answer cannot be recovered from the history. The separate live test checks whether the model abstains.

## Balanced evaluation

The primary experiment uses 144 synthetic scenarios. Each has three history lengths (20, 100, 1,000 turns), three cl100k_base text budgets (128, 256, 512) and four strategies. Across 5,184 compilations there were no rejected requests or measured text budget violations. Repeated lengths and budgets are paired conditions, not independent examples.

The 120 answerable scenarios include 40 cases per position. A hit requires both the correct source ID and the expected identifier in the prompt. Each strategy has 1,080 answerable comparisons plus 216 unknown controls excluded from the retention denominator.

| Strategy | Hits | Evidence retained | Retained without previous value |
| :--- | ---: | ---: | ---: |
| Recent history | 292 | 27.0% | 23.0% |
| Recent + structured facts | 764 | 70.7% | 66.7% |
| Recent + keyword search | 962 | 89.1% | 80.4% |
| Recent + both | 998 | 92.4% | 83.7% |

Recent history retains 81.1% of recent facts across budgets. It cannot reach early or middle facts outside its last ten messages. The combined method retained all direct-query evidence but only 84.8% on paraphrases. Keyword search and the combined strategy each included stale codes in 94 of 216 correction comparisons. The extra filter in the last column excludes those ambiguous hits.

[Grouped counts](docs/paired-results.json) | [Raw trials](docs/paired-rows.jsonl.gz) | [Experiment design](docs/evaluation.md)

These results measure compiled text in a controlled SQLite experiment. They do not establish generated-answer quality, service latency, vector-search performance or cost savings. The older five-case experiment remains a fast regression check.

## Optional answer scoring

Run python -m scripts.live_pilot with OPENROUTER_API_KEY configured locally, or use Run-FreePilot.ps1 from Windows PowerShell with uv installed. Only the synthetic pilot is sent. The script pins google/gemma-4-31b-it:free, checks pricing and disables paid fallback. It collects up to 48 answers with five seconds between prompts and retries temporary throttling. Daily exhaustion stops the run. Before the first saved response only, repeated upstream throttling can switch the entire comparison to the verified free Gemma 4 26B variant. All subsequent requests and restarts stay on the same model. Review [the protocol](docs/evaluation.md) before use. No live results are included.

## Architecture

The chat route reads prior state, compiles the current message once, calls a provider, stores the turn and schedules a summary when due. The compile route records a trace without creating chat events. The services live under app/services.

* **Search** uses keyword matching on SQLite. PostgreSQL uses full-text search and optionally pgvector cosine search with real embeddings. Reciprocal rank fusion combines bounded result lists and deduplicates normalized text. Mock random vectors are excluded from ranking. If there are no hits, the newest chunks provide a fallback. Active structured memories are session-scoped.
* **Memory** uses rules by default. Explicit user statements can produce constraints, preferences, tasks and decisions. Repetitions add source references. A narrow rule handles explicit reversals. Optional spaCy and sentence-transformer features require the separate ML dependency set. No trained classifier is bundled.
* **Budgeting** counts the rendered sections including headings. The mock path counts words. The OpenAI path uses cl100k_base and reserves 16 additional units for framing, an estimate pending provider validation. The compiler reserves output capacity and drops older transcript items, low-ranked chunks, the summary and then optional preferences. If mandatory sections still exceed the limit, it returns HTTP 422.
* **Summaries** run after each configured number of user turns, on a low-to-high utilization transition or by request. Synchronous mode is the default. ASYNC_SUMMARIES enables experimental Dramatiq dispatch through Redis. Chunk writes remain synchronous.
* **Caching** is an opt-in, bounded in-process exact response cache. The legacy ENABLE_SEMANTIC_CACHE flag controls it. Keys include user, session, model, complete rendered input and output limit.

## Run locally

Use Python 3.11 and a fresh virtual environment. In the project root, install dependencies, run the offline tests and regenerate the sample.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m scripts.benchmark > evidence.json
python -m scripts.plot_eval evidence.json
python -m scripts.paired
python -m scripts.build_report
python -m scripts.inspect_context
```

On Windows PowerShell 5, pipe benchmark output to Set-Content -Encoding utf8 evidence.json to avoid UTF-16 redirection. The Python tokenizer may download its vocabulary on first use. The inspector generator rewrites docs/inspector.html from the checked-in template and synthetic fixtures.

For a local API, copy .env.example to .env if one does not exist. Leave OpenAI and optional models disabled. Run these commands with Docker Desktop or Docker Engine running.

```sh
docker compose build
docker compose up -d
docker compose ps
```

The API entrypoint waits for PostgreSQL and runs Alembic. Open http://127.0.0.1:8000/docs for the interactive API. Run bash demo.sh with a local keyless demo. It uses a fresh session. Stop the stack with docker compose down.

## API surface

* POST /events accepts user_id, session_id, role and text.
* POST /chat accepts user_id, session_id, message and optional positive input_budget_tokens and max_output_tokens. Returns response_text and request_id.
* POST /compile accepts the same fields. Returns the prompt, trace ID, count_unit, effective_budget, per-section counts and included and dropped IDs. Legacy token field names remain for compatibility. Always read count_unit.
* POST /summaries/run takes user_id and session_id.
* GET /memory/export accepts user_id and optional session_id. Includes active and outdated records with source IDs.
* POST /memory/delete now permanently deletes raw events, traces, summaries, memories, chunks and embeddings in scope and clears the local cache. Omitting session_id applies to every session for that user. Use only disposable data in the demo.
* POST /eval/run accepts an empty object or a suite_name. The scorecard now reports per-method evidence, stale phrases and input size. It replaces the earlier placeholder success and latency fields.
* GET /metrics exposes Prometheus counters and histograms.

## Access and limitations

The default environment is a local, unauthenticated demo with loopback port bindings. Do not expose it publicly. For authenticated use, set API_KEYS to a JSON mapping from user IDs to distinct random ASCII secrets of at least 32 characters, and send the corresponding bearer token in the Authorization header. A nonlocal ENVIRONMENT requires configured keys. Keep the mapping outside version control. The current configuration is designed for a small controlled demo.

Raw events and compiled traces contain text. Email and phone redaction applies only before embedding and has limited coverage. The application lacks atomic turn writes, full multi-process cache invalidation and robust background job recovery. No public deployment is recommended.

## PostgreSQL integration lane

Use a disposable pgvector-enabled database named compiler_ci. Set DATABASE_URL to its SQLAlchemy psycopg2 URL, ALLOW_TEST_DATABASE to 1, ENVIRONMENT to local and API_KEYS to an empty JSON object. Disable real providers and optional extractors. Run python -m alembic upgrade head followed by python -m scripts.postgres_smoke. This checks retrieval with synthetic vectors and cleans its random user scope. The CI workflow also runs unit tests, lint and the offline benchmark. Check the verification log for lanes actually executed.
