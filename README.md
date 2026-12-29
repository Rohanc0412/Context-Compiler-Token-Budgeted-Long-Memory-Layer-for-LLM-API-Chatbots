# Context Compiler

**Can a chatbot recall an old fact without losing the latest reply?** This FastAPI service compiles a bounded prompt from visible history, scoped memories and active constraints. Compare two Qwen answers and trace the selected evidence back to its original message.

[Watch the walkthrough](docs/walkthrough.mp4) · [Offline benchmark](docs/portfolio.html) · [Architecture](docs/architecture.md) · [Failure cases](docs/failure-gallery.md)

![A fictional launch example with input counts and selected evidence](docs/compare.png)

### Evidence from 770 local model calls

* At 512 input tokens, adaptive v2 passed 120/120 scripted phrase checks on fictional conversations of 4–64 prior exchanges. Recent history passed 85/120. A correct phrase can still appear in a flawed reply.
* On 265 previously unused OpenAssistant follow-ups, v2 used 3.64% less aggregate input than recent history. Reference F1 was 28.91% versus 28.72%, a change of +0.19 points (95% paired interval −0.87 to +1.26). Each real case had one earlier exchange. Independent ratings and real long-dialogue validation remain open.

### Try a disposable demo

Run this from the project root on the prepared Windows machine. Select **Compare → Adaptive v2** and try the 256-token launch example. Press Enter in the terminal to stop.

```powershell
.\.venv\Scripts\python.exe -m scripts.local_demo --open
```

[Setup and verification](docs/local-release.md) · [Protocol](docs/studies/v2/protocol.md) · [Aggregate study](docs/studies/frozen-v2/results.json) · [Serving measurements](docs/studies/local-load-v2/load.json)

The local stack uses SQLite, lexical matching and CPU Qwen. PostgreSQL with pgvector and Redis are separately tested integrations. The source bundle excludes weights, private trial rows and reviewer notes.

## Chat on your computer

On the prepared Windows machine, double-click **Run-LocalChat.cmd** from the project folder. The launcher opens http://127.0.0.1:8765 in the default browser. Keep its terminal open while chatting and press Ctrl+C to stop. The Python equivalent is `python -m scripts.chat --open` from the project environment.

![Local chat with a real Qwen reply, prompt budget and saved facts](docs/chat-reply.png)

Try the three prompt suggestions, then ask about the meeting room and open tasks. Click **Inspect context** under any reply to see the exact input budget, selected sources and compiled messages. Changing the budget affects the next reply. Click a memory or source to jump to the original message. Ctrl+K searches recent titles. Use Shift+Enter for a new line.

* The launcher uses [Qwen2.5-1.5B-Instruct, Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) on CPU with llama.cpp. It counts actual ChatML token IDs inside a 4,096-token window. It disables external model clients and uses local SQLite keyword retrieval. It cannot perform real-world tasks.
* Try “My name is Sam. I am preparing for a data analyst role. My current project is RiverMap.” Then ask “What do you know about me?” Local chat recognizes simple English statements of name, goal, project, occupation and location. Profile summaries list the facts and preferences selected within the input budget. For older chats the compiler also checks up to 200 visible user messages in that conversation. The inspector labels these extractive replies and short style acknowledgements. Standalone schedule updates such as “My meeting is scheduled for Friday at noon” get a brief acknowledgement. No calendar action is taken.
* The local chat compiler limits programming examples to coding requests and related follow-ups. For “I prefer short answers with practical Python examples”, the inspector marks **length only** on unrelated turns. The full preference stays saved. Local keyword search looks for user evidence, and recent turns still support follow-up questions. These English rules can miss ambiguous wording.
* This single-user workspace listens on loopback. The unauthenticated service stores chat text, responses and prompt traces in `.local/chat.sqlite3`. Anyone with access to the running service or file can read them. The sidebar shows the latest 100 sessions and opens up to 200 messages. Switching memory off hides prior sessions and sends only the current question. Temporary messages disappear on leaving that chat. Use the trash button to erase a saved session.
* **Benchmarks** shows [a real-conversation replay](docs/real-conversations.md) from 96 WildChat and 32 OpenAssistant conversations. The UI uses the saved report and never sends your chats to those datasets. In the 512-token WildChat condition, recent history kept 46.0% of measured words compared with 34.2% for the combined strategy. Results depend on the metric, conversation length and templates.

### Compare two replies locally

Choose **Compare** beside the token budget. Use a sample or ask a follow-up in an existing conversation. Compare recent history with adaptive selection on the same local Qwen model. Both replies are temporary. Expand a source to see exactly what each strategy kept. On a phone, switch between the two strategy tabs. **Benchmarks** opens the offline study.

[Two-minute demo and methods](docs/local-study.md) · [Offline charts](docs/local-comparison.html) · [Aggregate measurements](docs/local-comparison.json) · [Fictional controls](docs/fictional-controls.json)

The study covers 1,000 unique conversations, 14,000 compilation trials and a separate 100-pair generation study. At a 512-token limit, adaptive construction took 44.3 ms at p95. Recent history kept more measured source words at this budget. Adaptive kept more at 256. These are wording proxies. Normal chat still uses the existing policy. To try adaptive chat, set `$env:LOCAL_CONTEXT_POLICY = "adaptive"` before starting `.\Run-LocalChat.cmd`. Set it to `"current"` and restart to switch back.

### Fresh setup

Use Python 3.11. These commands install the chat dependencies and fetch the pinned 1.12 GB model once. The chat then works offline. On other platforms the optional llama-cpp-python package may require a native build.

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt -r requirements-chat.txt
.\.venv\Scripts\python.exe -m scripts.local_assets model
.\Run-LocalChat.cmd
```

Run all seven conversation scenarios with `python -m scripts.check_scenarios` after local chat setup. This runs the installed CPU model against a temporary database, replays identical histories at 256, 512, 1,024, 2,048 and 3,072 tokens, and checks the selected evidence as well as the answers. No running server is required.

Calendar questions use the most recent matching update in up to 200 visible user messages starting with “My” in that chat. For example, after “My design review is scheduled for Monday” use “My design review has been rescheduled to Friday”. Use distinct names when tracking similar events. Task lists use active tasks only. “I finished the draft” closes “Task: Complete the draft” when there is a unique match. Use “Done: ” followed by the exact task wording if there are several matches. These task replies are generated from local state and labeled in the inspector.

For the optional real-model browser check, install Playwright in this environment and use an installed Chrome browser. Run `python -m scripts.check_chat` to exercise an isolated temporary database, check local-only requests and refresh the [welcome](docs/chat.png) and [conversation](docs/chat-reply.png) screenshots.

## Local quick start

In PowerShell from the project root, run these commands with the prepared Python 3.11 environment.

```powershell
.\.venv\Scripts\python.exe -m scripts.demo
.\.venv\Scripts\python.exe -m pytest -q
Start-Process .\docs\inspector.html
```

The demo uses an in-memory database and a mock chat client. It verifies two tasks, a corrected preference, retrieval of Cedarwood after distractors, two feasible budgets, a rejected request, and deletion. It needs no external key or running service. See [the recorded walkthrough](docs/demo.png) and [engineering decisions](docs/decisions.md).

On a fresh checkout, create the environment with `uv venv --python 3.11 .venv` and `uv pip install --python .venv/Scripts/python.exe -r requirements.txt ruff`. The optional local encoder has separate dependencies.

## Try the Context Inspector

Open [the interactive report](docs/inspector.html) locally. It contains synthetic data, works without a key and compares two measured prompts side by side. The selectors cover 36 examples at 100 turns, three input limits and three alternatives to recent history.

1. Select a recent location. At 256 tokens the recent transcript can retain it. Change to an early location and inspect the retrieved chunk.
2. Compare direct and paraphrased questions. A rule-based extractor can miss ordinary statements, and keyword retrieval can miss questions with little overlap.
3. Select a correction. Open a source link and compare the original shipment code in the conversation with the current value in the prompt.
4. Select an unknown question. Its answer cannot be recovered from the history. Answer scoring is outside the local run.

## Balanced evaluation

The primary experiment uses 144 synthetic scenarios. Each has three history lengths (20, 100, 1,000 turns), three cl100k_base text budgets (128, 256, 512) and four strategies. Across 5,184 compilations there were no rejected requests or measured text budget violations. Repeated lengths and budgets are paired conditions, not independent examples.

The 120 answerable scenarios include 40 cases per position. A hit requires both the correct source ID and the expected identifier in the prompt. Each strategy has 1,080 answerable comparisons plus 216 unknown controls excluded from the retention denominator.

| Strategy | Hits | Evidence retained | Retained without previous value |
| :--- | ---: | ---: | ---: |
| Recent history | 292 | 27.0% | 27.0% |
| Recent + structured facts | 917 | 84.9% | 84.9% |
| Recent + keyword search | 962 | 89.1% | 89.1% |
| Recent + both | 998 | 92.4% | 92.4% |

Recent history retains 81.1% of recent facts across budgets. It cannot reach early or middle facts outside its last ten messages. The combined method retained all direct-query evidence but only 84.8% on paraphrases. All strategies use the same filtered view of history. The combined strategy included a retired code in 0 of 216 correction comparisons, down from 94 before visibility filtering. This covers explicit synthetic shipment updates only.

[Grouped counts](docs/paired-results.json) | [Raw trials](docs/paired-rows.jsonl.gz) | [Experiment design](docs/evaluation.md)

These results measure compiled text in a controlled SQLite experiment. They do not establish generated-answer quality, service latency, vector-search performance or cost savings. The older five-case experiment remains a fast regression check.

## Local embedding and database results

A second, held-out experiment used 144 histories, six strategies and 7,776 compilations with precomputed Nomic embeddings. Dense retrieval retained the target in 1,078 of 1,080 answerable comparisons. Fusion with structured memory retained 1,042. The templates reuse entity names in questions, so the result may change on natural conversations. [Protocol and failure cases](docs/evaluation.md) · [Raw trials](docs/study.json.gz) · [Grouped results](docs/study-results.json)

![Evidence retained by strategy and token budget](docs/study.png)

A separate Docker test measured 900 PostgreSQL retrievals at 1k, 10k and 50k chunks. With 50k total chunks and 40k in the largest scope, approximate search had 91% mean Recall@5 versus the scoped exact result. Its p95 was 3.07 ms against 60.09 ms for exact search. These retrieval timings use synthetic 32-dimensional vectors, warm caches and 20 measured samples per condition. [Plans and samples](docs/scale.json.gz) · [Timing summary](docs/scale-results.json)

## Architecture

```mermaid
flowchart LR
    A[FastAPI] --> B{Memory enabled?}
    B -->|yes| C[Scoped history and retrieval]
    B -->|no| D[Current input only]
    C --> E[Budgeted messages]
    D --> E
    E --> F[Chat provider]
    F -->|memory enabled| G[Atomic PostgreSQL write]
    G --> H[Events, facts, traces, receipts]
    G --> I[Summary outbox]
    I --> J[Redis and Dramatiq]
    J --> K[Version checked summary]
```

The default demo uses SQLite and synchronous rule summaries. Mock chat budgets are words. The optional provider adapter counts individual messages and framing from a versioned registry. The paired studies measure rendered text with cl100k_base. See [decisions](docs/decisions.md) for model assumptions, correction grammar and trade-offs.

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

For a local API use a separate Compose project with the mock example configuration. These PowerShell commands leave your existing .env alone. The API binds to loopback. Docker must be running.

```powershell
$env:COMPILER_ENV_FILE = ".env.example"
docker compose --env-file .env.example -p context-local up --build -d --wait
docker compose --env-file .env.example -p context-local ps
```

The API entrypoint waits for PostgreSQL and runs Alembic. Open http://127.0.0.1:8000/docs for the interactive API. Use /ready and /live for health. Stop the local stack with `docker compose --env-file .env.example -p context-local down`. The Python demo runs separately.

## API surface

* POST /events accepts user_id, session_id, role and text.
* POST /chat accepts user_id, session_id, message and optional positive input_budget_tokens and max_output_tokens. Returns response_text and request_id.
* POST /compile accepts the same fields. Returns the prompt, trace ID, count_unit, effective_budget, per-section counts and included and dropped IDs. Legacy token field names remain for compatibility. Always read count_unit.
* POST /summaries/run takes user_id and session_id.
* GET /memory/export accepts user_id and optional session_id. Includes active and outdated records with source IDs.
* GET /memory/settings?user_id=... and PUT /memory/settings expose user_id, enable_memory and redaction_enabled. When disabled, chat and compile bypass stored history, extraction, embeddings, cache, receipts and prompt storage. Their response IDs are transient. Ingestion, export and summarization return 409. Existing data is retained until deleted.
* DELETE /v2/memory/sessions/{session_id}?user_id=... erases one session. POST /v2/memory/delete requires exactly one session_id or all_sessions=true with the user_id. The deprecated POST /memory/delete also rejects implicit account-wide deletion. Deletion clears events, embeddings, traces, facts, summaries, pending jobs and receipts. Settings and a deletion counter remain.
* POST /chat and /events accept an optional Idempotency-Key header up to 128 characters. Retrying the same input within the same principal, session and endpoint replays the result. Reusing the key with a different input returns 409. Without a key a repeated request is a new turn.
* POST /eval/run accepts an empty object or a suite_name. The scorecard now reports per-method evidence, stale phrases and input size. It replaces the earlier placeholder success and latency fields.
* GET /metrics exposes Prometheus counters and histograms.

## Access and limitations

The default environment is a local, unauthenticated demo with loopback port bindings. Do not expose it publicly. For authenticated use, set API_KEYS to a JSON mapping from user IDs to distinct random ASCII secrets of at least 32 characters, and send the corresponding bearer token in the Authorization header. A nonlocal ENVIRONMENT requires configured keys. Keep the mapping outside version control. The current configuration is designed for a small controlled demo.

Raw events and compiled traces contain text. Email and phone redaction applies only before embedding and has limited coverage. Use OPERATOR_IDS to authorize metrics and evaluation when using keys. The service limits request size and concurrency per process. With authentication it also limits requests per IP. The response cache is process-local and keyed by the deletion counter. This is a local demo. Keep it on loopback.

## Test the full stack

With Python and Docker Desktop or Docker Engine running Linux containers, run this from the repository root using a recent Docker Compose plugin with support for `!reset`.

```sh
python -m scripts.compose_smoke
```

The runner builds the API and worker, starts a disposable PostgreSQL database and Redis, rolls the schema back to the initial migration and lets the API upgrade it again. It checks the search indexes, tests retrieval against incompatible embeddings and another tenant, then submits a synthetic chat and waits up to 45 seconds for its summary. It verifies the turn contents and deletes the session.

The test uses a unique Compose project, no published ports, mock providers and `.env.example`. It removes its own containers and volume on exit. Image downloads and builds require network access on the first run. To validate only the merged configuration without starting Docker, run `python -m scripts.compose_smoke --check`.

## PostgreSQL integration lane

Use a disposable pgvector-enabled database named compiler_ci. Set DATABASE_URL to its SQLAlchemy psycopg2 URL, ALLOW_TEST_DATABASE to 1, ENVIRONMENT to local and API_KEYS to an empty JSON object. Disable real providers and optional extractors. Run python -m alembic upgrade head followed by python -m scripts.postgres_smoke. This checks retrieval with synthetic vectors and cleans its random user scope. The CI workflow also runs unit tests, lint and the offline benchmark. The local verification covered the disposable Compose stack, including a Redis and worker outage followed by recovery. Use `python -m scripts.compose_smoke --scale` for the separate database benchmark.
