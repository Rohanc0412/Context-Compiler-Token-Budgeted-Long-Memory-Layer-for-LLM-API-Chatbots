# Local engineering decisions

## V2 remains a challenger

The earlier selector omitted the last reply in 27 of 100 historical conversations. Distinguishing edits from personal lookups and protecting short exchanges brought this down to 22, compared with 11 for recent history. V2 can still lose important details when an excerpt fits but the whole reply does not.

Controlled phrase checks favored v2, yet 189 of 265 prompts were identical in the separate real study. Its paired interval for word overlap spans zero and independent quality judgments are pending. A positive fictional result is insufficient to promote the policy. Future tuning needs a fresh holdout. See the [protocol](studies/v2/protocol.md) and [report](portfolio.html).

## Keep the current policy as the local default

Compare reads visible turns and active memories once, outside the chat write path. The two CPU calls share that immutable snapshot and run serially. A final read detects deletions, appended messages or changed settings. Closing the dialog or switching sessions discards results. A sample never imports facts from a real chat. Selection, packing and snapshot timings have fixed metric names.

The adaptive policy can preserve an older name that a short recent window drops. It can also spend extra tokens on excerpts or overlook an assistant response. The [study](local-study.md) found a reversal in source retention between 256 and 512 tokens. No independent review establishes a grounded-answer improvement. Keep `LOCAL_CONTEXT_POLICY=current`. The alternative `adaptive` is opt-in on the local path. Treat the routing ablation as a hypothesis for a new holdout, since the existing results have now been inspected.


## Transaction and deletion boundaries

The API prepares provider results, chunk embeddings and extraction before acquiring the final owner lock. A single database transaction writes both messages, chunks, facts, trace, retry receipt and pending summary when due. Scoped receipts prevent duplicated writes on replay. Concurrent requests can still perform redundant inference before one wins the write. The final write rechecks memory settings and the deletion counter. Deleting a session advances the account counter, so a concurrent request in a different session may have to retry. The owner setting survives deletion.

Opt-out retains existing data and configuration. New chats have no stored content or retry receipt. While memory is on, raw events, responses, summaries and traces may contain sensitive text. Email and telephone redaction is limited to embedding inputs, with a global switch and per-owner preference. Erasure removes database records in scope. A separate process may keep an inaccessible old cache entry until eviction.

## Corrections

Each structured item has an independent key, sources, subject, polarity and validity interval. Explicit reversals, “I prefer coffee instead of tea”, and project shipment codes can retire previous facts. A “Done: book room” message closes a task with that exact normalized text. Partial matches leave tasks open. When a fact is retired, raw evidence from its original event is hidden and older summaries are invalidated, including summaries lacking source IDs. Other extracted items from that event remain active. Unstructured details in the same event may be lost. The rules do not resolve arbitrary paraphrases or assistant restatements.

## Budget and retrieval

The mock client uses words. The benchmarks use cl100k_base text tokens. The optional gpt-3.5-turbo-0125 adapter uses local chat-v1 assumptions of three framing tokens plus encoded role per message and three reply primer tokens. Its configured model window is 16,385, capped locally at 4,096 by default, with at most 4,096 output tokens. The adapter records the transmitted array and counts, and stores provider usage separately if returned. Only a recording client exercised this path locally.

Policy and active constraints are mandatory. Trim whole transcript entries, low-ranked chunks, the summary, preferences and finally older tasks or decisions. More than 128 active constraints fails closed. Up to 128 other active items are considered. An unresolvable budget returns 422 before search embeddings.

SEARCH_METHOD accepts lexical, exact, approximate, fusion or diverse. Fusion sums reciprocal ranks with offset 60 so the text and cosine scores need no common scale. Diverse mode penalizes overlapping word sets. The default candidate pool is four times k, bounded at 400. A filtered dense result below k can trigger an exact fallback in scopes up to 1,000 chunks. The local 768- and optional 1,536-dimensional models have separate partial indexes. Mock vectors are excluded. The held-out dense baseline beat fusion on repeated office templates. The default stays usable without an encoder through the lexical lane.

## Summaries and operation

Synchronous rule summaries are the default. In asynchronous mode, one durable pending row per scope coalesces updates. The API leases due jobs with capped backoff, and the worker checks the event, current history version and owner settings. Summary writes have a unique event key. Failed broker delivery leaves work in the database. Redis runs only in the local Docker stack. Readiness checks the database and the async broker. Metrics cover step latency, drops, rejected budgets, dispatch errors, retries and pending age.

Use fresh disposable databases for testing. The migration will reject conflicting pre-existing active keys or duplicate summary event IDs. No existing user database was migrated during verification.

## Résumé examples

* Built a FastAPI conversation-memory service with PostgreSQL, pgvector, scoped idempotent writes, prompt tracing and a Redis-backed worker that recovered queued summaries after a simulated outage.
* Increased synthetic prompt evidence retention from 27.0% with recent history to 92.4% with keyword retrieval and structured memory across 1,080 answerable comparisons per strategy at 128, 256 and 512 cl100k_base tokens.
