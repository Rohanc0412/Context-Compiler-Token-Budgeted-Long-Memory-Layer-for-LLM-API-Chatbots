# Evaluation protocol

## Local Qwen comparison

The [offline study](local-study.md) documents the comparison engine, case selection, deterministic IDs, scoring, privacy boundaries, timing, CPU configuration and commands for `frozen-v1`. The [report](local-comparison.html) separates real compilation trials, held-out responses and repeated scaling workloads. The [fictional controls](fictional-controls.json) use explicit expected phrases. Treat reference overlap, source retention and human judgment as separate metrics.

The release rule for adaptive selection requires a grounded answer improvement of at least five points with a positive paired 95% lower bound. The efficiency alternative requires 40% fewer input tokens versus fitting full histories and a quality lower bound above −2 points versus recent history. Both require a warm p95 below 200 ms, no input or privacy violations, and passing regression and browser tests. Independent judgments are unavailable for this run, so neither quality condition can be established.


See [public conversation replay](real-conversations.md) for a separate held-out wording measure on real dialogues.

## Paired experiment

The primary benchmark is scripts/paired.py. Seed 2718 gives eight examples for each combination of six families and three positions. Half of the questions are paraphrases. Each case uses a project name with a numeric suffix and a randomly generated identifier. The user and assistant messages between facts come from short templated office conversations. An adjacent competing fact tests entity and attribute selection.

The families are locations, preferences, corrected shipment codes, outstanding tasks, competing decisions and unknown parking codes. An early fact appears in roughly the first fifth, a middle fact within two turns of the midpoint, and a recent fact two to five turns from the end. A competing fact follows. For corrections, an outdated value precedes the correct value. The generator keeps the same case identity across lengths and changes background messages deterministically.

Each run uses an isolated in-memory SQLite database. It inserts one chunk per message, passes user messages through the offline rules, and retrieves up to five keyword candidates, falling back to recent chunks when there is no match. All methods share the same question and up to ten visible messages. Corrections retire old source events before selection. The compiler removes a transcript item if a ranked chunk already contains that whole item. The compiler then adds structured facts, retrieved chunks, both or neither. The test bypasses the HTTP service, summaries, provider embeddings and cache to isolate evidence selection. The method label lexical refers to SQLite matching, not PostgreSQL full-text scoring.

The budget is measured over rendered text with cl100k_base. This is a shared comparison unit. It differs from provider-specific billing tokens and excludes protocol overhead. A hit requires the target event ID in the selected evidence or the provenance of a selected memory, plus the target identifier in the text. A stale hit is flagged independently when the retired code is present. Unknown controls have null retention and are never counted as correct solely for lacking a target. The summary groups results by budget, position, family, length and wording.

### Reproduce

Run from the repository root with dependencies installed.

1. python -m scripts.paired
2. python -m scripts.build_report
3. python -m scripts.inspect_context
4. python -m pytest -q

The default uses Python tiktoken. To reproduce the measured run using js-tiktoken 1.0.21, install that package locally and pass the Node encoder option shown in .github/workflows/checks.yml to the first three commands. The paired script produces paired.jsonl. The report script stores compressed rows, grouped results and frozen pilot prompts in docs. The inspector is generated from a fixed sample consisting of repetitions zero and one. Confirm that expected results are unchanged or explain the differences before publishing.

The original scripts/benchmark.py and POST /eval/run are five-case diagnostics with a word counter. Their results should not be pooled with this protocol.

## Held-out local study

Seed 7309 and generator office-v2 define 144 held-out histories. The same entities and answers are reused across 20, 100 and 1,000 turns. The archive cycles through 20 batch numbers per client to create near duplicates. The generator adds an unrelated task when the middle turn is free and an earlier shipment value when space permits. The question and gold fields stay separate. The local encoder reads synthetic text and questions only.

The six methods are recent history alone, a rule summary alone, lexical search, dense search, rank fusion and fusion plus structured memory. Here the search methods receive no recent transcript. This differs from the original four-way paired experiment. Rank fusion uses up to 20 hits per lane and returns five. Dense search uses exact dot products of normalized Nomic vectors in memory. The model revision is e9b6763023c676ca8431644204f50c2b100d9aab. The encoder uses the search_query and search_document prefixes, attention-mask mean pooling, layer normalization and L2 normalization at 768 dimensions.

| Method | Evidence hits / 1,080 | Candidate Recall@5 | Retrieval p50 / p95, ms | Assembly p50 / p95, ms |
|---|---:|---:|---:|---:|
| Recent | 302 | — | — | 0.39 / 0.83 |
| Rule summary | 7 | — | 1.97 / 3.41 | 0.56 / 1.00 |
| Keyword | 964 | 93.3% | 8.15 / 21.91 | 0.53 / 1.10 |
| Dense | 1,078 | 100% | 4.34 / 78.98 | 0.54 / 1.05 |
| Fusion | 1,028 | 98.3% | 7.66 / 88.31 | 0.54 / 1.11 |
| Fusion plus memory | 1,042 | 98.3% | 8.60 / 83.34 | 0.70 / 1.34 |

Each method has 1,296 compilations including 216 unknown controls. Retrieval has 432 timing samples per applicable method. Retrieval timings exclude embedding inference, fixture creation and HTTP. They include local ranking or rule summary construction. SQLite sizes ranged from 139,264 to 933,888 bytes on a 32-logical-CPU Intel host with Python 3.11.18. No warm-up rows were discarded. Local workloads can affect these measurements.

Full-history reference cost counts the original transcript, identical policy and question. It reserves 32 output tokens against a 4,096-token window. All 144 histories at 1,000 turns exceeded that window. Saved tokens compare text lengths, including infeasible references. Each trial records its own savings. The report uses 5,000 paired bootstrap resamples of 120 answerable histories after averaging repeated conditions within each history. Fusion plus memory improved retention by 68.5 percentage points over recent history with a paired 95% interval of 61.0 to 75.7 points. No requests were rejected and no budget violations or known stale identifiers were measured. Generated-answer scores are null. Repeated template language makes identifier matching easier than on natural conversation.

### Three failures at 128 tokens

* 7309/location/early/0 at 20 turns asked for Maple65’s room. The summary was dropped as one oversized JSON item. The remaining 64 tokens contained no source for Birch415. This whole-item policy also explains the low summary baseline overall.
* 7309/location/early/1 at 20 turns asked where Kestrel30 would gather. Keyword matching missed Pine615. Fusion retrieved the right source but dropped it while trimming. Dense search alone retained it.
* 7309/task/middle/1 at 1,000 turns asked about Hazel15’s outstanding deliverable. Dense search included Maple257 in its five candidates but the rendered prompt lost it. Keyword search retained it.

### Local reproduction

Use a Python 3.11 environment with requirements.txt and requirements-encoder.txt installed. Point LOCAL_EMBEDDING_PATH to the pinned local snapshot directory. The encoder loads local safetensors with repository code disabled. The optional local smoke test requires the pgvector/pgvector:pg16 image already present. It creates a disposable loopback database, processes one batch, resumes the remaining two rows, checks tenant isolation and confirms a third pass does no work.

```sh
python -m scripts.local_smoke
python -m scripts.encode_holdout heldout.npz
python -m scripts.study --vectors heldout.npz
python -m scripts.study --vectors heldout.npz --output repeated.json.gz
python -m scripts.report_study --compare repeated.json.gz
```

Run only the last command without --compare to regenerate the plot and both sets of grouped results from the checked-in raw archives. The two local study runs matched on every deterministic trial field. Timing and SQLite file sizes are excluded from that comparison. The raw rows are in [study.json.gz](study.json.gz) and [study-results.json](study-results.json) has the grouped estimates.

### PostgreSQL scaling

Use python -m scripts.compose_smoke --scale followed by python -m scripts.report_study. The runner uses an isolated project and disposes of the database. The [raw archive](scale.json.gz) contains EXPLAIN ANALYZE plans with buffer counts, dataset sizes, individual results and database versions. The [summary](scale-results.json) reports timings, plan choice and fallback counts. The 32-dimensional geometric fixture tests database behavior separately from language matching. Scopes hold 80%, 19% and 1% of the data. There are two warm-ups and 20 measured retrievals per method, scope and size. The ANN metric is overlap with the scoped exact top five. PostgreSQL sometimes chooses an exact plan even for the approximate query, especially on the smallest scope. At 50k chunks the largest scope had a fusion p95 of 285.04 ms due to the broad lexical query. The exact fallback fired three times for the medium scope at 1k. HNSW construction and timings can vary across runs.

## Optional external pilot outside the local workflow

The held-out seed 9301 creates 12 different synthetic histories at 100 turns and a shared 256-token text limit. Each family contributes one direct and one paraphrased question. Four histories are drawn per position. All four methods are tested on each history in a deterministic shuffled order. This is a small feasibility test, not a representative accuracy estimate.

The runner pins Google Gemma 4 31B Instruct on OpenRouter's free endpoint. It checks the catalog before generation, caps prompt, completion and request prices at zero, and stops on unexpected pricing or response type. It collects up to 48 answers, pacing prompts five seconds apart and retrying transient throttling. After two explicit upstream throttles before any successful answer, it may switch to verified free Gemma 4 26B. It locks the model once the first answer is saved. Daily quota exhaustion stops retries. Quotas and free model availability can change. No provider key is stored in the repository. Use a local key from https://openrouter.ai/keys and keep it out of chat and version control.

On Windows with uv installed, run .\Run-FreePilot.ps1 from PowerShell. It offers a masked key prompt if the environment and .env do not supply a key. Alternatively run python -m scripts.live_pilot with httpx and python-dotenv installed and OPENROUTER_API_KEY set. The runner sends only the compiled synthetic prompt, never the answer field, user data or local project files. Only run with the original synthetic fixture file. Check the generated prompts if you change the dataset.

Successful answers are written to ignored pilot-results.jsonl. Rerun the command after a quota reset to resume. The runner matches the model and exact case content, then reports only histories with all four responses recorded. Identifier accuracy is case-insensitive exact match after trimming whitespace, ten answerable histories per method. UNKNOWN on two unanswerable histories per method is reported separately. A malformed answer is incorrect. Failed requests remain incomplete. Completed prompts can be inspected for provider token counts and the actual backend serving the model.

Live results are pending. Automated tests use mocked HTTP responses to check routing, resume behavior and scoring. They are not live model answers.
