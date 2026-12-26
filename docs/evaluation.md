# Evaluation protocol

## Paired experiment

The primary benchmark is scripts/paired.py. Seed 2718 gives eight examples for each combination of six families and three positions. Half of the questions are paraphrases. Each case uses a unique project and a randomly generated identifier. The user and assistant messages between facts come from short templated office conversations. An adjacent competing fact tests entity and attribute selection.

The families are locations, preferences, corrected shipment codes, outstanding tasks, competing decisions and unknown parking codes. An early fact appears in roughly the first fifth, a middle fact within two turns of the midpoint, and a recent fact two to five turns from the end. A competing fact follows. For corrections, an outdated value precedes the correct value. The generator keeps the same case identity across lengths and changes background messages deterministically.

Each run uses an isolated in-memory SQLite database. It inserts one chunk per message, passes user messages through the offline rules, and retrieves up to five keyword candidates, falling back to recent chunks when there is no match. Every method receives the same last ten messages and question. The compiler then adds structured facts, retrieved chunks, both or neither. The test bypasses the HTTP service, summaries, provider embeddings and cache to isolate evidence selection. The method label lexical refers to SQLite matching, not PostgreSQL full-text scoring.

The budget is measured over rendered text with cl100k_base. This is a shared comparison unit. It differs from provider-specific billing tokens and excludes protocol overhead. A hit requires the target event ID in the selected evidence or the provenance of a selected memory, plus the target identifier in the text. A stale hit is flagged independently when the retired code is present. Unknown controls have null retention and are never counted as correct solely for lacking a target. The summary groups results by budget, position, family, length and wording.

### Reproduce

Run from the repository root with dependencies installed.

1. python -m scripts.paired
2. python -m scripts.build_report
3. python -m scripts.inspect_context
4. python -m pytest -q

The default uses Python tiktoken. To reproduce the measured run using js-tiktoken 1.0.21, install that package locally and pass the Node encoder option shown in .github/workflows/checks.yml to the first three commands. The paired script produces paired.jsonl. The report script stores compressed rows, grouped results and frozen pilot prompts in docs. The inspector is generated from a fixed sample consisting of repetitions zero and one. Confirm that expected results are unchanged or explain the differences before publishing.

The original scripts/benchmark.py and POST /eval/run are five-case diagnostics with a word counter. Their results should not be pooled with this protocol.

## Live answer pilot

The held-out seed 9301 creates 12 different synthetic histories at 100 turns and a shared 256-token text limit. Each family contributes one direct and one paraphrased question. Four histories are drawn per position. All four methods are tested on each history in a deterministic shuffled order. This is a small feasibility test, not a representative accuracy estimate.

The runner pins Google Gemma 4 31B Instruct on OpenRouter's free endpoint. It checks the catalog before generation, caps prompt, completion and request prices at zero, and stops on unexpected pricing or response type. It collects up to 48 answers, pacing prompts five seconds apart and retrying transient throttling. After two explicit upstream throttles before any successful answer, it may switch to verified free Gemma 4 26B. It locks the model once the first answer is saved. Daily quota exhaustion stops retries. Quotas and free model availability can change. No provider key is stored in the repository. Use a local key from https://openrouter.ai/keys and keep it out of chat and version control.

On Windows with uv installed, run .\Run-FreePilot.ps1 from PowerShell. It offers a masked key prompt if the environment and .env do not supply a key. Alternatively run python -m scripts.live_pilot with httpx and python-dotenv installed and OPENROUTER_API_KEY set. The runner sends only the compiled synthetic prompt, never the answer field, user data or local project files. Only run with the original synthetic fixture file. Check the generated prompts if you change the dataset.

Successful answers are written to ignored pilot-results.jsonl. Rerun the command after a quota reset to resume. The runner matches the model and exact case content, then reports only histories with all four responses recorded. Identifier accuracy is case-insensitive exact match after trimming whitespace, ten answerable histories per method. UNKNOWN on two unanswerable histories per method is reported separately. A malformed answer is incorrect. Failed requests remain incomplete. Completed prompts can be inspected for provider token counts and the actual backend serving the model.

Live results are pending. Automated tests use mocked HTTP responses to check routing, resume behavior and scoring. They are not live model answers.
