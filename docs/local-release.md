# Local study and serving runbook

Use the prepared Windows Python 3.11 environment from the project root. The source ZIP excludes model weights, virtual environments, private experiment rows and raw public-corpus text. A separate installation needs the [documented dependencies](../README.md) and the pinned local assets. The report and recording work from the extracted folder without Python. Browser checks use Playwright with locally installed Chrome. Video capture also needs the Playwright recording component and local FFmpeg with libass.

## Open the demo

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
$env:CC_ENCODER_PATH = ""
$env:OPENAI_API_KEY = ""
& $py -m scripts.doctor --offline
& $py -m scripts.local_demo --open
```

The walkthrough uses a temporary database on a random loopback port. Press Enter in the launching terminal to close it. For your saved workspace, use `Run-LocalChat.cmd`. Open **Compare**, select **Adaptive v2**, preview history and change the input budget. The choice affects only Compare. To opt into v2 for regular chat, set `$env:LOCAL_CONTEXT_POLICY = "adaptive_v2"` before starting. Set it to `"current"` and restart to roll back.

## Review without showing strategy names

```powershell
& $py -m scripts.review_answers --run-id frozen-v2 --loopback --slot primary --reviewer r01
& $py -m scripts.review_answers --run-id frozen-v2 --loopback --slot second --reviewer r02
& $py -m scripts.check_review
```

Run one review command at a time and open its private loopback link on the same machine. Stop it with Ctrl+C between reviewers. Use `frozen-v1` to review the original diagnostic set. The primary reviewer should be independent of development. If the developer provides ratings, choose `--slot author`. The assignment is locked on save. The second reviewer scores a seeded quarter of the cases. Review the ten practice items first. Reports distinguish agreement and primary decisions. Unjudgeable pairs and missing ratings cannot establish a quality win. If agreement falls below 80%, investigate the rubric before making claims. No human review is simulated.

## Reproduce the study

The supplied aggregate files contain the recorded results. Reproducing from inputs requires the cached archives listed in [study one](local-study.md). Earlier study inputs must exist. A frozen digest is sensitive to changes in code and file bytes. Rebuild the aggregate from private completed rows with `scripts.report_memory` without generating again. Use a new run ID and destination when starting a different experiment. Existing public files are protected against changed output.

```powershell
& $py -m scripts.audit_pairs --run-id frozen-v1 --aggregate-only
& $py -m scripts.prepare_memory_eval --offline --seed 2718 --corpus v2
& $py -m scripts.tune_selection --corpus v2 --split dev --budget 512
& $py -m scripts.selector_study --pilot
& $py -m scripts.memory_study --run-id frozen-v2 --corpus v2 --output 192
& $py -m scripts.evaluate_answers --protocol docs/studies/v2/protocol.json --resume --minutes 180
& $py -m scripts.report_memory --run-id frozen-v2 --out docs/studies/v2-reviewed
```

The historical v1 pair audit uses saved replies. `scripts.audit_v2` recompiles those same inputs without generating new replies. The 20-pair development pilot compares two output limits. Controlled examples are grouped by scenario. The short OpenAssistant subset uses a fixed reference-word heuristic. Human review is required to establish answer accuracy. The optional `--import-file` on corpus preparation accepts only a separately authorized JSON list under `.local/experiments/imports`, using a new corpus name. Each entry has `authorized: true`, `provenance`, `group`, `messages` (at least eight user/assistant pairs with explicit visible flags), `query` and `reference`. Manually remove sensitive content first. Common contact-pattern masking does not provide full anonymization. No real long-history import was used in this study.

## Verify reliability

```powershell
& $py -m pytest -q
& $py -m ruff check app tests scripts
& $py -m pip check
git diff --check
& $py -m scripts.check_recovery
& $py -m scripts.check_compare
& $py -m scripts.check_scenarios
& $py -m scripts.load_chat --isolated --run-id local-load-v2 --concurrency 1 2 4 --budget 512 --count 100 --resume
& $py -m scripts.report_load --run-id local-load-v2
& $py -m scripts.build_portfolio
& $py -m scripts.record_demo
& $py -m scripts.check_release --offline
```

The load script executes sequential policy blocks in dedicated temporary databases. Each concurrency level gets ten warm-ups followed by a twenty-request pilot and eighty additional requests after a clean pilot. Throughput excludes setup and trace verification. Browser scripts refresh their own screenshots. Use a scratch directory when preserving existing media. The optional `scripts.offline_stack` integration test requires two cached images, pgvector/pgvector:0.8.7-pg16 and redis:7.4.12-alpine, plus a local Docker context. It creates a unique isolated Compose project, runs migrations and the worker on the host, stops and restarts its own disposable broker, then removes only test resources. It never builds or pulls images.
