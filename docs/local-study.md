# How much history should a local chatbot keep?

Open [the saved comparison](local-comparison.html) in a browser for plots and tables, or inspect the [aggregate JSON](local-comparison.json). Both work offline. The report contains no public-corpus messages or private chats. The [fictional examples](fictional-controls.json) have their own results.

## What changed with the budget?

| Qwen limit | Conversations | Scored | Recent retention | Adaptive retention | Mean recent input | Mean adaptive input | Adaptive p95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 1,000 | 727 | 26.23% | 45.01% | 145.7 | 206.9 | 32.7 ms |
| 512 | 1,000 | 727 | 76.19% | 65.04% | 283.5 | 292.5 | 44.3 ms |
| 1,024 | 1,000 | 727 | 95.28% | 69.39% | 395.0 | 342.5 | 49.3 ms |

At 256 tokens, adaptive could include partial excerpts when the recent control could not fit the last complete message. At 512 and 1,024 tokens, retaining whole recent messages often preserved more of the reference wording. The 2,048 and 3,072 stress results use the 125 development cases only. Of 14,000 real-conversation compilation trials, 13,986 succeeded. Ten full histories exceeded the model window. One request at 256 tokens failed the minimum budget check for all four bounded strategies. Rejected inputs never went to generation. Timings and mean inputs use successful trials.

## Two-minute walkthrough

1. **0–30 seconds.** Start `Run-LocalChat.cmd` on the prepared Windows machine. In a new chat with memory enabled, choose **Compare**. The default fictional conversation has 16 messages. Expand **Preview history** to find the launch codename and the unrelated workshop questions.
2. **30–60 seconds.** Select 256 input tokens. Ask “What was the launch codename? Give just the name.” Run both strategies. Compare the words in the replies with the first message, then inspect the actual input counts and times. Both calls run on the same CPU, one after the other.
3. **60–90 seconds.** Expand **Source comparison**. Look for message 1 and its strategy label. Expand **Inspect selection** to check the exact evidence in each prompt. Try the same question at 1,024 tokens. What changes once the whole conversation fits?
4. **90–120 seconds.** Choose **Changed plans** at 512 tokens. Compare Friday in Bristol with the latest Tuesday in York. A model can see both dates and still answer correctly. Try **Short follow-up** to check whether the previous assistant message survives. Close with Escape and confirm the original chat is unchanged.

![Two replies to the fictional launch question](compare.png)

**Local behavior.** Comparison needs visible history or a sample. It has an independent draft and input limit, a 128-token output cap and no save operation. The endpoint rechecks memory settings and the history digest after generation. The client discards results after a reset, cancellation or timeout. An in-flight native model call can finish before cancellation takes effect. The live comparison masks common email and telephone patterns in returned prompts, excerpts and answers. These patterns cannot guarantee anonymization. History preview uses visible text from the chat client, which can show fewer messages than the database for long sessions.

## Generated answers at 512 tokens

All 200 model calls completed. On 100 unseen OpenAssistant pairs, mean reference token F1 was **26.81% for recent and 25.64% for adaptive**. The paired difference was −1.17 percentage points with a 95% interval from −2.67 to +0.43. Mean input fell from 301.67 to 289.02 tokens (4.19% overall savings, 0% median). Both methods had a median model execution time of about 3.41 seconds. The ten-pair pilot against the prior policy took 5.07 seconds per pair at the median. The final comparison took 6.80 seconds per pair at the median.

The 512-token compilation pool is larger and has a different mix. Across its 1,000 matched cases, adaptive used 3.15% **more** input than recent and 39.43% less than the full-history control on 990 fitting histories. Relative to recent, the source retention difference was −11.15 points (95% interval −14.80 to −7.55). The p95 construction target passed. The 40% full-history savings target was narrowly missed. Zero independent reviewers have scored the answer sheets. The evidence supports keeping the existing default.

### Examples worth inspecting

* In the screenshot the recent window uses 252 tokens and excludes message 1. It replies “Unspecified.” Adaptive spends 141 tokens including the first message and recovers Periwinkle.
* In a separate fictional control with twelve invoice distractions, recent invented “Project Olympus” while adaptive found Periwinkle. Both strategies answered the current design review time and location correctly even though only adaptive removed the old Friday evidence. The six predefined phrase checks passed 5/6 for recent and 6/6 for adaptive. Each control reserves 64 output tokens. Reversing the first pair produced the same prompts, counts, selected sources and replies.
* A counterexample appears in the 100-pair real study. Among the 26 pairs where adaptive used fewer tokens, it had lower reference overlap 21 times, equal overlap twice and higher overlap three times. A shorter prompt can omit details the reference used. Reference overlap alone cannot tell whether a particular omission was an error.

## Reproduce the study

Run these commands from the project root with the existing Python 3.11 chat environment. See the [setup instructions](../README.md#fresh-setup) for initial installation. The offline commands require the cached `.local/qwen2.5-1.5b-instruct-q4_k_m.gguf`, `.local/replay.json.gz` and `.local/2023-04-12_oasst_ready.trees.jsonl.gz`. They use private in-memory SQLite fixtures, never the live chat database. The measured machine had an Intel Core i9-14900HX and 32 GiB of RAM. The model used six CPU inference threads and eight batch threads, without GPU offload.

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:LOCAL_CONTEXT_POLICY = "current"
$env:CC_ENCODER_PATH = ""
$env:HF_HUB_OFFLINE = "1"
& $py -m scripts.experiments
& $py -m scripts.prepare_answer_eval --offline --seed 2718 --target 1000
& $py -m scripts.evaluate_answers --run-id pilot-local --split dev --pairs 10 --budget 512 --output 96 --opponent current --mode model-only --resume
& $py -m scripts.tune_selection --cases 125
& $py -m scripts.benchmark_chat --run-id frozen-v1 --split all --compile-only --budgets 256 512 1024 --stress --scale --resume
Copy-Item .local\experiments\development-grid.json .local\experiments\frozen-v1\development-grid.json
& $py -m scripts.evaluate_answers --run-id frozen-v1 --split holdout --pairs 100 --budget 512 --output 96 --mode model-only --resume
& $py -m scripts.report_chat --run-id frozen-v1 --aggregate-only
& $py -m scripts.check_controls
```

Use the report command alone to rebuild public outputs from completed local rows without inference. Each run has a manifest in `.local/experiments/<run-id>`. Resume requires matching model, source, data, settings and case order. A different experiment needs a new run ID. Benchmark resume refreshes startup, warm-up, the first case and optional scaling trials. The original HTML and JSON are preserved. New exports go into a versioned directory under `docs/studies`. Use `--out docs/studies/my-rebuild` for a fresh destination. Keep raw trials, local labels, responses, source IDs and original data inside the ignored experiment directory. Do not upload the directory.

### Corpus and split

* The existing 96 WildChat and 32 OpenAssistant examples were already used during development. Removing duplicate candidates left **93 WildChat and 32 OpenAssistant development cases**. The earlier replay still stands. For WildChat at 512 cl100k_base tokens, recent history kept 46.0% of distinctive words and the previous combined strategy kept 34.2%.
* The new split uses one longest eligible English path per cached OpenAssistant tree. Filters require reviewed, non-deleted, non-synthetic, alternating messages and exclude flagged categories. Each message can have at most 10,000 characters and the final question at most 500. Email and phone patterns are masked. The deduplicator discards later matches at token-shingle Jaccard ≥0.80 on the opening or the whole input. Related paraphrases can escape this heuristic.
* To reach 1,000 unique conversations offline, the holdout includes seven longer paths and **868 short paths** with one earlier question and reply. The answer sample prioritizes the seven longer paths, then takes 93 shuffled short paths with seed 2718. There is no new WildChat holdout. The primary sample is not screened by people for dependence on earlier context. It cannot establish long-range memory performance.
* The scorer holds the final answer separately. The same scoped prior turns, current question, active constraints, model settings and budget go into each pair. IDs derive from the case and turn index. Qwen uses a 4,096-token window, temperature 0.25, repeat penalty 1.08 and seed 2718. The comparison resets the engine for each call and alternates execution order. Model-only mode bypasses direct responses. Separate runs can use `--mode application` to include labeled extraction paths.

### Controls and selection

**Recent** is the longest contiguous suffix of whole messages that fits. **Legacy10** caps the suffix at ten messages. **Current** uses the existing application context path. **Full** counts the complete conversation against the actual model window, reserving 96 output tokens. Out-of-window cases are excluded from paired savings against full. **Adaptive** uses deterministic English intent rules, scoped active facts, latest schedule updates, protected recent references, lexical matches and contiguous excerpts. Summary requests use source-linked extracts from user messages. The optional local encoder is disabled for this study. No hosted retrieval or model judge is involved.

The development sweep tested optional recency reserves of 25%, 50% and 75% at depths 2, 4 and 6. At 512 tokens, 106 of 125 cases qualified for source scoring. The selected 75% / depth 2 configuration retained 45.26% with 401.4 mean input tokens across all cases. Recent retained 45.75% with 317.3 tokens. Disabling routing retained 48.31% with 402.2 tokens. This ablation warrants a new experiment on independent data. The routing rules were kept for targeted corrections and personal lookups. The saved grid also removes recency protection, deduplication, extractive summaries, structured facts, dense search and excerpts individually.

### Reading the numbers

* **Source retention** counts distinctive words reused in the withheld answer, absent from the question and attributable to exactly one earlier message. A hit requires the correct source ID and the word in the selected text. Cases without such words have no score. This run measures rendered Qwen ChatML token IDs. Changes from the older cl100k_base replay include the tokenizer, data and controls.
* **Answer token F1** uses normalized multiset overlap with the held-out text. Valid paraphrases may score poorly. Hallucinations may score well. The 96-token cap can truncate replies. Failed trials have empty answers in the proxy score. Source and answer scores are averaged per eligible case. Pooled results weight cases equally. Paired differences use 2,000 seeded bootstrap draws over conversation groups. Small subgroups are exploratory.
* **Savings** equal 100 × (1 − sum of adaptive input / sum of reference input) over successful matched pairs. Negative values mean more input. An absent denominator remains undefined. Compare full and recent using their separate pair counts. No dollar conversion is implied.
* **Timing** starts with a shared snapshot read and includes prompt preparation, selection, packing and validation. Ranking is nested within selection. Current also calls the original read path. Ten compilation warm-ups precede one-at-a-time trials. The two largest limits cover 125 development cases. The 20, 100 and 1,000 prior-pair scaling runs repeat a fictional workload 100 times each. Nearest-rank p95 requires at least 100 observations. Timings vary with local CPU load.
* The JSON separates cold startup, encoding, model lock wait, generation, completion tokens per second and trial time. Generation time includes prompt processing. Trial time excludes HTTP, disk writes and rendering. No first-token latency was inferred. A local model's reported prompt count must match the compiled count before a generated trial can succeed.

### Independent review

The run writes randomized A/B sheets under `blind/`, with strategy keys in a separate `mapping/` directory. Review each answer against the prior conversation and question. Require the requested facts, correct owners and units, the latest correction, appropriate uncertainty when facts are missing and no unsupported claims. Flag impossible judgments. Append a record to the sheet's `reviewers` list, using a unique review ID per reviewer, then regenerate the aggregate report.

```json
{"reviewer":"r1","choice":"tie","reason":"Both answers contain only the updated time.","A":{"correct":true,"unsupported":false},"B":{"correct":true,"unsupported":false}}
```

Choices are `A`, `B`, `tie` or `unjudgeable`. Vote summaries include double reviews and disagreements. Reviewers should avoid the mapping and unblinded answer files. For a separate objective run, pass `--labels` with a private JSON object keyed by case ID. Each record can define `required` entries with `aliases` and `sources` (event UUID strings), `superseded`, `forbidden` and `unknown`. Build source IDs with `scripts.experiments.event_id(case_key, zero_based_message_index)`. Freeze labels before generating that run. Supply the same `--labels` path to the report command to verify the rubric digest and include correction, stale-source and unknown-answer subgroups in the JSON. Phrase checks cannot catch arbitrary false reasoning. The fictional controls use this same scorer.

