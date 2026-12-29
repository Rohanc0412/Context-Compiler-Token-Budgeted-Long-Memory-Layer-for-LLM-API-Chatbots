# Replaying public conversations

This evaluation tests how much prior wording survives a prompt limit when the user asks a real follow-up. It runs on SQLite with the existing compiler and offline memory rules. It never generates an answer or sends conversation text to a provider.

## Sources and sampling

* [WildChat-1M from the Allen Institute for AI](https://huggingface.co/datasets/allenai/WildChat-1M) provides human–AI conversations. The dataset card lists [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/). The sample uses the first 96 eligible English conversations in training order, excluding rows marked toxic, redacted or truncated. Prior histories had 2–17 user and assistant pairs.
* [OpenAssistant Conversations Dataset 1](https://huggingface.co/datasets/OpenAssistant/oasst1) provides human-written dialogue trees under [Apache 2.0](https://huggingface.co/datasets/OpenAssistant/oasst1/blob/main/LICENSE). The runner takes the longest eligible branch ending with a reply from each ready tree, in file order. It keeps the first 32 eligible conversations. All had two prior pairs. The filter requires English, a positive review and no flags for synthetic or deleted content, personal information, sexual content, hate speech, spam, inappropriate content or violence.

These are convenience samples. The two datasets are reported separately. A conversation needs 6–64 alternating messages, no blank messages, a maximum of 10,000 characters per message and a final user message of at most 500 characters. Repeated opening messages within a sample are skipped. Email and phone patterns are masked. Filtering is incomplete, and the downloaded archives can contain sensitive or offensive text.

The raw OpenAssistant archive and the combined filtered text remain in the ignored .local directory. WildChat metadata such as IP hashes is discarded before sampling. Only summary values, sample indices, revisions, a sample digest and numeric per-trial measurements appear in the [checked-in report](real-results.json). The chat UI reads the grouped results only.

## Measure

1. Set aside the last assistant response. Use the last user message as the query, and ingest only earlier pairs into a fresh database. Only earlier user messages are eligible for structured extraction. One chunk represents each message.
2. Identify distinct alphabetic English words with at least seven letters in the held-out reply that do not occur in the query and occur in exactly one earlier message. Lowercase before matching. The withheld reply is used only for scoring.
3. For each method, measure the fraction of those words retained from their actual source. A selected transcript item or chunk has the complete source text. For a selected structured fact, both its source ID and its own text must match. Rejected prompts score zero on eligible examples.
4. Average these fractions equally across eligible conversations for each dataset, method and budget. Exclude 10 WildChat and 9 OpenAssistant conversations without a qualifying word from this score. They remain in the budget checks.

Across 128 conversations the four strategies and three budgets produced 1,536 compilations with no rejections or budget violations. The budgets count cl100k_base rendered text with 32 output tokens reserved. Local chat uses a different tokenizer. There were 109 scored conversations. The repeated settings are paired conditions.

| Dataset and strategy | 256 tokens | 512 tokens | 1,024 tokens |
|---|---:|---:|---:|
| WildChat · recent history | 26.9% | 46.0% | 73.1% |
| WildChat · recent + facts | 25.8% | 44.9% | 71.9% |
| WildChat · recent + keyword search | 11.7% | 35.1% | 62.4% |
| WildChat · recent + both | 11.5% | 34.2% | 61.8% |
| OpenAssistant · recent history | 18.8% | 70.5% | 94.9% |
| OpenAssistant · recent + facts | 18.8% | 70.5% | 94.9% |
| OpenAssistant · recent + keyword search | 18.8% | 69.4% | 94.9% |
| OpenAssistant · recent + both | 18.8% | 69.4% | 94.9% |

Recent history wins on this WildChat sample. The synthetic benchmark rewards recovery of a specific fact anywhere in long histories. This measure rewards exact wording reused by the original respondent, often in much shorter conversations. Search can displace recent messages and consumes space for chunk identifiers. Exact reuse misses paraphrases, can count incidental words and does not establish whether an answer is correct or useful. No general ranking across datasets follows from these scores.

## Reproduce locally

From the repository root, use Python 3.11 with requirements.txt installed. Only the first command needs the public dataset hosts. The tokenizer may also need to cache its vocabulary on first use. The second command can be rerun offline with the cached sample and tokenizer. The local chat model is unnecessary for this benchmark.

```powershell
.\.venv\Scripts\python.exe -m scripts.local_assets datasets
.\.venv\Scripts\python.exe -m scripts.real_conversations
```

The download script verifies the OpenAssistant snapshot digest and checks the WildChat viewer revision before accepting any page. The pinned dataset revisions are in scripts/local_assets.py. Two offline reruns produced byte-identical reports. To use the built-in benchmark viewer, open **Benchmarks** in the local chat sidebar.
