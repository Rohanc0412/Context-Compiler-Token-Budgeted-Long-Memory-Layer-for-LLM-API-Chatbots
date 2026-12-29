# Local comparison walkthrough

* 0:00 — A long conversation can exceed the available prompt. Which messages should stay?
* 0:08 — The first message names the launch. Later messages discuss workshop supplies.
* 0:16 — Both strategies get 256 input tokens and the same local Qwen model.
* 0:25 — Compare the replies. Can either one recover the name Periwinkle?
* 0:36 — Open the evidence. The selection is traceable to an earlier user message.
* 0:46 — Now change a meeting from Friday in Bristol to Tuesday in York.
* 0:55 — Inspect both replies. Seeing two different dates can make a correction harder to follow.
* 1:05 — A limitation appeared in development. V2 kept 72 of 100 previous replies intact. Recent kept 89.
* 1:16 — Reference overlap measures shared words. Independent judgment is still needed for correctness.
* 1:27 — These controlled cases test corrections, missing facts and distant recall separately.
* 1:36 — Queueing adds latency. This is a single-machine load test with short outputs.
* 1:46 — The current policy stays enabled. Use Compare to inspect v2 without saving either reply.
