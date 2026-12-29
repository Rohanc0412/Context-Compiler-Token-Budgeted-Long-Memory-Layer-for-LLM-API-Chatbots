# How a local reply is built

```mermaid
sequenceDiagram
    participant UI as Browser
    participant API as FastAPI on loopback
    participant DB as SQLite
    participant CC as Context compiler
    participant CPU as Qwen CPU
    UI->>API: Follow-up, chat ID and budget
    API->>API: Admit one request or queue up to four
    API->>DB: Check owner, memory, visibility and epoch
    alt Read-only comparison
        DB-->>API: Snapshot of visible turns and active facts
        loop Recent then selected challenger
            API->>CC: Same snapshot and question
            CC->>CC: Rank, pack, recount ChatML
            CC->>CPU: Budgeted input with fixed seed
            CPU-->>API: Answer and actual token counts
        end
        API->>DB: Check epoch and digest again
        API-->>UI: Masked pair or stale-result error
    else Ordinary chat
        API->>CC: Current policy or opt-in selector
        CC-->>API: Input, evidence and trace
        API->>CPU: Generate if no direct reply
        API->>DB: Check epoch, retry key and commit atomically
        API-->>UI: One saved reply
    end
```

**Boundary conditions.** Comparison requires memory enabled and never commits turns or traces. Temporary chat uses only its question and leaves no saved exchange. Samples use fictional history. Direct answers for tasks and profile summaries can bypass generation in ordinary chat. Paired evaluation always runs the model for both arms. Active constraints and the full query have first claim on the 4,096-token model window. An impossible minimum prompt is rejected before inference.

**Selection.** Recent is a contiguous suffix of complete messages. V1 combines typed facts and lexical retrieval with a recency reserve. V2 keeps compact eligible conversations together, distinguishes editing a reply from asking for a personal fact, and uses sentence boundaries for excerpts. A direct question about current state should see the latest applicable user evidence. A larger window can include both obsolete and corrected facts, so window size alone cannot decide which is current. The launcher disables external model providers. A pinned local encoder is optional and was disabled for the CPU comparisons.

**Serving.** One local process admits at most one active chat or comparison and four waiters. The shared deadline is 180 seconds. A busy response carries retry guidance. A disconnected queued request releases its place. A running native generation can finish before cancellation is observed. A deadline is checked again before a chat write. Keep the same idempotency key across retries. SQLite is a single-user demonstration store. PostgreSQL, pgvector and Redis have separate integration checks, outside the timed Qwen path. Avoid exposing this unauthenticated launcher on a public interface.

**Reproduction.** [Local runbook](local-release.md) · [Study protocol](studies/v2/protocol.md) · [Failure cases](failure-gallery.md)
