# GraphContext architecture

## Scope

GraphContext is a research runtime for testing graph-guided prompt selection. It
keeps a large logical history in disk-backed pages, selects a bounded working
set for each query, and sends only those pages to an inference engine.

The current implementation focuses on immutable pages, lexical retrieval,
lightweight graph traversal, prompt-budget enforcement, copy-on-write branches,
and measurement. It does not implement arbitrary KV-cache paging or production
serving.

## Motivation

Retrieval systems generally rank chunks independently. This works when a query
directly names every relevant fact, but it can fail when the answer requires a
chain of records. For example:

1. one page identifies the leader of a project;
2. another page records a decision made by that leader; and
3. the query names the project but not the decision maker.

Sending the full history avoids retrieval misses, but increases prefill cost,
latency, and the amount of irrelevant context shown to the model. GraphContext
instead treats prompt construction as a working-set selection problem.

```text
logical history on disk
        │
        ▼
lexical retrieval seeds
        │
        ▼
bounded graph traversal ── shared terms + explicit dependencies
        │
        ▼
connected pages packed under a token budget
        │
        ▼
formatted prompt and model generation
```

## Pages and storage

`ContextPage` is the immutable unit of logical history. A page records:

- stream and logical position;
- page kind or message role;
- SHA-256 content hash;
- source span and token count;
- bounded lexical terms;
- explicit dependencies; and
- optional importance.

Page text is stored in a content-addressed blob. SQLite stores metadata,
full-text search entries, branch manifests, snapshots, and access counters.
Multiple pages with identical content can share a blob.

The runtime maintains a small in-memory map of resident page text. Eviction
removes text from this map but not from backing storage, so a later plan can
fault the page back in.

## Working-set selection

`GraphWorkingSetPolicy` performs five main steps:

1. **Seed selection:** combine lexical overlap with SQLite FTS retrieval scores
   and retain high-confidence, non-mandatory seeds.
2. **Edge construction:** connect explicit dependencies and pages sharing usable
   lexical terms.
3. **Edge weighting:** weight lexical bridges by inverse document frequency and
   suppress numeric-only, very common, and configured stop terms.
4. **Traversal:** run bounded best-first expansion with hop decay, cycle
   prevention, and an expansion limit.
5. **Admission:** add connected path bundles while respecting the remaining raw
   page-token budget.

System pages, the current query, user-pinned pages, and their dependency closure
are mandatory. Planning fails with `WorkingSetOverflow` when mandatory pages
cannot fit.

The selected pages remain in logical order when converted to prompt messages.
The runtime then counts the fully formatted chat prompt. If template framing
pushes it over the physical cap, it replans with a smaller raw-page budget.

Each page receives an explainable decision and score components, including its
seed score, graph score, hop, parent ordinal, edge score, and bridge frequency.
These are available through `GraphContext.last_plan` and structured events.

## Policies

The repository includes several policies for comparison:

- `RetrievalOnlyPolicy`: independent relevance ranking with budget fill;
- `AdaptiveWorkingSetPolicy`: relevance, retrieval, importance, and recency
  baseline;
- `GraphExpansionPolicy`: the budget-filling lexical graph v1 baseline;
- `GraphWorkingSetPolicy`: compact connected graph working set v2;
- `OracleEvidencePolicy`: evaluation-only policy with evidence pinned by the
  runner; and
- `FullContextPolicy`: admits the complete history when it fits.

## Inference engines

The runtime depends on a small `InferenceEngine` protocol covering token
counting, formatted-prompt counting, and generation.

- `MockEngine` provides deterministic, dependency-free tests.
- `MLXEngine` integrates MLX-LM for local Apple Silicon generation and maintains
  a bounded process-local exact-prefix prompt cache.

The selected working set is represented as ordinary prompt messages. Other
local or hosted models can be supported by implementing the same protocol.

## Snapshots and branches

A snapshot records a branch manifest head. Forking it creates a copy-on-write
branch that shares the immutable prefix and can append an independent suffix.
This is useful for isolated policy evaluation and branching agent workflows.

Forks currently share the originating runtime's process-local store connection.
The originating runtime must remain open while its forks are used. There is not
yet a public API for reopening a persisted branch in a new process.

## Observability

Each store writes structured JSONL events to `events.jsonl`. Runtime inspection
and generation metrics include:

- logical, resident, and formatted prompt tokens;
- selected pages and policy decisions;
- page faults and eviction counts;
- prefill and prompt-cache hit tokens;
- SSD bytes read and written;
- planning, first-token, inference, and total latency; and
- MLX active, cache, and peak memory when available.

Reducing selected context can lower prompt prefill work and latency. It does not
reduce the model-weight memory shared by all policies.

## Potential applications

The design is relevant when an application accumulates more context than it
should send on every request, including:

- long-running assistants with multi-session histories;
- coding agents connecting files, commits, issues, and tool traces;
- research agents linking claims, sources, and prior conclusions;
- branching agent or simulation workflows; and
- local inference systems where prefill latency is significant.

Large model context windows do not remove the trade-off: irrelevant tokens
still consume compute and may distract the model.
