# Evaluation protocol

## Research question

Can a graph-guided selector retain all evidence needed for multi-hop variable
tracking while using fewer physical prompt tokens than retrieval-only or a
budget-filling lexical graph policy?

## Reference experiment

- Model: `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit`
- Backend: MLX-LM with greedy decoding
- Machine class: Apple Silicon with 32 GB unified memory
- Examples: 12 total; three each at 1, 2, 4, and 6 relation hops
- Logical history: 64 records and one distractor chain per example
- Physical cap: 512 fully formatted prompt tokens
- Output cap: 64 tokens

Policies receive identical immutable histories. Before each policy generation,
the runner resets the model prompt cache and page-access counters. Policy order
is deterministically shuffled and rotated across examples. Evidence labels are
used only by the oracle and by post-hoc scoring.

## Metrics

- task quality: mean case-insensitive recall over expected variable names;
- strict evidence recall: fraction of examples with every annotated evidence
  session in the selected working set;
- active tokens: fully formatted model input tokens;
- resident tokens: raw selected page tokens before chat-template framing;
- prefill and cache-hit tokens;
- page faults and SSD bytes;
- total latency and time to first token;
- MLX active, cache, and peak memory.

## Current result

| Policy | Quality | Strict evidence | Active tokens | Latency |
| --- | ---: | ---: | ---: | ---: |
| Retrieval only | 0.294 | 0.00 | 491 | 3.34 s |
| Lexical graph v1 | 1.000 | 1.00 | 497 | 3.66 s |
| Graph working set v2 | 1.000 | 1.00 | 216 | 2.49 s |
| Evidence oracle | 1.000 | 1.00 | 494 | 3.63 s |

The machine-readable bundle is
[`graph_prototype_8b_v2.json`](../benchmarks/results/graph_prototype_8b_v2.json).

## Policy stress suite

The dependency-free suite contains 44 scenarios and 264 policy rows covering:

- graph depth and insufficient depth;
- adequate and insufficient physical budgets;
- scattered chain positions;
- retrieval seed-rank cutoffs;
- moderately frequent bridge terms;
- numeric/date bridge suppression;
- ambiguous rare-term collisions;
- lexical/coreference gaps.

Graph v2 obtains 0.898 overall mean evidence recall and 0.795 strict success,
matching graph v1 at eight hops while reducing mean residency from 5.30 to 4.75
pages. On scattered chains it selects 6.0 pages versus v1's 7.0, with 1.0
evidence recall. It still fails the coreference case and succeeds in only 20% of
the collision cases. Those failures define the next edge-extraction experiment.

The raw bundle is
[`graph_policy_stress_v2.json`](../benchmarks/results/graph_policy_stress_v2.json).

## Interpretation limits

The result demonstrates that connected graph packing can avoid unrelated
budget fill on a workload with explicit lexical paths. It does not establish
superiority on natural conversation, semantic relations, or long-context
benchmarks. The quality scorer tests reference presence rather than prose
quality, and the sample count is too small for confidence intervals.

Peak unified memory remains near 5 GB for all policies because model weights
dominate this short experiment. The measurable advantage is fewer prompt and
prefill tokens, which reduces latency; it is not a model-memory reduction.

## Reproduction

```bash
./.venv/bin/python scripts/graph_policy_stress.py

./.venv/bin/python scripts/graph_benchmark.py \
  --store /tmp/graphcontext-graph-benchmark \
  --output benchmarks/results/graph_prototype_8b_v2.json
```

Do not compare runs that change the model artifact, tokenizer, chat template,
decoding settings, example seeds, history size, physical cap, or cache-reset
protocol without reporting the change as a separate condition.
