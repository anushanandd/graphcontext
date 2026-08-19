# GraphContext

**Graph-guided context working sets for LLMs.**

GraphContext stores a large logical history in disk-backed pages and selects a
small, connected evidence set for each model call.

```text
history → lexical retrieval → graph traversal → token-budget packing → model
```

## Result

On a controlled 12-example variable-tracking benchmark with a 512-token prompt
cap, the graph working-set policy retained all annotated evidence while using a
smaller prompt than the retrieval-only and budget-filling graph baselines.

| Policy | Quality | Evidence recall | Active tokens | Latency |
| --- | ---: | ---: | ---: | ---: |
| Retrieval only | 0.294 | 0.00 | 491 | 3.34 s |
| Lexical graph v1 | 1.000 | 1.00 | 497 | 3.66 s |
| **Graph working set v2** | **1.000** | **1.00** | **216** | **2.49 s** |
| Evidence oracle | 1.000 | 1.00 | 494 | 3.63 s |

This is a synthetic mechanism result, not an official RULER score or evidence
of superiority on natural workloads. See the [evaluation protocol](docs/EVALUATION.md).

## Install

GraphContext requires Python 3.11 or newer.

```bash
python3 -m venv .venv
./.venv/bin/pip install --upgrade pip
./.venv/bin/pip install -e '.[dev]'
```

For local generation on Apple Silicon, install the optional MLX dependencies:

```bash
./.venv/bin/pip install -e '.[dev,mlx]'
```

## Reproduce

Run the dependency-free policy stress suite:

```bash
./.venv/bin/python scripts/graph_policy_stress.py
```

Run the reference MLX benchmark:

```bash
./.venv/bin/python scripts/graph_benchmark.py \
  --store /tmp/graphcontext-graph-benchmark \
  --output benchmarks/results/graph_prototype_8b_v2.json
```


## License

GraphContext is licensed under the [Apache License 2.0](LICENSE).
