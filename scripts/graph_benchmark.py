from __future__ import annotations

import argparse
import json
from pathlib import Path

from graphcontext import (
    BenchmarkPolicy,
    BenchmarkRunConfig,
    BenchmarkRunner,
    GraphExpansionPolicy,
    GraphWorkingSetPolicy,
    MLXEngine,
    OracleEvidencePolicy,
    RetrievalOnlyPolicy,
    RulerStringMatchScorer,
    generate_ruler_variable_tracking,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the focused retrieval-versus-graph GraphContext prototype benchmark"
    )
    parser.add_argument(
        "--model",
        default="mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
    )
    parser.add_argument("--hops", default="1,2,4,6")
    parser.add_argument("--samples-per-hop", type=int, default=3)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--history-records", type=int, default=64)
    parser.add_argument("--working-set-tokens", type=int, default=512)
    parser.add_argument("--page-tokens", type=int, default=64)
    parser.add_argument("--max-output-tokens", type=int, default=64)
    parser.add_argument("--store", default=".graphcontext-graph-benchmark")
    parser.add_argument(
        "--output",
        default="benchmarks/results/graph_prototype_8b_v2.json",
    )
    args = parser.parse_args()
    hop_counts = tuple(int(value) for value in args.hops.split(","))
    if (
        not hop_counts
        or min(hop_counts) <= 0
        or args.samples_per_hop <= 0
        or args.history_records <= 0
    ):
        raise ValueError("hop counts, samples, and history size must be positive")

    examples = tuple(
        example
        for hops in hop_counts
        for example in generate_ruler_variable_tracking(
            num_samples=args.samples_per_hop,
            history_records=args.history_records,
            num_hops=hops,
            distractor_chains=1,
            seed=args.seed + hops,
        )
    )
    maximum_hops = max(hop_counts)
    policies = (
        BenchmarkPolicy("retrieval-only", RetrievalOnlyPolicy()),
        BenchmarkPolicy(
            "lexical-graph-v1",
            GraphExpansionPolicy(max_hops=maximum_hops),
        ),
        BenchmarkPolicy(
            "graph-working-set-v2",
            GraphWorkingSetPolicy(max_hops=maximum_hops),
        ),
        BenchmarkPolicy(
            "oracle-evidence",
            OracleEvidencePolicy(),
            oracle_evidence=True,
        ),
    )
    result = BenchmarkRunner(
        engine=MLXEngine(args.model),
        policies=policies,
        config=BenchmarkRunConfig(
            working_set_tokens=args.working_set_tokens,
            page_tokens=args.page_tokens,
            max_output_tokens=args.max_output_tokens,
            policy_order_seed=args.seed,
        ),
        scorer=RulerStringMatchScorer(),
    ).run(examples, storage_path=args.store)
    result["benchmark_design"] = {
        "primary_claim": (
            "graph-guided connected working sets improve variable-chain quality and active-token "
            "efficiency over retrieval-only under one prompt budget"
        ),
        "compatibility": "RULER variable-tracking semantics and scoring",
        "official_benchmark_claim": False,
        "hop_counts": list(hop_counts),
        "samples_per_hop": args.samples_per_hop,
    }
    rendered = json.dumps(result, indent=2, sort_keys=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(f"{rendered}\n", encoding="utf-8")
    print(f"Wrote {result['example_count']} MLX evaluations to {output}")
    for name, values in result["policies"].items():
        print(
            f"{name}: quality={values['quality_score']:.3f}, "
            f"evidence={values['evidence_recall_all']:.3f}, "
            f"active_tokens={values['mean_active_prompt_tokens']:.1f}, "
            f"latency={values['mean_latency_seconds']:.3f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
