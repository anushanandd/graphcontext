from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graphcontext import (
    AdaptiveWorkingSetPolicy,
    GraphExpansionPolicy,
    GraphWorkingSetPolicy,
    PageKind,
)
from graphcontext.page import ContextPage, SourceSpan

PAGE_TOKENS = 16


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    family: str
    texts: tuple[str, ...]
    evidence: frozenset[int]
    retrieval_scores: dict[int, float]
    query: str
    budget_pages: int
    metadata: dict[str, Any]


def _pages(scenario: Scenario) -> tuple[ContextPage, ...]:
    return tuple(
        ContextPage.create(
            stream_id=scenario.name,
            ordinal=index,
            kind=PageKind.DOCUMENT,
            text=text,
            token_count=PAGE_TOKENS,
            source_span=SourceSpan(0, len(text)),
        )
        for index, text in enumerate(scenario.texts)
    )


def _clean_chain(edges: int, *, budget_pages: int | None = None) -> Scenario:
    texts = ["anchor_zero points bridge_one"]
    for index in range(1, edges):
        texts.append(f"bridge_{index_word(index)} points bridge_{index_word(index + 1)}")
    texts.append(f"bridge_{index_word(edges)} yields answer_omega")
    texts.extend(f"unrelated recent filler_{index}" for index in range(8))
    return Scenario(
        name=f"clean-chain-h{edges}-b{budget_pages or edges + 1}",
        family="clean-chain",
        texts=tuple(texts),
        evidence=frozenset(range(edges + 1)),
        retrieval_scores={0: 1.0},
        query="anchor_zero",
        budget_pages=budget_pages or edges + 1,
        metadata={"edges": edges, "budget_pages": budget_pages or edges + 1},
    )


def _scattered_chain(edges: int, *, seed: int, history_pages: int = 48) -> Scenario:
    generator = random.Random(seed)
    evidence_positions = sorted(generator.sample(range(history_pages), edges + 1))
    texts = [f"unrelated filler_{seed}_{index}" for index in range(history_pages)]
    chain = ["anchor_zero points bridge_one"]
    for index in range(1, edges):
        chain.append(f"bridge_{index_word(index)} points bridge_{index_word(index + 1)}")
    chain.append(f"bridge_{index_word(edges)} yields answer_omega")
    for position, statement in zip(evidence_positions, chain, strict=True):
        texts[position] = statement
    return Scenario(
        name=f"scattered-chain-h{edges}-s{seed}",
        family="scattered-chain",
        texts=tuple(texts),
        evidence=frozenset(evidence_positions),
        retrieval_scores={evidence_positions[0]: 1.0},
        query="anchor_zero",
        budget_pages=edges + 2,
        metadata={
            "edges": edges,
            "seed": seed,
            "evidence_positions": evidence_positions,
        },
    )


def index_word(index: int) -> str:
    words = (
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
    )
    return words[index]


def _collision(extra_neighbors: int) -> Scenario:
    texts = [
        "anchor_collision rare_bridge",
        "rare_bridge contains answer_omega",
    ]
    texts.extend(
        f"rare_bridge appears in unrelated report_{index}" for index in range(extra_neighbors)
    )
    texts.extend(f"unrelated recent filler_{index}" for index in range(6))
    return Scenario(
        name=f"rare-collision-n{extra_neighbors}",
        family="rare-collision",
        texts=tuple(texts),
        evidence=frozenset((0, 1)),
        retrieval_scores={0: 1.0},
        query="anchor_collision",
        budget_pages=2,
        metadata={
            "extra_neighbors": extra_neighbors,
            "budget_pressure": "seed plus one neighbor",
        },
    )


def _seed_cutoff(higher_ranked_seeds: int) -> Scenario:
    texts = ["true_seed bridge_true", "bridge_true contains answer_omega"]
    texts.extend(f"ranked_decoy_{index}" for index in range(higher_ranked_seeds))
    scores = {0: 0.5}
    scores.update({index + 2: 1.0 - index * 0.01 for index in range(higher_ranked_seeds)})
    return Scenario(
        name=f"seed-cutoff-rank{higher_ranked_seeds + 1}",
        family="seed-cutoff",
        texts=tuple(texts),
        evidence=frozenset((0, 1)),
        retrieval_scores=scores,
        query="unmatched_query",
        budget_pages=len(texts),
        metadata={"true_seed_rank": higher_ranked_seeds + 1},
    )


def _paraphrase_gap() -> Scenario:
    return Scenario(
        name="coreference-without-lexical-edge",
        family="lexical-gap",
        texts=(
            "anchor_atlas is led by ariadne",
            "she approved the mercury budget",
            "unrelated recent filler_one",
            "unrelated recent filler_two",
            "unrelated recent filler_three",
        ),
        evidence=frozenset((0, 1)),
        retrieval_scores={0: 1.0},
        query="anchor_atlas",
        budget_pages=2,
        metadata={"relation": "pronoun-coreference"},
    )


def scenarios() -> tuple[Scenario, ...]:
    cases: list[Scenario] = []
    cases.extend(_clean_chain(edges) for edges in (1, 2, 4, 6, 8))
    cases.extend(_clean_chain(4, budget_pages=budget) for budget in range(1, 8))
    cases.extend(_scattered_chain(edges, seed=seed) for edges in (4, 6) for seed in range(11, 21))
    cases.extend(_collision(extra) for extra in range(5))
    cases.extend(_seed_cutoff(higher) for higher in range(6))
    cases.append(_paraphrase_gap())
    return tuple(cases)


def _evaluate(scenario: Scenario, policy: Any, policy_name: str) -> dict[str, Any]:
    pages = _pages(scenario)
    plan = policy.plan(
        pages=pages,
        query=scenario.query,
        token_budget=scenario.budget_pages * PAGE_TOKENS,
        mandatory_page_ids=frozenset(),
        access={},
        retrieval_scores={
            pages[index].id: score for index, score in scenario.retrieval_scores.items()
        },
        load_text=lambda page: scenario.texts[page.ordinal],
    )
    selected = {page.ordinal for page in plan.selected}
    graph_selected = {
        page.ordinal
        for page in pages
        if plan.decisions.get(page.id) in {"admitted-by-graph-expansion", "admitted-by-graph-path"}
    }
    evidence_selected = selected.intersection(scenario.evidence)
    graph_evidence = graph_selected.intersection(scenario.evidence)
    expansion_targets = scenario.evidence - set(scenario.retrieval_scores)
    expanded_targets = graph_selected.intersection(expansion_targets)
    return {
        "scenario": scenario.name,
        "family": scenario.family,
        "metadata": scenario.metadata,
        "policy": policy_name,
        "selected": sorted(selected),
        "graph_selected": sorted(graph_selected),
        "resident_pages": len(selected),
        "evidence_pages": len(scenario.evidence),
        "evidence_recall": len(evidence_selected) / len(scenario.evidence),
        "strict_evidence_recall": evidence_selected == scenario.evidence,
        "expansion_target_recall": (
            len(expanded_targets) / len(expansion_targets) if expansion_targets else None
        ),
        "strict_expansion_target_recall": (
            expanded_targets == expansion_targets if expansion_targets else None
        ),
        "graph_precision": (len(graph_evidence) / len(graph_selected) if graph_selected else None),
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    policies = sorted({str(row["policy"]) for row in rows})
    families = sorted({str(row["family"]) for row in rows})
    for policy in policies:
        policy_rows = [row for row in rows if row["policy"] == policy]
        summary[policy] = {
            "overall_mean_evidence_recall": sum(
                float(row["evidence_recall"]) for row in policy_rows
            )
            / len(policy_rows),
            "overall_strict_success_rate": sum(
                bool(row["strict_evidence_recall"]) for row in policy_rows
            )
            / len(policy_rows),
            "overall_mean_expansion_target_recall": sum(
                float(row["expansion_target_recall"])
                for row in policy_rows
                if row["expansion_target_recall"] is not None
            )
            / sum(row["expansion_target_recall"] is not None for row in policy_rows),
            "overall_mean_resident_pages": sum(int(row["resident_pages"]) for row in policy_rows)
            / len(policy_rows),
            "families": {},
        }
        for family in families:
            family_rows = [row for row in policy_rows if row["family"] == family]
            summary[policy]["families"][family] = {
                "cases": len(family_rows),
                "mean_evidence_recall": sum(float(row["evidence_recall"]) for row in family_rows)
                / len(family_rows),
                "strict_success_rate": sum(
                    bool(row["strict_evidence_recall"]) for row in family_rows
                )
                / len(family_rows),
                "mean_expansion_target_recall": sum(
                    float(row["expansion_target_recall"])
                    for row in family_rows
                    if row["expansion_target_recall"] is not None
                )
                / sum(row["expansion_target_recall"] is not None for row in family_rows),
                "mean_resident_pages": sum(int(row["resident_pages"]) for row in family_rows)
                / len(family_rows),
                "mean_graph_precision_when_expanded": (
                    sum(
                        float(row["graph_precision"])
                        for row in family_rows
                        if row["graph_precision"] is not None
                    )
                    / sum(row["graph_precision"] is not None for row in family_rows)
                    if any(row["graph_precision"] is not None for row in family_rows)
                    else None
                ),
            }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Characterize GraphContext policies without model variance"
    )
    parser.add_argument(
        "--output",
        default="benchmarks/results/graph_policy_stress_v2.json",
    )
    args = parser.parse_args()
    policies = [("adaptive-v0", AdaptiveWorkingSetPolicy())]
    policies.extend(
        (f"graph-h{hops}", GraphExpansionPolicy(max_hops=hops)) for hops in (1, 2, 4, 8)
    )
    policies.append(("graph-working-set-v2", GraphWorkingSetPolicy(max_hops=8)))
    started = time.perf_counter()
    rows = [
        _evaluate(scenario, policy, policy_name)
        for scenario in scenarios()
        for policy_name, policy in policies
    ]
    payload = {
        "schema_version": 1,
        "method": (
            "deterministic policy-level characterization with fixed 16-token pages and "
            "controlled retrieval seeds"
        ),
        "limitations": (
            "isolates working-set selection; it does not measure downstream model reasoning"
        ),
        "duration_seconds": time.perf_counter() - started,
        "scenario_count": len(scenarios()),
        "row_count": len(rows),
        "policy_configuration": {
            name: (
                policy.benchmark_config()
                if hasattr(policy, "benchmark_config")
                else {"type": type(policy).__name__}
            )
            for name, policy in policies
        },
        "summary": _summarize(rows),
        "rows": rows,
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(f"{rendered}\n", encoding="utf-8")
    print(f"Wrote {len(rows)} policy rows across {len(scenarios())} scenarios to {output}")
    for name, values in payload["summary"].items():
        print(
            f"{name}: recall={values['overall_mean_evidence_recall']:.3f}, "
            f"strict={values['overall_strict_success_rate']:.3f}, "
            f"resident_pages={values['overall_mean_resident_pages']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
