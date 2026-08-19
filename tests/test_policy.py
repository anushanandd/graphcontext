from __future__ import annotations

import unittest

from graphcontext import (
    GraphExpansionPolicy,
    GraphWorkingSetPolicy,
    PageKind,
    RetrievalOnlyPolicy,
)
from graphcontext.page import ContextPage, SourceSpan


def make_pages(
    texts: tuple[str, ...],
    *,
    dependencies: dict[int, tuple[int, ...]] | None = None,
    kinds: dict[int, PageKind] | None = None,
) -> tuple[ContextPage, ...]:
    pages: list[ContextPage] = []
    for index, text in enumerate(texts):
        dependency_ids = tuple(
            pages[target].id for target in (dependencies or {}).get(index, ())
        )
        pages.append(
            ContextPage.create(
                stream_id="test",
                ordinal=index,
                kind=(kinds or {}).get(index, PageKind.DOCUMENT),
                text=text,
                token_count=16,
                source_span=SourceSpan(0, len(text)),
                dependencies=dependency_ids,
            )
        )
    return tuple(pages)


def plan(
    policy: object,
    pages: tuple[ContextPage, ...],
    *,
    query: str,
    retrieval: dict[int, float],
    budget_pages: int,
    mandatory: tuple[int, ...] = (),
):
    return policy.plan(
        pages=pages,
        query=query,
        token_budget=budget_pages * 16,
        mandatory_page_ids=frozenset(pages[index].id for index in mandatory),
        access={},
        retrieval_scores={pages[index].id: score for index, score in retrieval.items()},
        load_text=lambda page: "",
    )


class GraphPolicyTests(unittest.TestCase):
    def test_v2_selects_connected_chain_without_filler(self) -> None:
        pages = make_pages(
            (
                "anchor_zero bridge_one",
                "bridge_one bridge_two",
                "bridge_two answer_omega",
                "unrelated filler_one",
                "unrelated filler_two",
            )
        )
        result = plan(
            GraphWorkingSetPolicy(max_hops=2, seed_pages=1),
            pages,
            query="anchor_zero",
            retrieval={0: 1.0},
            budget_pages=5,
        )
        self.assertEqual({page.ordinal for page in result.selected}, {0, 1, 2})
        self.assertEqual(result.score_components[pages[2].id]["graph_hop"], 2.0)

    def test_v2_follows_explicit_dependency_without_lexical_overlap(self) -> None:
        pages = make_pages(
            ("anchor_atlas is led by ariadne", "she approved the mercury budget"),
            dependencies={1: (0,)},
        )
        result = plan(
            GraphWorkingSetPolicy(seed_pages=1),
            pages,
            query="anchor_atlas",
            retrieval={0: 1.0},
            budget_pages=2,
        )
        self.assertEqual({page.ordinal for page in result.selected}, {0, 1})
        self.assertEqual(result.decisions[pages[1].id], "admitted-by-graph-path")

    def test_v2_expands_seed_ranked_fourth(self) -> None:
        pages = make_pages(
            (
                "true_seed bridge_true",
                "bridge_true answer_omega",
                "decoy_one",
                "decoy_two",
                "decoy_three",
            )
        )
        result = plan(
            GraphWorkingSetPolicy(seed_pages=8),
            pages,
            query="unmatched_query",
            retrieval={0: 0.5, 2: 1.0, 3: 0.9, 4: 0.8},
            budget_pages=5,
        )
        self.assertEqual(result.decisions[pages[1].id], "admitted-by-graph-path")

    def test_v2_softly_weights_moderately_frequent_terms(self) -> None:
        pages = make_pages(
            (
                "anchor_hub shared_hub",
                "shared_hub answer_omega",
                "shared_hub distractor_one",
                "shared_hub distractor_two",
            )
        )
        result = plan(
            GraphWorkingSetPolicy(seed_pages=1),
            pages,
            query="anchor_hub",
            retrieval={0: 1.0},
            budget_pages=4,
        )
        self.assertEqual(
            result.score_components[pages[1].id]["graph_bridge_document_frequency"],
            4.0,
        )

    def test_v2_does_not_use_shared_dates_as_graph_edges(self) -> None:
        pages = make_pages(
            (
                "anchor bridge 2025",
                "bridge answer 2025",
                "unrelated filler_one 2025",
                "unrelated filler_two 2025",
            )
        )
        result = plan(
            GraphWorkingSetPolicy(seed_pages=1),
            pages,
            query="anchor",
            retrieval={0: 1.0},
            budget_pages=4,
        )
        self.assertEqual({page.ordinal for page in result.selected}, {0, 1})

    def test_mandatory_query_does_not_consume_hop_or_seed_threshold(self) -> None:
        pages = make_pages(
            (
                "anchor_zero bridge_one",
                "bridge_one bridge_two",
                "bridge_two answer_omega",
                "anchor_zero",
            ),
            kinds={3: PageKind.USER},
        )
        result = plan(
            GraphWorkingSetPolicy(max_hops=2, seed_pages=2),
            pages,
            query="anchor_zero",
            retrieval={0: 0.4, 3: 1.0},
            budget_pages=4,
            mandatory=(3,),
        )
        self.assertEqual(result.decisions[pages[2].id], "admitted-by-graph-path")
        self.assertEqual(result.score_components[pages[2].id]["graph_hop"], 2.0)

    def test_v2_respects_hop_limit(self) -> None:
        pages = make_pages(
            (
                "anchor_zero bridge_one",
                "bridge_one bridge_two",
                "bridge_two answer_omega",
            )
        )
        result = plan(
            GraphWorkingSetPolicy(max_hops=1, seed_pages=1),
            pages,
            query="anchor_zero",
            retrieval={0: 1.0},
            budget_pages=3,
        )
        self.assertNotIn(pages[2], result.selected)

    def test_v2_respects_connected_bundle_budget(self) -> None:
        pages = make_pages(
            (
                "anchor_zero bridge_one",
                "bridge_one bridge_two",
                "bridge_two answer_omega",
            )
        )
        result = plan(
            GraphWorkingSetPolicy(max_hops=2, seed_pages=1),
            pages,
            query="anchor_zero",
            retrieval={0: 1.0},
            budget_pages=2,
        )
        self.assertLessEqual(result.resident_tokens, 32)
        self.assertNotIn(pages[2], result.selected)

    def test_collision_and_lexical_gap_are_explicit_negative_controls(self) -> None:
        collision = make_pages(
            (
                "anchor_collision rare_bridge",
                "rare_bridge answer_omega",
                "rare_bridge unrelated_one",
                "rare_bridge unrelated_two",
            )
        )
        collision_result = plan(
            GraphWorkingSetPolicy(seed_pages=1),
            collision,
            query="anchor_collision",
            retrieval={0: 1.0},
            budget_pages=2,
        )
        self.assertFalse({collision[0], collision[1]}.issubset(collision_result.selected))

        gap = make_pages(("anchor_atlas ariadne", "she approved mercury"))
        gap_result = plan(
            GraphWorkingSetPolicy(seed_pages=1),
            gap,
            query="anchor_atlas",
            retrieval={0: 1.0},
            budget_pages=2,
        )
        self.assertNotIn(gap[1], gap_result.selected)

    def test_v1_and_retrieval_fill_capacity_while_v2_does_not(self) -> None:
        pages = make_pages(
            ("anchor bridge", "bridge answer", "filler_one", "filler_two", "filler_three")
        )
        v1 = plan(
            GraphExpansionPolicy(max_hops=1),
            pages,
            query="anchor",
            retrieval={0: 1.0},
            budget_pages=5,
        )
        v2 = plan(
            GraphWorkingSetPolicy(max_hops=1, seed_pages=1),
            pages,
            query="anchor",
            retrieval={0: 1.0},
            budget_pages=5,
        )
        retrieval = plan(
            RetrievalOnlyPolicy(),
            pages,
            query="anchor",
            retrieval={0: 1.0},
            budget_pages=5,
        )
        self.assertEqual(len(v1.selected), 5)
        self.assertEqual(len(retrieval.selected), 5)
        self.assertEqual(len(v2.selected), 2)

    def test_invalid_configuration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            GraphWorkingSetPolicy(max_hops=0)
        with self.assertRaises(ValueError):
            GraphWorkingSetPolicy(hop_decay=1.1)


if __name__ == "__main__":
    unittest.main()
