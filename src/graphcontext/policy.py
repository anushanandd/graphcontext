from __future__ import annotations

import heapq
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from .page import ContextPage, PageKind
from .store import PageAccess


class WorkingSetOverflow(ValueError):
    """Raised when mandatory context cannot fit within the physical token budget."""


@dataclass(frozen=True, slots=True)
class WorkingSetPlan:
    selected: tuple[ContextPage, ...]
    excluded: tuple[ContextPage, ...]
    scores: Mapping[str, float]
    logical_tokens: int
    resident_tokens: int
    token_budget: int
    decisions: Mapping[str, str] = field(default_factory=dict)
    score_components: Mapping[str, Mapping[str, float]] = field(default_factory=dict)


class ReplacementPolicy(Protocol):
    name: str

    def plan(
        self,
        *,
        pages: Sequence[ContextPage],
        query: str,
        token_budget: int,
        mandatory_page_ids: frozenset[str],
        access: Mapping[str, PageAccess],
        retrieval_scores: Mapping[str, float],
        load_text: Callable[[ContextPage], str],
    ) -> WorkingSetPlan: ...


def _terms(text: str) -> set[str]:
    return {term.lower() for term in re.findall(r"[A-Za-z0-9_]{2,}", text)}


def _dependency_closure(
    by_id: Mapping[str, ContextPage],
    seed_ids: set[str],
) -> set[str]:
    closure = set(seed_ids)
    pending = list(seed_ids)
    while pending:
        page = by_id.get(pending.pop())
        if page is None:
            continue
        for dependency in page.dependencies:
            if dependency in by_id and dependency not in closure:
                closure.add(dependency)
                pending.append(dependency)
    return closure


def _required_ids(
    pages: Sequence[ContextPage],
    mandatory_page_ids: frozenset[str],
) -> tuple[set[str], set[str], set[str]]:
    by_id = {page.id: page for page in pages}
    unknown = set(mandatory_page_ids) - set(by_id)
    if unknown:
        raise KeyError(f"mandatory pages are outside the logical history: {sorted(unknown)}")
    mandatory = _dependency_closure(by_id, set(mandatory_page_ids))
    system = _dependency_closure(
        by_id,
        {page.id for page in pages if page.kind == PageKind.SYSTEM},
    )
    return mandatory | system, mandatory, system


def _decisions(
    pages: Sequence[ContextPage],
    selected_ids: set[str],
    mandatory_ids: set[str],
    system_ids: set[str],
    *,
    selected_reason: str,
) -> dict[str, str]:
    return {
        page.id: (
            "required"
            if page.id in mandatory_ids
            else "system-pinned"
            if page.id in system_ids
            else selected_reason
            if page.id in selected_ids
            else "excluded-by-budget"
        )
        for page in pages
    }


class AdaptiveWorkingSetPolicy:
    """Budget-filling relevance/recency baseline retained for the v1 comparison."""

    name = "adaptive-v0"

    def plan(
        self,
        *,
        pages: Sequence[ContextPage],
        query: str,
        token_budget: int,
        mandatory_page_ids: frozenset[str],
        access: Mapping[str, PageAccess],
        retrieval_scores: Mapping[str, float],
        load_text: Callable[[ContextPage], str],
    ) -> WorkingSetPlan:
        del access, load_text
        if token_budget <= 0:
            raise ValueError("token_budget must be positive")
        if not pages:
            return WorkingSetPlan((), (), {}, 0, 0, token_budget)
        by_id = {page.id: page for page in pages}
        query_terms = _terms(query)
        total_pages = len(pages)
        scores = {
            page.id: (
                0.55
                * len(query_terms.intersection(page.lexical_terms))
                / max(1, len(query_terms))
                + 0.10 * ((index + 1) / total_pages)
                + 0.50 * min(1.0, max(0.0, retrieval_scores.get(page.id, 0.0)))
                + 0.05 * max(0.0, page.importance)
            )
            for index, page in enumerate(pages)
        }
        required_ids, mandatory_ids, system_ids = _required_ids(pages, mandatory_page_ids)
        required_tokens = sum(by_id[page_id].token_count for page_id in required_ids)
        if required_tokens > token_budget:
            raise WorkingSetOverflow("mandatory and system pages exceed the working-set budget")
        selected_ids = set(required_ids)
        remaining = token_budget - required_tokens
        candidates = sorted(
            (page for page in pages if page.id not in selected_ids),
            key=lambda page: (scores[page.id] / page.token_count, page.ordinal),
            reverse=True,
        )
        for page in candidates:
            group_ids = _dependency_closure(by_id, {page.id}) - selected_ids
            group_tokens = sum(by_id[page_id].token_count for page_id in group_ids)
            if group_tokens <= remaining:
                selected_ids.update(group_ids)
                remaining -= group_tokens
        selected = tuple(page for page in pages if page.id in selected_ids)
        return WorkingSetPlan(
            selected=selected,
            excluded=tuple(page for page in pages if page.id not in selected_ids),
            scores=scores,
            logical_tokens=sum(page.token_count for page in pages),
            resident_tokens=sum(page.token_count for page in selected),
            token_budget=token_budget,
            decisions=_decisions(
                pages,
                selected_ids,
                mandatory_ids,
                system_ids,
                selected_reason="admitted-by-adaptive-score",
            ),
        )


class GraphExpansionPolicy:
    """V1 baseline: bounded lexical BFS followed by budget-filling admission."""

    name = "adaptive-graph-v1"

    def __init__(
        self,
        *,
        max_hops: int = 4,
        seed_pages: int = 3,
        max_term_document_frequency: int = 3,
        min_graph_score: float = 0.25,
    ) -> None:
        if min(max_hops, seed_pages, max_term_document_frequency) <= 0:
            raise ValueError("graph expansion parameters must be positive")
        if not 0 < min_graph_score <= 1:
            raise ValueError("min_graph_score must be in (0, 1]")
        self.max_hops = max_hops
        self.seed_pages = seed_pages
        self.max_term_document_frequency = max_term_document_frequency
        self.min_graph_score = min_graph_score
        self._delegate = AdaptiveWorkingSetPolicy()

    def benchmark_config(self) -> dict[str, float | int | str]:
        return {
            "type": "bounded-rare-term-expansion-v1",
            "max_hops": self.max_hops,
            "seed_pages": self.seed_pages,
            "max_term_document_frequency": self.max_term_document_frequency,
            "min_graph_score": self.min_graph_score,
        }

    def plan(
        self,
        *,
        pages: Sequence[ContextPage],
        query: str,
        token_budget: int,
        mandatory_page_ids: frozenset[str],
        access: Mapping[str, PageAccess],
        retrieval_scores: Mapping[str, float],
        load_text: Callable[[ContextPage], str],
    ) -> WorkingSetPlan:
        if not pages:
            return self._delegate.plan(
                pages=pages,
                query=query,
                token_budget=token_budget,
                mandatory_page_ids=mandatory_page_ids,
                access=access,
                retrieval_scores=retrieval_scores,
                load_text=load_text,
            )
        query_terms = _terms(query)
        inverted: dict[str, list[ContextPage]] = {}
        for page in pages:
            for term in page.lexical_terms:
                members = inverted.setdefault(term, [])
                # Retain one overflow sentinel; high-frequency terms are never traversed.
                if len(members) <= self.max_term_document_frequency:
                    members.append(page)
        seed_scores = {
            page.id: retrieval_scores.get(page.id, 0.0)
            + len(query_terms.intersection(page.lexical_terms)) / max(1, len(query_terms))
            for page in pages
        }
        frontier = sorted(
            (page for page in pages if seed_scores[page.id] > 0),
            key=lambda page: (seed_scores[page.id], page.ordinal),
            reverse=True,
        )[: self.seed_pages]
        discovered = {page.id for page in frontier}
        graph_scores: dict[str, float] = {}
        for depth in range(self.max_hops):
            next_frontier: list[ContextPage] = []
            for source in frontier:
                for term in source.lexical_terms:
                    neighbors = inverted.get(term, ())
                    if len(term) < 3 or len(neighbors) > self.max_term_document_frequency:
                        continue
                    for neighbor in neighbors:
                        if neighbor.id == source.id:
                            continue
                        graph_scores[neighbor.id] = max(
                            graph_scores.get(neighbor.id, 0.0),
                            self.min_graph_score,
                            1.0 / (depth + 1),
                        )
                        if neighbor.id not in discovered:
                            discovered.add(neighbor.id)
                            next_frontier.append(neighbor)
            frontier = next_frontier
            if not frontier:
                break
        expanded_scores = {
            page.id: max(retrieval_scores.get(page.id, 0.0), graph_scores.get(page.id, 0.0))
            for page in pages
        }
        plan = self._delegate.plan(
            pages=pages,
            query=query,
            token_budget=token_budget,
            mandatory_page_ids=mandatory_page_ids,
            access=access,
            retrieval_scores=expanded_scores,
            load_text=load_text,
        )
        decisions = dict(plan.decisions)
        selected_ids = {page.id for page in plan.selected}
        for page_id, graph_score in graph_scores.items():
            if page_id in selected_ids and graph_score > retrieval_scores.get(page_id, 0.0):
                decisions[page_id] = "admitted-by-graph-expansion"
        return WorkingSetPlan(
            selected=plan.selected,
            excluded=plan.excluded,
            scores=plan.scores,
            logical_tokens=plan.logical_tokens,
            resident_tokens=plan.resident_tokens,
            token_budget=plan.token_budget,
            decisions=decisions,
        )


_GRAPH_STOP_TERMS = frozenset(
    {
        "and",
        "are",
        "document",
        "for",
        "from",
        "has",
        "only",
        "record",
        "return",
        "session",
        "that",
        "the",
        "this",
        "value",
        "var",
        "with",
    }
)


class GraphWorkingSetPolicy:
    """Predict a compact connected working set from retrieval seeds."""

    name = "graph-working-set-v2"

    def __init__(
        self,
        *,
        max_hops: int = 6,
        seed_pages: int = 8,
        max_expanded_pages: int = 32,
        max_term_document_frequency: int = 32,
        hop_decay: float = 0.9,
        min_unambiguous_path_score: float = 0.25,
        min_seed_score_ratio: float = 0.5,
    ) -> None:
        if min(max_hops, seed_pages, max_expanded_pages, max_term_document_frequency) <= 0:
            raise ValueError("graph working-set integer parameters must be positive")
        if not 0 < hop_decay <= 1:
            raise ValueError("hop_decay must be in (0, 1]")
        if not 0 < min_unambiguous_path_score <= 1:
            raise ValueError("min_unambiguous_path_score must be in (0, 1]")
        if not 0 < min_seed_score_ratio <= 1:
            raise ValueError("min_seed_score_ratio must be in (0, 1]")
        self.max_hops = max_hops
        self.seed_pages = seed_pages
        self.max_expanded_pages = max_expanded_pages
        self.max_term_document_frequency = max_term_document_frequency
        self.hop_decay = hop_decay
        self.min_unambiguous_path_score = min_unambiguous_path_score
        self.min_seed_score_ratio = min_seed_score_ratio

    def benchmark_config(self) -> dict[str, float | int | str]:
        return {
            "type": "best-first-connected-graph-v2",
            "max_hops": self.max_hops,
            "seed_pages": self.seed_pages,
            "max_expanded_pages": self.max_expanded_pages,
            "max_term_document_frequency": self.max_term_document_frequency,
            "hop_decay": self.hop_decay,
            "min_unambiguous_path_score": self.min_unambiguous_path_score,
            "min_seed_score_ratio": self.min_seed_score_ratio,
        }

    @staticmethod
    def _usable_term(term: str) -> bool:
        return len(term) >= 3 and not term.isdigit() and term not in _GRAPH_STOP_TERMS

    def plan(
        self,
        *,
        pages: Sequence[ContextPage],
        query: str,
        token_budget: int,
        mandatory_page_ids: frozenset[str],
        access: Mapping[str, PageAccess],
        retrieval_scores: Mapping[str, float],
        load_text: Callable[[ContextPage], str],
    ) -> WorkingSetPlan:
        del access, load_text
        if token_budget <= 0:
            raise ValueError("token_budget must be positive")
        if not pages:
            return WorkingSetPlan((), (), {}, 0, 0, token_budget)

        by_id = {page.id: page for page in pages}
        required_ids, mandatory_ids, system_ids = _required_ids(pages, mandatory_page_ids)
        query_terms = _terms(query) - _GRAPH_STOP_TERMS
        inverted: dict[str, list[ContextPage]] = {}
        for page in pages:
            for term in page.lexical_terms:
                if self._usable_term(term):
                    members = inverted.setdefault(term, [])
                    # Retain one overflow sentinel; high-frequency terms are never traversed.
                    if len(members) <= self.max_term_document_frequency:
                        members.append(page)

        maximum_retrieval_score = max(
            (
                max(0.0, retrieval_scores.get(page.id, 0.0))
                for page in pages
                if page.id not in required_ids
            ),
            default=0.0,
        )
        raw_seed_scores: dict[str, float] = {}
        for page in pages:
            if page.id in required_ids:
                raw_seed_scores[page.id] = 0.0
                continue
            retrieval = max(0.0, retrieval_scores.get(page.id, 0.0))
            overlap_count = len(query_terms.intersection(page.lexical_terms))
            high_confidence_retrieval = (
                maximum_retrieval_score > 0
                and retrieval >= maximum_retrieval_score * self.min_seed_score_ratio
            )
            raw_seed_scores[page.id] = (
                retrieval + overlap_count / max(1, len(query_terms))
                if overlap_count > 0 or high_confidence_retrieval
                else 0.0
            )
        maximum_seed_score = max(raw_seed_scores.values(), default=0.0)
        base_scores = {
            page_id: score / maximum_seed_score if maximum_seed_score > 0 else 0.0
            for page_id, score in raw_seed_scores.items()
        }
        seed_ids = tuple(
            page.id
            for page in sorted(
                (page for page in pages if base_scores[page.id] > 0),
                key=lambda page: (base_scores[page.id], page.ordinal),
                reverse=True,
            )[: self.seed_pages]
        )

        dependency_neighbors: dict[str, set[str]] = {page.id: set() for page in pages}
        for page in pages:
            for dependency in page.dependencies:
                if dependency in by_id:
                    dependency_neighbors[page.id].add(dependency)
                    dependency_neighbors[dependency].add(page.id)

        best_scores = {page_id: base_scores[page_id] for page_id in seed_ids}
        path_parent: dict[str, str] = {}
        path_hops = {page_id: 0 for page_id in seed_ids}
        path_edge_scores: dict[str, float] = {}
        path_bridge_df: dict[str, int] = {}
        frontier = [
            (-best_scores[page_id], 0, -by_id[page_id].ordinal, page_id) for page_id in seed_ids
        ]
        heapq.heapify(frontier)
        expanded_ids: set[str] = set()
        expanded_frontier: set[str] = set()
        idf_denominator = math.log(len(pages) + 1)

        while frontier:
            negative_score, hops, _, page_id = heapq.heappop(frontier)
            path_score = -negative_score
            if path_score + 1e-12 < best_scores.get(page_id, 0.0):
                continue
            if page_id in expanded_frontier:
                continue
            expanded_frontier.add(page_id)
            if hops >= self.max_hops:
                continue
            source = by_id[page_id]
            neighbor_edges: dict[str, tuple[float, int]] = {
                dependency_id: (1.0, 1)
                for dependency_id in dependency_neighbors[page_id]
            }
            for term in source.lexical_terms:
                members = inverted.get(term, ())
                document_frequency = len(members)
                if (
                    document_frequency < 2
                    or document_frequency > self.max_term_document_frequency
                ):
                    continue
                idf = math.log((len(pages) + 1) / document_frequency) / idf_denominator
                contribution = idf / max(1, document_frequency - 1)
                for neighbor in members:
                    if neighbor.id == page_id:
                        continue
                    previous, previous_df = neighbor_edges.get(
                        neighbor.id,
                        (0.0, document_frequency),
                    )
                    combined = 1.0 - (1.0 - previous) * (1.0 - contribution)
                    neighbor_edges[neighbor.id] = (
                        min(1.0, combined),
                        min(previous_df, document_frequency),
                    )

            for neighbor_id, (edge_score, bridge_df) in neighbor_edges.items():
                candidate_score = path_score * self.hop_decay * edge_score
                if bridge_df <= 2:
                    candidate_score = max(
                        candidate_score,
                        min(path_score, self.min_unambiguous_path_score),
                    )
                ancestor_id = page_id
                creates_cycle = ancestor_id == neighbor_id
                while not creates_cycle and ancestor_id in path_parent:
                    ancestor_id = path_parent[ancestor_id]
                    creates_cycle = ancestor_id == neighbor_id
                if creates_cycle or candidate_score <= best_scores.get(neighbor_id, 0.0) + 1e-12:
                    continue
                if neighbor_id not in seed_ids and neighbor_id not in expanded_ids:
                    if len(expanded_ids) >= self.max_expanded_pages:
                        continue
                    expanded_ids.add(neighbor_id)
                best_scores[neighbor_id] = candidate_score
                path_parent[neighbor_id] = page_id
                path_hops[neighbor_id] = hops + 1
                path_edge_scores[neighbor_id] = edge_score
                path_bridge_df[neighbor_id] = bridge_df
                heapq.heappush(
                    frontier,
                    (-candidate_score, hops + 1, -by_id[neighbor_id].ordinal, neighbor_id),
                )

        graph_scores = {
            page.id: best_scores.get(page.id, 0.0) if page.id in path_parent else 0.0
            for page in pages
        }
        final_scores = {
            page.id: max(base_scores.get(page.id, 0.0), graph_scores[page.id]) for page in pages
        }
        required_tokens = sum(by_id[page_id].token_count for page_id in required_ids)
        if required_tokens > token_budget:
            raise WorkingSetOverflow(
                f"mandatory and system pages need {required_tokens} tokens, "
                f"exceeding the {token_budget}-token working set"
            )

        def connected_closure(candidate_id: str) -> set[str]:
            closure = _dependency_closure(by_id, {candidate_id})
            current = candidate_id
            visited = {current}
            while current in path_parent:
                current = path_parent[current]
                if current in visited:
                    raise RuntimeError("graph traversal produced a cyclic parent path")
                visited.add(current)
                closure.update(_dependency_closure(by_id, {current}))
            return closure

        selected_ids = set(required_ids)
        remaining = token_budget - required_tokens
        candidates = sorted(
            (page for page in pages if page.id not in selected_ids and final_scores[page.id] > 0),
            key=lambda page: (
                final_scores[page.id] / page.token_count,
                final_scores[page.id],
                page.ordinal,
            ),
            reverse=True,
        )
        for page in candidates:
            group_ids = connected_closure(page.id) - selected_ids
            group_tokens = sum(by_id[page_id].token_count for page_id in group_ids)
            if group_tokens <= remaining:
                selected_ids.update(group_ids)
                remaining -= group_tokens

        decisions: dict[str, str] = {}
        for page in pages:
            if page.id in mandatory_ids:
                decisions[page.id] = "required"
            elif page.id in system_ids:
                decisions[page.id] = "system-pinned"
            elif page.id not in selected_ids:
                decisions[page.id] = "excluded-by-graph-budget"
            elif page.id in path_parent:
                decisions[page.id] = "admitted-by-graph-path"
            elif base_scores.get(page.id, 0.0) > 0:
                decisions[page.id] = "admitted-as-retrieval-seed"
            else:
                decisions[page.id] = "admitted-by-dependency"
        score_components = {
            page.id: {
                "seed_score": base_scores.get(page.id, 0.0),
                "graph_score": graph_scores[page.id],
                "final_score": final_scores[page.id],
                "graph_hop": float(path_hops.get(page.id, -1)),
                "graph_parent_ordinal": float(
                    by_id[path_parent[page.id]].ordinal if page.id in path_parent else -1
                ),
                "graph_edge_score": path_edge_scores.get(page.id, 0.0),
                "graph_bridge_document_frequency": float(path_bridge_df.get(page.id, 0)),
            }
            for page in pages
        }
        selected = tuple(page for page in pages if page.id in selected_ids)
        return WorkingSetPlan(
            selected=selected,
            excluded=tuple(page for page in pages if page.id not in selected_ids),
            scores=final_scores,
            logical_tokens=sum(page.token_count for page in pages),
            resident_tokens=sum(page.token_count for page in selected),
            token_budget=token_budget,
            decisions=decisions,
            score_components=score_components,
        )


class RetrievalOnlyPolicy:
    name = "retrieval-only"

    def plan(
        self,
        *,
        pages: Sequence[ContextPage],
        query: str,
        token_budget: int,
        mandatory_page_ids: frozenset[str],
        access: Mapping[str, PageAccess],
        retrieval_scores: Mapping[str, float],
        load_text: Callable[[ContextPage], str],
    ) -> WorkingSetPlan:
        del access, load_text
        if token_budget <= 0:
            raise ValueError("token_budget must be positive")
        by_id = {page.id: page for page in pages}
        required_ids, mandatory_ids, system_ids = _required_ids(pages, mandatory_page_ids)
        required_tokens = sum(by_id[page_id].token_count for page_id in required_ids)
        if required_tokens > token_budget:
            raise WorkingSetOverflow("mandatory pages exceed the retrieval budget")
        query_terms = _terms(query)
        scores = {
            page.id: retrieval_scores.get(page.id, 0.0)
            + len(query_terms.intersection(page.lexical_terms)) / max(1, len(query_terms))
            + max(0.0, page.importance) * 0.05
            for page in pages
        }
        selected_ids = set(required_ids)
        remaining = token_budget - required_tokens
        candidates = sorted(
            (page for page in pages if page.id not in selected_ids),
            key=lambda page: (scores[page.id] / page.token_count, page.ordinal),
            reverse=True,
        )
        for page in candidates:
            group_ids = _dependency_closure(by_id, {page.id}) - selected_ids
            group_tokens = sum(by_id[page_id].token_count for page_id in group_ids)
            if group_tokens <= remaining:
                selected_ids.update(group_ids)
                remaining -= group_tokens
        selected = tuple(page for page in pages if page.id in selected_ids)
        return WorkingSetPlan(
            selected=selected,
            excluded=tuple(page for page in pages if page.id not in selected_ids),
            scores=scores,
            logical_tokens=sum(page.token_count for page in pages),
            resident_tokens=sum(page.token_count for page in selected),
            token_budget=token_budget,
            decisions=_decisions(
                pages,
                selected_ids,
                mandatory_ids,
                system_ids,
                selected_reason="admitted-by-retrieval",
            ),
        )


class OracleEvidencePolicy(RetrievalOnlyPolicy):
    """Evaluation-only retrieval policy whose evidence is pinned by the runner."""

    name = "oracle-evidence"


class FullContextPolicy:
    name = "full-context"

    def plan(
        self,
        *,
        pages: Sequence[ContextPage],
        query: str,
        token_budget: int,
        mandatory_page_ids: frozenset[str],
        access: Mapping[str, PageAccess],
        retrieval_scores: Mapping[str, float],
        load_text: Callable[[ContextPage], str],
    ) -> WorkingSetPlan:
        del query, mandatory_page_ids, access, retrieval_scores, load_text
        logical_tokens = sum(page.token_count for page in pages)
        if token_budget <= 0:
            raise ValueError("token_budget must be positive")
        if logical_tokens > token_budget:
            raise WorkingSetOverflow(
                f"full context needs {logical_tokens} tokens, exceeding {token_budget}"
            )
        return WorkingSetPlan(
            selected=tuple(pages),
            excluded=(),
            scores={page.id: 1.0 for page in pages},
            logical_tokens=logical_tokens,
            resident_tokens=logical_tokens,
            token_budget=token_budget,
            decisions={page.id: "full-context" for page in pages},
        )
