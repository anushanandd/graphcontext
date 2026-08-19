from __future__ import annotations

import os
import platform
import random
import re
import statistics
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from .engine import InferenceEngine
from .page import PageKind
from .policy import FullContextPolicy, ReplacementPolicy
from .runtime import GraphContext


@dataclass(frozen=True, slots=True)
class BenchmarkTurn:
    role: str
    content: str
    has_answer: bool = False

    def __post_init__(self) -> None:
        if self.role not in {"system", "user", "assistant", "tool", "document"}:
            raise ValueError(f"unsupported benchmark role: {self.role!r}")
        if not self.content:
            raise ValueError("benchmark turns cannot be empty")


@dataclass(frozen=True, slots=True)
class BenchmarkSession:
    id: str
    timestamp: str | None
    turns: tuple[BenchmarkTurn, ...]

    def __post_init__(self) -> None:
        if not self.id or not self.turns:
            raise ValueError("benchmark sessions require an id and at least one turn")


@dataclass(frozen=True, slots=True)
class BenchmarkExample:
    id: str
    suite: str
    task: str
    sessions: tuple[BenchmarkSession, ...]
    question: str
    references: tuple[str, ...]
    evidence_session_ids: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id or not self.suite or not self.task:
            raise ValueError("benchmark id, suite, and task are required")
        if not self.sessions or not self.question or not self.references:
            raise ValueError("benchmark examples require sessions, a question, and references")
        session_ids = [session.id for session in self.sessions]
        if len(session_ids) != len(set(session_ids)):
            raise ValueError("benchmark session ids must be unique")
        missing = set(self.evidence_session_ids) - set(session_ids)
        if missing:
            raise ValueError(f"unknown evidence sessions: {sorted(missing)}")


class AnswerScorer(Protocol):
    name: str

    def score(self, prediction: str, references: Sequence[str]) -> float: ...


class RulerStringMatchScorer:
    """Case-insensitive mean recall over all reference strings."""

    name = "ruler-string-match-all"

    def score(self, prediction: str, references: Sequence[str]) -> float:
        if not references:
            raise ValueError("at least one reference is required")
        lowered = prediction.lower()
        return sum(reference.lower() in lowered for reference in references) / len(references)


@dataclass(frozen=True, slots=True)
class BenchmarkPolicy:
    name: str
    policy: ReplacementPolicy
    oracle_evidence: bool = False


@dataclass(frozen=True, slots=True)
class BenchmarkRunConfig:
    working_set_tokens: int = 512
    page_tokens: int = 64
    max_output_tokens: int = 64
    retrieval_k: int = 10
    policy_order_seed: int = 42
    warmup_engine: bool = True

    def __post_init__(self) -> None:
        for name in (
            "working_set_tokens",
            "page_tokens",
            "max_output_tokens",
            "retrieval_k",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.policy_order_seed < 0:
            raise ValueError("policy_order_seed cannot be negative")


_FILLER_TOPICS = (
    "The maintenance team inspected the northern footbridge before sunrise.",
    "A library volunteer catalogued maps and repaired two worn bindings.",
    "The garden log records mild weather and routine irrigation checks.",
    "A workshop note describes ordinary tools stored in labeled drawers.",
    "The transit report lists uneventful arrivals along the coastal route.",
    "An archive memo summarizes a standard quarterly inventory review.",
)


def _filler_session(example_index: int, record_index: int) -> BenchmarkSession:
    base = _FILLER_TOPICS[(example_index + record_index) % len(_FILLER_TOPICS)]
    return BenchmarkSession(
        id=f"session-{record_index:04d}",
        timestamp=f"2025-01-{record_index % 28 + 1:02d}",
        turns=(BenchmarkTurn("document", f"Record {record_index:04d}. {base}"),),
    )


def _random_variable(rng: random.Random, used: set[str]) -> str:
    while True:
        value = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(5))
        if value not in used:
            used.add(value)
            return value


def generate_ruler_variable_tracking(
    *,
    num_samples: int = 4,
    history_records: int = 128,
    num_hops: int = 4,
    distractor_chains: int = 1,
    seed: int = 43,
) -> tuple[BenchmarkExample, ...]:
    """Generate deterministic page-native tasks with RULER variable semantics."""

    if min(num_samples, history_records, num_hops) <= 0 or distractor_chains < 0:
        raise ValueError("invalid variable-tracking generator dimensions")
    chain_size = num_hops + 1
    statement_count = chain_size * (distractor_chains + 1)
    if statement_count > history_records:
        raise ValueError("history_records must fit all variable assignments")
    rng = random.Random(seed)
    examples: list[BenchmarkExample] = []
    for sample_index in range(num_samples):
        sessions = [_filler_session(sample_index, index) for index in range(history_records)]
        positions = iter(sorted(rng.sample(range(history_records), statement_count)))
        used: set[str] = set()
        target_references: tuple[str, ...] = ()
        target_value = ""
        evidence_ids: list[str] = []
        for chain_index in range(distractor_chains + 1):
            variables = tuple(_random_variable(rng, used) for _ in range(chain_size))
            initial_value = str(rng.randrange(10000, 100000))
            if chain_index == 0:
                target_references = variables
                target_value = initial_value
            statements = [f"VAR {variables[0]} = {initial_value}"]
            statements.extend(
                f"VAR {variables[index]} = VAR {variables[index - 1]}"
                for index in range(1, chain_size)
            )
            for statement in statements:
                position = next(positions)
                session_id = sessions[position].id
                if chain_index == 0:
                    evidence_ids.append(session_id)
                sessions[position] = BenchmarkSession(
                    session_id,
                    sessions[position].timestamp,
                    (BenchmarkTurn("document", statement, has_answer=chain_index == 0),),
                )
        examples.append(
            BenchmarkExample(
                id=f"ruler-variable-h{num_hops}-{sample_index:04d}",
                suite="ruler-compatible",
                task=f"variable_tracking_h{num_hops}",
                sessions=tuple(sessions),
                question=(
                    f"Find every variable assigned the value {target_value} through the assignment "
                    "chains. Return only the variable names."
                ),
                references=target_references,
                evidence_session_ids=tuple(evidence_ids),
                metadata={
                    "generator": "graphcontext-page-native-ruler-v1",
                    "seed": seed,
                    "sample_index": sample_index,
                    "distractor_chains": distractor_chains,
                },
            )
        )
    return tuple(examples)


def _environment_provenance(engine: InferenceEngine) -> dict[str, Any]:
    physical_memory: int | None = None
    try:
        physical_memory = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (OSError, TypeError, ValueError):
        pass
    probe = getattr(engine, "benchmark_provenance", None)
    engine_record = probe() if callable(probe) else {"model_id": engine.model_id}
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "physical_memory_bytes": physical_memory,
        "engine": engine_record,
    }


def _render_turn(session: BenchmarkSession, turn: BenchmarkTurn) -> str:
    return (
        f"[Session {session.id}; date: {session.timestamp or 'unknown'}]\n"
        f"{turn.role.upper()}: {turn.content}"
    )


def _unit_ranking(
    vm: GraphContext,
    question: str,
    page_to_unit: Mapping[str, str],
    *,
    limit: int,
) -> tuple[str, ...]:
    ranked: list[str] = []
    for hit in vm.search(question, limit=max(limit * 8, limit)):
        unit_id = page_to_unit.get(hit.page.id)
        if unit_id is not None and unit_id not in ranked:
            ranked.append(unit_id)
            if len(ranked) >= limit:
                break
    return tuple(ranked)


class BenchmarkRunner:
    """Run identical immutable histories through isolated policy forks."""

    def __init__(
        self,
        *,
        engine: InferenceEngine,
        policies: Sequence[BenchmarkPolicy],
        config: BenchmarkRunConfig | None = None,
        scorer: AnswerScorer | None = None,
    ) -> None:
        if not policies:
            raise ValueError("at least one benchmark policy is required")
        if len({policy.name for policy in policies}) != len(policies):
            raise ValueError("benchmark policy names must be unique")
        self.engine = engine
        self.policies = tuple(policies)
        self.config = config or BenchmarkRunConfig()
        self.scorer = scorer or RulerStringMatchScorer()

    def run(
        self,
        examples: Iterable[BenchmarkExample],
        *,
        storage_path: str | Path,
    ) -> dict[str, Any]:
        selected_examples = tuple(examples)
        if not selected_examples:
            raise ValueError("at least one benchmark example is required")
        run_root = Path(storage_path) / f"evaluation-{uuid4().hex}"
        started = time.perf_counter()
        warmup = getattr(self.engine, "benchmark_warmup", None)
        warmup_seconds = (
            float(warmup()) if self.config.warmup_engine and callable(warmup) else None
        )
        shuffled = list(self.policies)
        random.Random(self.config.policy_order_seed).shuffle(shuffled)
        policy_rows: dict[str, list[dict[str, Any]]] = {
            policy.name: [] for policy in self.policies
        }
        ingestion: list[dict[str, Any]] = []
        execution_orders: list[dict[str, Any]] = []

        for example_index, example in enumerate(selected_examples):
            example_root = run_root / re.sub(r"[^A-Za-z0-9_.-]", "_", example.id)
            root = GraphContext(
                engine=self.engine,
                storage_path=example_root,
                policy=FullContextPolicy(),
                working_set_tokens=2**31 - 1,
                page_tokens=self.config.page_tokens,
            )
            root.append(
                {
                    "role": "system",
                    "content": (
                        "Answer from the supplied memory. Follow the question's output format, "
                        "do not invent missing facts, and keep the answer concise."
                    ),
                }
            )
            session_pages: dict[str, tuple[str, ...]] = {}
            turn_pages: dict[str, tuple[str, ...]] = {}
            page_to_session: dict[str, str] = {}
            page_to_turn: dict[str, str] = {}
            evidence_turn_ids: set[str] = set()
            for session in example.sessions:
                all_session_pages: list[str] = []
                for turn_index, turn in enumerate(session.turns):
                    turn_id = f"{session.id}:{turn_index}"
                    page_ids = root.append(_render_turn(session, turn), kind=PageKind.DOCUMENT)
                    turn_pages[turn_id] = page_ids
                    all_session_pages.extend(page_ids)
                    page_to_session.update({page_id: session.id for page_id in page_ids})
                    page_to_turn.update({page_id: turn_id for page_id in page_ids})
                    if turn.has_answer:
                        evidence_turn_ids.add(turn_id)
                session_pages[session.id] = tuple(all_session_pages)
            checkpoint = root.snapshot()
            root_pages = root.store.branch_pages(root.branch_id)
            logical_tokens = sum(page.token_count for page in root_pages)
            ranked_sessions = _unit_ranking(
                root,
                example.question,
                page_to_session,
                limit=self.config.retrieval_k,
            )
            ranked_turns = _unit_ranking(
                root,
                example.question,
                page_to_turn,
                limit=self.config.retrieval_k,
            )
            evidence = set(example.evidence_session_ids)
            oracle_page_ids = tuple(
                dict.fromkeys(
                    page_id for turn_id in evidence_turn_ids for page_id in turn_pages[turn_id]
                )
            )
            ingestion.append(
                {
                    "example_id": example.id,
                    "sessions": len(example.sessions),
                    "logical_tokens": logical_tokens,
                    "retrieved_session_ids": list(ranked_sessions),
                    "retrieved_turn_ids": list(ranked_turns),
                    "retrieval_evidence_fraction_at_k": (
                        len(evidence.intersection(ranked_sessions)) / len(evidence)
                        if evidence
                        else None
                    ),
                    "retrieval_recall_all_at_k": (
                        evidence.issubset(ranked_sessions) if evidence else None
                    ),
                }
            )

            offset = example_index % len(shuffled)
            ordered_policies = shuffled[offset:] + shuffled[:offset]
            execution_orders.append(
                {"example_id": example.id, "policies": [item.name for item in ordered_policies]}
            )
            for spec in ordered_policies:
                reset_cache = getattr(self.engine, "reset_prompt_cache", None)
                if callable(reset_cache):
                    reset_cache()
                root.store.reset_access(page.id for page in root_pages)
                branch = checkpoint.fork()
                branch.policy = spec.policy
                branch.working_set_tokens = self.config.working_set_tokens
                prediction = branch.generate(
                    example.question,
                    max_tokens=self.config.max_output_tokens,
                    pinned_page_ids=oracle_page_ids if spec.oracle_evidence else (),
                )
                plan = branch.last_plan
                stats = branch.last_generation
                if plan is None or stats is None:
                    raise RuntimeError("generation completed without metrics")
                selected_page_ids = {page.id for page in plan.selected}
                selected_sessions = tuple(
                    session.id
                    for session in example.sessions
                    if selected_page_ids.intersection(session_pages[session.id])
                )
                selected_turns = tuple(
                    turn_id
                    for turn_id, page_ids in turn_pages.items()
                    if selected_page_ids.intersection(page_ids)
                )
                selected_session_set = set(selected_sessions)
                selected_turn_set = set(selected_turns)
                policy_rows[spec.name].append(
                    {
                        "example_id": example.id,
                        "suite": example.suite,
                        "task": example.task,
                        "question": example.question,
                        "references": list(example.references),
                        "prediction": prediction,
                        "quality_score": self.scorer.score(prediction, example.references),
                        "evidence_session_ids": list(example.evidence_session_ids),
                        "selected_session_ids": list(selected_sessions),
                        "evidence_turn_ids": sorted(evidence_turn_ids),
                        "selected_turn_ids": list(selected_turns),
                        "evidence_fraction": (
                            len(evidence.intersection(selected_session_set)) / len(evidence)
                            if evidence
                            else None
                        ),
                        "evidence_recall_all": (
                            evidence.issubset(selected_session_set) if evidence else None
                        ),
                        "evidence_turn_fraction": (
                            len(evidence_turn_ids.intersection(selected_turn_set))
                            / len(evidence_turn_ids)
                            if evidence_turn_ids
                            else None
                        ),
                        "evidence_turn_recall_all": (
                            evidence_turn_ids.issubset(selected_turn_set)
                            if evidence_turn_ids
                            else None
                        ),
                        "logical_tokens": stats.logical_tokens,
                        "active_prompt_tokens": stats.formatted_prompt_tokens,
                        "resident_page_tokens": stats.resident_tokens,
                        "prefill_tokens": stats.prefill_tokens,
                        "cache_hit_tokens": stats.cache_hit_tokens,
                        "page_faults": stats.page_faults,
                        "latency_seconds": stats.latency_seconds,
                        "time_to_first_token_seconds": stats.time_to_first_token_seconds,
                        "peak_memory_bytes": stats.mlx_peak_memory,
                    }
                )
            root.close()

        policies: dict[str, dict[str, Any]] = {}
        for policy_name, rows in policy_rows.items():
            policies[policy_name] = self._summarize_policy(rows)
        retrieval_rows = [row for row in ingestion if row["retrieval_recall_all_at_k"] is not None]
        return {
            "schema_version": 2,
            "timestamp": time.time(),
            "model": self.engine.model_id,
            "provenance": _environment_provenance(self.engine),
            "scorer": self.scorer.name,
            "config": asdict(self.config),
            "example_count": len(selected_examples),
            "tasks": sorted({example.task for example in selected_examples}),
            "duration_seconds": time.perf_counter() - started,
            "warmup_seconds": warmup_seconds,
            "policy_specs": [
                {
                    "name": spec.name,
                    "implementation": type(spec.policy).__name__,
                    "oracle_evidence": spec.oracle_evidence,
                    "configuration": (
                        spec.policy.benchmark_config()
                        if hasattr(spec.policy, "benchmark_config")
                        else {}
                    ),
                }
                for spec in self.policies
            ],
            "policy_execution_orders": execution_orders,
            "ingestion": ingestion,
            "retrieval_recall_all_at_k": (
                statistics.fmean(float(row["retrieval_recall_all_at_k"]) for row in retrieval_rows)
                if retrieval_rows
                else None
            ),
            "policies": policies,
        }

    @staticmethod
    def _summarize_policy(rows: list[dict[str, Any]]) -> dict[str, Any]:
        recall_rows = [row for row in rows if row["evidence_recall_all"] is not None]
        turn_rows = [row for row in rows if row["evidence_turn_recall_all"] is not None]
        result: dict[str, Any] = {
            "examples": rows,
            "quality_score": statistics.fmean(row["quality_score"] for row in rows),
            "evidence_recall_all": statistics.fmean(
                float(row["evidence_recall_all"]) for row in recall_rows
            ),
            "mean_evidence_fraction": statistics.fmean(
                row["evidence_fraction"] for row in recall_rows
            ),
            "evidence_turn_recall_all": statistics.fmean(
                float(row["evidence_turn_recall_all"]) for row in turn_rows
            ),
            "mean_evidence_turn_fraction": statistics.fmean(
                row["evidence_turn_fraction"] for row in turn_rows
            ),
            "mean_active_prompt_tokens": statistics.fmean(
                row["active_prompt_tokens"] for row in rows
            ),
            "mean_prefill_tokens": statistics.fmean(row["prefill_tokens"] for row in rows),
            "mean_latency_seconds": statistics.fmean(row["latency_seconds"] for row in rows),
            "peak_memory_bytes": max((row["peak_memory_bytes"] or 0 for row in rows), default=0),
            "logical_to_active_ratio": statistics.fmean(
                row["logical_tokens"] / row["active_prompt_tokens"] for row in rows
            ),
        }
        task_results: dict[str, dict[str, float | int]] = {}
        for task in sorted({str(row["task"]) for row in rows}):
            selected = [row for row in rows if row["task"] == task]
            task_results[task] = {
                "examples": len(selected),
                "quality_score": statistics.fmean(row["quality_score"] for row in selected),
                "evidence_recall_all": statistics.fmean(
                    float(row["evidence_recall_all"]) for row in selected
                ),
                "mean_active_prompt_tokens": statistics.fmean(
                    row["active_prompt_tokens"] for row in selected
                ),
                "mean_latency_seconds": statistics.fmean(
                    row["latency_seconds"] for row in selected
                ),
            }
        result["tasks"] = task_results
        return result
