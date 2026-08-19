from __future__ import annotations

import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self
from uuid import uuid4

from .engine import InferenceEngine, MLXEngine, MockEngine
from .metrics import MetricsRecorder
from .page import ContextPage, PageKind, PromptMessage, SourceSpan
from .policy import GraphWorkingSetPolicy, ReplacementPolicy, WorkingSetOverflow, WorkingSetPlan
from .store import ContextStore


@dataclass(frozen=True, slots=True)
class PageSearchHit:
    page: ContextPage
    score: float
    snippet: str


@dataclass(frozen=True, slots=True)
class GenerationStats:
    logical_tokens: int
    resident_tokens: int
    formatted_prompt_tokens: int
    prefill_tokens: int
    cache_hit_tokens: int
    page_faults: int
    latency_seconds: float
    inference_latency_seconds: float
    time_to_first_token_seconds: float | None
    ssd_bytes_read: int
    ssd_bytes_written: int
    mlx_active_memory: int | None
    mlx_cache_memory: int | None
    mlx_peak_memory: int | None

    def as_dict(self) -> dict[str, int | float | None]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RuntimeInspection:
    branch_id: str
    model_id: str
    logical_pages: int
    logical_tokens: int
    resident_pages: int
    resident_tokens: int
    working_set_tokens: int
    ssd_bytes_read: int
    ssd_bytes_written: int
    event_counts: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class ContextSnapshot:
    id: str
    branch_id: str
    _runtime: GraphContext
    _hot_texts: Mapping[str, str]
    _pages: tuple[ContextPage, ...]

    def fork(self) -> GraphContext:
        return self._runtime._fork(self)


@dataclass(frozen=True, slots=True)
class _PreparedGeneration:
    plan: WorkingSetPlan
    messages: tuple[PromptMessage, ...]
    faulted_page_ids: tuple[str, ...]


class GraphContext:
    """Durable logical context with a graph-predicted physical prompt."""

    def __init__(
        self,
        *,
        model: str | None = None,
        engine: InferenceEngine | None = None,
        working_set_tokens: int = 8192,
        storage_path: str | Path = ".graphcontext",
        policy: ReplacementPolicy | None = None,
        page_tokens: int = 512,
    ) -> None:
        if working_set_tokens <= 0 or page_tokens <= 0:
            raise ValueError("working_set_tokens and page_tokens must be positive")
        if engine is not None and model is not None:
            raise ValueError("pass either model or engine, not both")
        self.engine = engine or (MLXEngine(model) if model else MockEngine())
        self.working_set_tokens = working_set_tokens
        self.page_tokens = page_tokens
        self.policy = policy or GraphWorkingSetPolicy()
        self.store = ContextStore(storage_path)
        self.metrics = MetricsRecorder(Path(storage_path) / "events.jsonl")
        self.branch_id = self.store.create_branch()
        self.stream_id = uuid4().hex
        self._owns_store = True
        self._pages: list[ContextPage] = []
        self._page_ids: set[str] = set()
        self._hot_texts: dict[str, str] = {}
        self._hot_token_counts: dict[str, int] = {}
        self._last_plan: WorkingSetPlan | None = None
        self._last_generation: GenerationStats | None = None
        self.metrics.emit(
            "runtime_created",
            branch_id=self.branch_id,
            model_id=self.engine.model_id,
            working_set_tokens=self.working_set_tokens,
            policy=self.policy.name,
        )

    @property
    def last_plan(self) -> WorkingSetPlan | None:
        return self._last_plan

    @property
    def last_generation(self) -> GenerationStats | None:
        return self._last_generation

    @classmethod
    def _from_shared(cls, parent: GraphContext, snapshot: ContextSnapshot) -> GraphContext:
        child = cls.__new__(cls)
        child.engine = parent.engine
        child.working_set_tokens = parent.working_set_tokens
        child.page_tokens = parent.page_tokens
        child.policy = parent.policy
        child.store = parent.store
        child.metrics = parent.metrics
        child.branch_id = parent.store.fork_snapshot(snapshot.id)
        child.stream_id = parent.stream_id
        child._owns_store = False
        child._pages = list(snapshot._pages)
        child._page_ids = {page.id for page in snapshot._pages}
        child._hot_texts = dict(snapshot._hot_texts)
        child._hot_token_counts = {
            page.id: page.token_count
            for page in snapshot._pages
            if page.id in snapshot._hot_texts
        }
        child._last_plan = None
        child._last_generation = None
        return child

    def _split_text(self, text: str) -> list[tuple[SourceSpan, str]]:
        matches = list(re.finditer(r"\S+", text))
        if not matches:
            return [(SourceSpan(0, len(text)), text)]
        chunks: list[tuple[SourceSpan, str]] = []
        for token_start in range(0, len(matches), self.page_tokens):
            char_start = 0 if token_start == 0 else matches[token_start].start()
            next_token = token_start + self.page_tokens
            char_end = matches[next_token].start() if next_token < len(matches) else len(text)
            chunks.append((SourceSpan(char_start, char_end), text[char_start:char_end]))
        return chunks

    def _trim_hot(self) -> tuple[str, ...]:
        resident = sum(self._hot_token_counts.values())
        evicted: list[str] = []
        while resident > self.working_set_tokens and self._hot_texts:
            page_id = next(iter(self._hot_texts))
            self._hot_texts.pop(page_id)
            resident -= self._hot_token_counts.pop(page_id)
            evicted.append(page_id)
        return tuple(evicted)

    def _record_evictions(self, page_ids: Sequence[str], *, reason: str) -> None:
        if not page_ids:
            return
        self.store.record_evictions(page_ids)
        self.metrics.emit(
            "pages_evicted",
            branch_id=self.branch_id,
            reason=reason,
            page_ids=list(page_ids),
        )

    def append(
        self,
        value: str | Mapping[str, Any],
        *,
        kind: PageKind | str | None = None,
        dependencies: Sequence[str] = (),
        importance: float = 0.0,
    ) -> tuple[str, ...]:
        if isinstance(value, str):
            text = value
            page_kind = PageKind(kind) if kind else PageKind.DOCUMENT
        else:
            text = str(value.get("content", ""))
            page_kind = PageKind.from_role(str(value.get("role", kind or "document")))
        if not text:
            raise ValueError("cannot append empty context")
        missing_dependencies = set(dependencies) - self._page_ids
        if missing_dependencies:
            raise KeyError(
                f"dependencies are not mapped by this branch: {sorted(missing_dependencies)}"
            )
        ordinal = len(self._pages)
        writes = [
            (
                ContextPage.create(
                    stream_id=self.stream_id,
                    ordinal=ordinal + offset,
                    kind=page_kind,
                    text=chunk,
                    token_count=self.engine.count_tokens(chunk),
                    source_span=span,
                    dependencies=dependencies,
                    importance=importance,
                ),
                chunk,
            )
            for offset, (span, chunk) in enumerate(self._split_text(text))
        ]
        self.store.append_pages(self.branch_id, writes)
        self._pages.extend(page for page, _ in writes)
        self._page_ids.update(page.id for page, _ in writes)
        self._hot_texts.update({page.id: chunk for page, chunk in writes})
        self._hot_token_counts.update({page.id: page.token_count for page, _ in writes})
        evicted = self._trim_hot()
        self._record_evictions(evicted, reason="append-capacity")
        self.metrics.emit(
            "pages_appended",
            branch_id=self.branch_id,
            page_ids=[page.id for page, _ in writes],
            kind=page_kind.value,
            tokens=sum(page.token_count for page, _ in writes),
        )
        return tuple(page.id for page, _ in writes)

    def snapshot(self) -> ContextSnapshot:
        started = time.perf_counter()
        snapshot_id = self.store.create_snapshot(self.branch_id)
        self.metrics.emit(
            "snapshot_created",
            branch_id=self.branch_id,
            snapshot_id=snapshot_id,
            latency_seconds=time.perf_counter() - started,
        )
        return ContextSnapshot(
            snapshot_id,
            self.branch_id,
            self,
            dict(self._hot_texts),
            tuple(self._pages),
        )

    def _fork(self, snapshot: ContextSnapshot) -> GraphContext:
        started = time.perf_counter()
        child = self._from_shared(self, snapshot)
        self.metrics.emit(
            "branch_forked",
            source_branch_id=snapshot.branch_id,
            branch_id=child.branch_id,
            snapshot_id=snapshot.id,
            latency_seconds=time.perf_counter() - started,
        )
        return child

    def plan(
        self,
        query: str,
        *,
        mandatory_page_ids: Sequence[str] = (),
        token_budget: int | None = None,
    ) -> WorkingSetPlan:
        pages = self._pages
        retrieval_scores = {
            page_id: score
            for page_id, score in self.store.search_pages(query).items()
            if page_id in self._page_ids
        }
        plan = self.policy.plan(
            pages=pages,
            query=query,
            token_budget=self.working_set_tokens if token_budget is None else token_budget,
            mandatory_page_ids=frozenset(mandatory_page_ids),
            access=self.store.access_for(self._page_ids),
            retrieval_scores=retrieval_scores,
            load_text=self.store.read_text,
        )
        self._last_plan = plan
        return plan

    def search(self, query: str, *, limit: int = 10) -> tuple[PageSearchHit, ...]:
        if limit <= 0:
            return ()
        by_id = {page.id: page for page in self._pages}
        hits: list[PageSearchHit] = []
        for page_id, score in self.store.search_pages(query, limit=max(limit * 4, limit)).items():
            page = by_id.get(page_id)
            if page is None:
                continue
            text = self._hot_texts.get(page_id) or self.store.read_text(page)
            hits.append(PageSearchHit(page, score, " ".join(text.split())[:240]))
            if len(hits) >= limit:
                break
        return tuple(hits)

    def _prepare_generation(
        self,
        query: str,
        mandatory_page_ids: Sequence[str],
        *,
        token_budget: int | None = None,
        attempt: int = 0,
        loaded_texts: dict[str, str] | None = None,
        faulted_page_ids: dict[str, None] | None = None,
    ) -> _PreparedGeneration:
        plan = self.plan(
            query,
            mandatory_page_ids=mandatory_page_ids,
            token_budget=self.working_set_tokens if token_budget is None else token_budget,
        )
        mandatory_ids = set(mandatory_page_ids)
        loaded_texts = {} if loaded_texts is None else loaded_texts
        faulted_page_ids = {} if faulted_page_ids is None else faulted_page_ids
        next_hot: dict[str, str] = {}
        messages: list[PromptMessage] = []
        for page in plan.selected:
            text = self._hot_texts.get(page.id)
            if text is None:
                text = loaded_texts.get(page.id)
                if text is None:
                    text = self.store.read_text(page)
                    loaded_texts[page.id] = text
                    if page.id not in mandatory_ids:
                        faulted_page_ids[page.id] = None
            next_hot[page.id] = text
            messages.append(PromptMessage(page.kind.value, text, (page.id,)))
        formatted_tokens = self.engine.count_prompt_tokens(messages)
        if formatted_tokens > self.working_set_tokens:
            next_budget = plan.token_budget - (formatted_tokens - self.working_set_tokens)
            if attempt >= 7 or next_budget <= 0:
                raise WorkingSetOverflow("formatted prompt cannot fit the working-set budget")
            return self._prepare_generation(
                query,
                mandatory_page_ids,
                token_budget=next_budget,
                attempt=attempt + 1,
                loaded_texts=loaded_texts,
                faulted_page_ids=faulted_page_ids,
            )

        evicted = tuple(page_id for page_id in self._hot_texts if page_id not in next_hot)
        self._hot_texts = next_hot
        self._hot_token_counts = {page.id: page.token_count for page in plan.selected}
        self._record_evictions(evicted, reason="working-set-replacement")
        self.store.record_accesses(
            (page.id for page in plan.selected),
            refault_page_ids=faulted_page_ids,
        )
        self.metrics.emit(
            "working_set_planned",
            branch_id=self.branch_id,
            policy=self.policy.name,
            logical_tokens=plan.logical_tokens,
            resident_tokens=plan.resident_tokens,
            formatted_prompt_tokens=formatted_tokens,
            selected=[
                {
                    "page_id": page.id,
                    "ordinal": page.ordinal,
                    "tokens": page.token_count,
                    "decision": plan.decisions.get(page.id),
                    "score": plan.scores.get(page.id),
                    "score_components": dict(plan.score_components.get(page.id, {})),
                }
                for page in plan.selected
            ],
        )
        return _PreparedGeneration(plan, tuple(messages), tuple(faulted_page_ids))

    def generate(
        self,
        query: str,
        *,
        max_tokens: int = 512,
        pinned_page_ids: Sequence[str] = (),
    ) -> str:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        unknown_pins = set(pinned_page_ids) - self._page_ids
        if unknown_pins:
            raise KeyError(f"cannot pin pages outside branch: {sorted(unknown_pins)}")
        generation_started = time.perf_counter()
        io_before = self.store.io_counters()
        query_page_ids = self.append({"role": "user", "content": query})
        planning_started = time.perf_counter()
        prepared = self._prepare_generation(
            query,
            tuple(dict.fromkeys((*query_page_ids, *pinned_page_ids))),
        )
        planning_seconds = time.perf_counter() - planning_started
        inference_started = time.perf_counter()
        result = self.engine.generate(prepared.messages, max_tokens=max_tokens)
        ttft = (
            inference_started - generation_started + result.time_to_first_token_seconds
            if result.time_to_first_token_seconds is not None
            else None
        )
        response_page_ids = (
            self.append({"role": "assistant", "content": result.text}) if result.text else ()
        )
        io_after = self.store.io_counters()
        memory = self._mlx_memory()
        stats = GenerationStats(
            logical_tokens=prepared.plan.logical_tokens,
            resident_tokens=prepared.plan.resident_tokens,
            formatted_prompt_tokens=result.input_tokens,
            prefill_tokens=result.prefill_tokens,
            cache_hit_tokens=result.cache_hit_tokens,
            page_faults=len(prepared.faulted_page_ids),
            latency_seconds=time.perf_counter() - generation_started,
            inference_latency_seconds=result.latency_seconds,
            time_to_first_token_seconds=ttft,
            ssd_bytes_read=io_after.bytes_read - io_before.bytes_read,
            ssd_bytes_written=io_after.bytes_written - io_before.bytes_written,
            **memory,
        )
        self._last_generation = stats
        self.metrics.emit(
            "generation_completed",
            branch_id=self.branch_id,
            policy=self.policy.name,
            query_page_ids=list(query_page_ids),
            pinned_page_ids=list(pinned_page_ids),
            response_page_ids=list(response_page_ids),
            planning_seconds=planning_seconds,
            **stats.as_dict(),
        )
        return result.text

    def _mlx_memory(self) -> dict[str, int | None]:
        if not isinstance(self.engine, MLXEngine):
            return {
                "mlx_active_memory": None,
                "mlx_cache_memory": None,
                "mlx_peak_memory": None,
            }
        try:
            import mlx.core as mx

            return {
                "mlx_active_memory": int(mx.get_active_memory()),
                "mlx_cache_memory": int(mx.get_cache_memory()),
                "mlx_peak_memory": int(mx.get_peak_memory()),
            }
        except (ImportError, RuntimeError):
            return {
                "mlx_active_memory": None,
                "mlx_cache_memory": None,
                "mlx_peak_memory": None,
            }

    def inspect(self) -> RuntimeInspection:
        pages = self._pages
        by_id = {page.id: page for page in pages}
        resident_ids = [page_id for page_id in self._hot_texts if page_id in by_id]
        io = self.store.io_counters()
        return RuntimeInspection(
            branch_id=self.branch_id,
            model_id=self.engine.model_id,
            logical_pages=len(pages),
            logical_tokens=sum(page.token_count for page in pages),
            resident_pages=len(resident_ids),
            resident_tokens=sum(by_id[page_id].token_count for page_id in resident_ids),
            working_set_tokens=self.working_set_tokens,
            ssd_bytes_read=io.bytes_read,
            ssd_bytes_written=io.bytes_written,
            event_counts=self.metrics.counts(),
        )

    def close(self) -> None:
        if self._owns_store:
            self.store.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
