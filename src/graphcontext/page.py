from __future__ import annotations

import json
import re
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from enum import StrEnum
from hashlib import sha256
from typing import Any


class PageKind(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    DOCUMENT = "document"

    @classmethod
    def from_role(cls, role: str) -> PageKind:
        try:
            return cls(role.lower())
        except ValueError as exc:
            raise ValueError(f"unsupported context role: {role!r}") from exc


@dataclass(frozen=True, slots=True)
class SourceSpan:
    char_start: int
    char_end: int

    def __post_init__(self) -> None:
        if self.char_start < 0 or self.char_end < self.char_start:
            raise ValueError("invalid source span")


@dataclass(frozen=True, slots=True)
class ContextPage:
    """Immutable unit of logical history backed by a content-addressed blob."""

    id: str
    stream_id: str
    ordinal: int
    kind: PageKind
    content_hash: str
    source_span: SourceSpan
    text_bytes: int
    token_count: int
    created_at: float
    lexical_terms: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    importance: float = 0.0

    @classmethod
    def create(
        cls,
        *,
        stream_id: str,
        ordinal: int,
        kind: PageKind,
        text: str,
        token_count: int,
        source_span: SourceSpan,
        dependencies: Iterable[str] = (),
        importance: float = 0.0,
    ) -> ContextPage:
        if ordinal < 0:
            raise ValueError("page ordinal cannot be negative")
        encoded = text.encode("utf-8")
        content_hash = sha256(encoded).hexdigest()
        dependency_tuple = tuple(dict.fromkeys(dependencies))
        identity = json.dumps(
            {
                "stream_id": stream_id,
                "ordinal": ordinal,
                "kind": kind.value,
                "content_hash": content_hash,
                "dependencies": dependency_tuple,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return cls(
            id=sha256(identity).hexdigest(),
            stream_id=stream_id,
            ordinal=ordinal,
            kind=kind,
            content_hash=content_hash,
            source_span=source_span,
            text_bytes=len(encoded),
            token_count=max(1, token_count),
            created_at=time.time(),
            lexical_terms=tuple(
                sorted({term.lower() for term in re.findall(r"[A-Za-z0-9_]{2,}", text)})[:128]
            ),
            dependencies=dependency_tuple,
            importance=float(importance),
        )

    def to_record(self) -> dict[str, Any]:
        record = asdict(self)
        record["kind"] = self.kind.value
        record["source_span"] = asdict(self.source_span)
        return record

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> ContextPage:
        return cls(
            id=str(record["id"]),
            stream_id=str(record["stream_id"]),
            ordinal=int(record["ordinal"]),
            kind=PageKind(record["kind"]),
            content_hash=str(record["content_hash"]),
            source_span=SourceSpan(**record["source_span"]),
            text_bytes=int(record["text_bytes"]),
            token_count=int(record["token_count"]),
            created_at=float(record["created_at"]),
            lexical_terms=tuple(record.get("lexical_terms", ())),
            dependencies=tuple(record.get("dependencies", ())),
            importance=float(record.get("importance", 0.0)),
        )


@dataclass(frozen=True, slots=True)
class PromptMessage:
    role: str
    content: str
    page_ids: tuple[str, ...]
