from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from .page import ContextPage

_SEARCH_STOP_TERMS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "for",
        "from",
        "in",
        "is",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    }
)


@dataclass(frozen=True, slots=True)
class PageAccess:
    access_count: int = 0
    refault_count: int = 0
    eviction_count: int = 0
    last_access: float = 0.0


@dataclass(frozen=True, slots=True)
class StoreIO:
    bytes_read: int
    bytes_written: int


class ContextStore:
    """SQLite page table plus immutable content-addressed backing blobs."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.blob_root = self.root / "blobs"
        self.blob_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._bytes_read = 0
        self._bytes_written = 0
        self._closed = False
        self._conn = sqlite3.connect(self.root / "metadata.sqlite3", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._create_schema()
        self._fts_available = self._create_search_index()

    def _create_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS pages (
                id TEXT PRIMARY KEY,
                record_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS manifests (
                id TEXT PRIMARY KEY,
                parent_id TEXT REFERENCES manifests(id),
                page_id TEXT NOT NULL REFERENCES pages(id),
                length INTEGER NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS branches (
                id TEXT PRIMARY KEY,
                head_manifest_id TEXT REFERENCES manifests(id),
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS snapshots (
                id TEXT PRIMARY KEY,
                source_branch_id TEXT NOT NULL REFERENCES branches(id),
                head_manifest_id TEXT REFERENCES manifests(id),
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS page_access (
                page_id TEXT PRIMARY KEY REFERENCES pages(id),
                access_count INTEGER NOT NULL DEFAULT 0,
                refault_count INTEGER NOT NULL DEFAULT 0,
                eviction_count INTEGER NOT NULL DEFAULT 0,
                last_access REAL NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS manifests_parent_idx ON manifests(parent_id);
            """
        )
        self._conn.commit()

    def _create_search_index(self) -> bool:
        try:
            self._conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS page_fts USING fts5(page_id UNINDEXED, content)"
            )
            self._conn.commit()
            return True
        except sqlite3.OperationalError:
            return False

    @property
    def fts_available(self) -> bool:
        return self._fts_available

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __del__(self) -> None:
        with suppress(AttributeError, sqlite3.Error):
            self.close()

    def io_counters(self) -> StoreIO:
        with self._lock:
            return StoreIO(self._bytes_read, self._bytes_written)

    def _blob_path(self, content_hash: str) -> Path:
        return self.blob_root / content_hash[:2] / f"{content_hash}.blob"

    def _put_blob(self, content_hash: str, text: str) -> None:
        target = self._blob_path(content_hash)
        if target.exists():
            return
        payload = text.encode("utf-8")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
        temporary.write_bytes(payload)
        try:
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        self._bytes_written += len(payload)

    def read_text(self, page_or_id: ContextPage | str) -> str:
        page = page_or_id if isinstance(page_or_id, ContextPage) else self.get_page(page_or_id)
        payload = self._blob_path(page.content_hash).read_bytes()
        if sha256(payload).hexdigest() != page.content_hash:
            raise OSError(f"backing blob failed integrity check for page {page.id}")
        with self._lock:
            self._bytes_read += len(payload)
        return payload.decode("utf-8")

    def create_branch(self, head_manifest_id: str | None = None) -> str:
        branch_id = uuid4().hex
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO branches(id, head_manifest_id, created_at) VALUES (?, ?, ?)",
                (branch_id, head_manifest_id, time.time()),
            )
        return branch_id

    def branch_head(self, branch_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT head_manifest_id FROM branches WHERE id = ?", (branch_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"unknown branch: {branch_id}")
        return row["head_manifest_id"]

    def branch_length(self, branch_id: str) -> int:
        head = self.branch_head(branch_id)
        if head is None:
            return 0
        with self._lock:
            row = self._conn.execute(
                "SELECT length FROM manifests WHERE id = ?", (head,)
            ).fetchone()
        if row is None:
            raise RuntimeError(f"branch {branch_id} has a dangling manifest head")
        return int(row["length"])

    def append_pages(self, branch_id: str, writes: Iterable[tuple[ContextPage, str]]) -> None:
        buffered = list(writes)
        if not buffered:
            return
        with self._lock:
            for page, text in buffered:
                self._put_blob(page.content_hash, text)
            with self._conn:
                row = self._conn.execute(
                    "SELECT head_manifest_id FROM branches WHERE id = ?", (branch_id,)
                ).fetchone()
                if row is None:
                    raise KeyError(f"unknown branch: {branch_id}")
                parent = row["head_manifest_id"]
                length = 0
                if parent is not None:
                    length_row = self._conn.execute(
                        "SELECT length FROM manifests WHERE id = ?", (parent,)
                    ).fetchone()
                    if length_row is None:
                        raise RuntimeError("dangling branch manifest")
                    length = int(length_row["length"])
                for page, text in buffered:
                    self._conn.execute(
                        "INSERT OR IGNORE INTO pages(id, record_json) VALUES (?, ?)",
                        (page.id, json.dumps(page.to_record(), sort_keys=True)),
                    )
                    self._conn.execute(
                        "INSERT OR IGNORE INTO page_access(page_id) VALUES (?)", (page.id,)
                    )
                    if self._fts_available:
                        self._conn.execute("DELETE FROM page_fts WHERE page_id = ?", (page.id,))
                        self._conn.execute(
                            "INSERT INTO page_fts(page_id, content) VALUES (?, ?)",
                            (page.id, text),
                        )
                    manifest_id = uuid4().hex
                    length += 1
                    self._conn.execute(
                        """
                        INSERT INTO manifests(id, parent_id, page_id, length, created_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (manifest_id, parent, page.id, length, time.time()),
                    )
                    parent = manifest_id
                self._conn.execute(
                    "UPDATE branches SET head_manifest_id = ? WHERE id = ?",
                    (parent, branch_id),
                )

    @staticmethod
    def _fts_query(query: str) -> str:
        terms = [
            term
            for term in re.findall(r"[A-Za-z0-9_]{2,}", query.lower())
            if term not in _SEARCH_STOP_TERMS
        ]
        return " OR ".join(f'"{term}"' for term in dict.fromkeys(terms))

    def search_pages(self, query: str, *, limit: int = 64) -> dict[str, float]:
        if not self._fts_available or limit <= 0:
            return {}
        fts_query = self._fts_query(query)
        if not fts_query:
            return {}
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT page_id, bm25(page_fts) AS rank
                FROM page_fts
                WHERE page_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
        return {str(row["page_id"]): 1.0 / (index + 1) for index, row in enumerate(rows)}

    def get_page(self, page_id: str) -> ContextPage:
        with self._lock:
            row = self._conn.execute(
                "SELECT record_json FROM pages WHERE id = ?", (page_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"unknown page: {page_id}")
        return ContextPage.from_record(json.loads(row["record_json"]))

    def branch_pages(self, branch_id: str) -> list[ContextPage]:
        head = self.branch_head(branch_id)
        if head is None:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                WITH RECURSIVE lineage(id, parent_id, page_id, length) AS (
                    SELECT id, parent_id, page_id, length
                    FROM manifests
                    WHERE id = ?
                    UNION ALL
                    SELECT parent.id, parent.parent_id, parent.page_id, parent.length
                    FROM manifests AS parent
                    JOIN lineage AS child ON parent.id = child.parent_id
                )
                SELECT pages.record_json, lineage.length
                FROM lineage
                JOIN pages ON pages.id = lineage.page_id
                ORDER BY lineage.length
                """,
                (head,),
            ).fetchall()
        if not rows or len(rows) != int(rows[-1]["length"]):
            raise RuntimeError(f"dangling manifest: {head}")
        return [ContextPage.from_record(json.loads(row["record_json"])) for row in rows]

    def create_snapshot(self, branch_id: str) -> str:
        snapshot_id = uuid4().hex
        head = self.branch_head(branch_id)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO snapshots(id, source_branch_id, head_manifest_id, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (snapshot_id, branch_id, head, time.time()),
            )
        return snapshot_id

    def fork_snapshot(self, snapshot_id: str) -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT head_manifest_id FROM snapshots WHERE id = ?", (snapshot_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"unknown snapshot: {snapshot_id}")
        return self.create_branch(row["head_manifest_id"])

    def access_for(self, page_ids: Iterable[str]) -> dict[str, PageAccess]:
        ids = list(page_ids)
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT page_id, access_count, refault_count, eviction_count, last_access
                FROM page_access WHERE page_id IN ({placeholders})
                """,
                ids,
            ).fetchall()
        return {
            str(row["page_id"]): PageAccess(
                access_count=int(row["access_count"]),
                refault_count=int(row["refault_count"]),
                eviction_count=int(row["eviction_count"]),
                last_access=float(row["last_access"]),
            )
            for row in rows
        }

    def record_access(self, page_id: str, *, refault: bool = False) -> None:
        self.record_accesses((page_id,), refault_page_ids=(page_id,) if refault else ())

    def record_accesses(
        self,
        page_ids: Iterable[str],
        *,
        refault_page_ids: Iterable[str] = (),
    ) -> None:
        ids = list(dict.fromkeys(page_ids))
        if not ids:
            return
        refaults = set(refault_page_ids)
        accessed_at = time.time()
        with self._lock, self._conn:
            self._conn.executemany(
                """
                UPDATE page_access
                SET access_count = access_count + 1,
                    refault_count = refault_count + ?,
                    last_access = ?
                WHERE page_id = ?
                """,
                ((int(page_id in refaults), accessed_at, page_id) for page_id in ids),
            )

    def record_evictions(self, page_ids: Iterable[str]) -> None:
        ids = list(dict.fromkeys(page_ids))
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        with self._lock, self._conn:
            self._conn.execute(
                f"""
                UPDATE page_access SET eviction_count = eviction_count + 1
                WHERE page_id IN ({placeholders})
                """,
                ids,
            )

    def reset_access(self, page_ids: Iterable[str]) -> None:
        ids = list(page_ids)
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        with self._lock, self._conn:
            self._conn.execute(
                f"""
                UPDATE page_access
                SET access_count = 0, refault_count = 0, eviction_count = 0, last_access = 0
                WHERE page_id IN ({placeholders})
                """,
                ids,
            )
