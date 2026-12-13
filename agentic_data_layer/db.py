"""SQLite store for documents, extracted parts and text passages, with FTS5 indexes.

One file, shared by the dashboard API (writer) and the MCP server (reader). WAL mode lets
the MCP server read while a document is being processed.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    content_type TEXT,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    storage_uri TEXT NOT NULL,
    status TEXT NOT NULL,            -- queued | processing | done | failed
    progress_done INTEGER NOT NULL DEFAULT 0,
    progress_total INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    document_type TEXT,
    summary TEXT,
    model_id TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS documents_sha ON documents(sha256);

CREATE TABLE IF NOT EXISTS parts (
    id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    part_number TEXT,
    name TEXT NOT NULL,
    description TEXT,
    manufacturer TEXT,
    manufacturer_part_number TEXT,
    quantity REAL,
    unit TEXT,
    attributes TEXT NOT NULL DEFAULT '{}',
    page INTEGER,
    locator TEXT,
    evidence TEXT,
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS parts_doc ON parts(document_id);

CREATE VIRTUAL TABLE IF NOT EXISTS parts_fts USING fts5(
    part_number, name, description, manufacturer, manufacturer_part_number, attributes, numbers,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS passages (
    id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER,
    locator TEXT,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS passages_doc ON passages(document_id);
CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(text, numbers, tokenize = 'unicode61 remove_diacritics 2');
"""

_DOCUMENT_FIELDS = {
    "filename", "content_type", "size_bytes", "sha256", "storage_uri", "status", "progress_done", "progress_total", "error",
    "document_type", "summary", "model_id", "subject", "subject_key", "effective_date", "is_parts_list", "prompt_version",
}

_NON_ALNUM = re.compile(r"[^0-9a-z]+")
_CODE_LIKE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-_./#]*\d[A-Za-z0-9\-_./#]*|[A-Za-z0-9\-_./#]*\d[A-Za-z0-9\-_./#]*[A-Za-z]")


def normalize_code(value: str | None) -> str:
    """'ABC-12.5/X' -> 'abc125x', so part numbers match however they are punctuated."""
    return _NON_ALNUM.sub("", (value or "").lower())


def code_tokens(*values: str | None) -> str:
    """Punctuation-free forms of every code-like token (letters and digits mixed), for the FTS 'numbers' column."""
    out: list[str] = []
    for v in values:
        if not v:
            continue
        for m in _CODE_LIKE.findall(v):
            n = normalize_code(m)
            if len(n) >= 2:
                out.append(n)
    return " ".join(dict.fromkeys(out))


@dataclass
class Part:
    name: str
    part_number: str | None = None
    description: str | None = None
    manufacturer: str | None = None
    manufacturer_part_number: str | None = None
    quantity: float | None = None
    unit: str | None = None
    attributes: dict[str, str] = field(default_factory=dict)
    page: int | None = None
    locator: str | None = None
    evidence: str | None = None

    def search_text(self) -> str:
        bits = [self.part_number, self.name, self.description, self.manufacturer, self.manufacturer_part_number]
        bits += [f"{k}: {v}" for k, v in self.attributes.items()]
        return " | ".join(b for b in bits if b)


@dataclass
class Passage:
    text: str
    page: int | None = None
    locator: str | None = None


# Columns added after the first release: migrated in place on open.
DOCUMENT_COLUMNS = {
    "subject": "TEXT",
    "subject_key": "TEXT",
    "effective_date": "TEXT",
    "is_parts_list": "INTEGER NOT NULL DEFAULT 0",
    "prompt_version": "TEXT",
}
# Punctuation-free part numbers (normalize_code), so an exact match is an index lookup that
# ignores punctuation exactly the way the rest of the system does.
PART_COLUMNS = {"part_number_norm": "TEXT", "mpn_norm": "TEXT"}


class Store:
    def __init__(self, path: Path):
        self.path = path
        self._write_lock = threading.RLock()
        with self.connect() as c:
            c.executescript(SCHEMA)
            self._add_columns(c, "documents", DOCUMENT_COLUMNS)
            if self._add_columns(c, "parts", PART_COLUMNS):
                c.executemany(
                    "UPDATE parts SET part_number_norm=?, mpn_norm=? WHERE id=?",
                    [(normalize_code(r["part_number"]) or None, normalize_code(r["manufacturer_part_number"]) or None, r["id"])
                     for r in c.execute("SELECT id, part_number, manufacturer_part_number FROM parts")],
                )
            c.execute("CREATE INDEX IF NOT EXISTS parts_pn_norm ON parts(part_number_norm)")
            c.execute("CREATE INDEX IF NOT EXISTS parts_mpn_norm ON parts(mpn_norm)")
            from .layer import SCHEMA as LAYER_SCHEMA

            c.executescript(LAYER_SCHEMA)

    @staticmethod
    def _add_columns(c: sqlite3.Connection, table: str, columns: dict[str, str]) -> list[str]:
        have = {r["name"] for r in c.execute(f"PRAGMA table_info({table})")}
        added = [col for col in columns if col not in have]
        for col in added:
            c.execute(f"ALTER TABLE {table} ADD COLUMN {col} {columns[col]}")
        return added

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ---- documents -------------------------------------------------------------------
    def create_document(
        self, *, filename: str, content_type: str | None, size_bytes: int, sha256: str, storage_uri: str, model_id: str
    ) -> str:
        doc_id = uuid.uuid4().hex[:12]
        now = time.time()
        with self._write_lock, self.connect() as c:
            c.execute(
                "INSERT INTO documents (id, filename, content_type, size_bytes, sha256, storage_uri, status, model_id, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?, 'queued', ?, ?, ?)",
                (doc_id, filename, content_type, size_bytes, sha256, storage_uri, model_id, now, now),
            )
        return doc_id

    def find_by_sha(self, sha256: str) -> dict[str, Any] | None:
        """The newest document with these bytes, whatever its status (the caller decides whether to retry a failure)."""
        with self.connect() as c:
            row = c.execute("SELECT * FROM documents WHERE sha256=? ORDER BY created_at DESC LIMIT 1", (sha256,)).fetchone()
        return self._doc(row) if row else None

    def update_document(self, doc_id: str, **fields: Any) -> None:
        if not fields:
            return
        with self._write_lock, self.connect() as c:
            self.update_document_in(c, doc_id, fields)

    @staticmethod
    def update_document_in(c: sqlite3.Connection, doc_id: str, fields: dict[str, Any]) -> None:
        """The same update inside a caller's transaction."""
        bad = fields.keys() - _DOCUMENT_FIELDS
        if bad:  # column names are interpolated into the SQL: only known ones get through
            raise ValueError(f"unknown document fields: {sorted(bad)}")
        fields = {**fields, "updated_at": time.time()}
        cols = ", ".join(f"{k}=?" for k in fields)
        c.execute(f"UPDATE documents SET {cols} WHERE id=?", (*fields.values(), doc_id))

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self.connect() as c:
            row = c.execute(
                "SELECT d.*, (SELECT COUNT(*) FROM parts p WHERE p.document_id=d.id) AS part_count FROM documents d WHERE id=?",
                (doc_id,),
            ).fetchone()
        return self._doc(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        with self.connect() as c:
            rows = c.execute(
                "SELECT d.*, (SELECT COUNT(*) FROM parts p WHERE p.document_id=d.id) AS part_count FROM documents d ORDER BY created_at DESC"
            ).fetchall()
        return [self._doc(r) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self._write_lock, self.connect() as c:
            self._clear_index(c, doc_id)
            cur = c.execute("DELETE FROM documents WHERE id=?", (doc_id,))
            return cur.rowcount > 0

    @staticmethod
    def _doc(row: sqlite3.Row) -> dict[str, Any]:
        return dict(row)

    # ---- parts & passages ----------------------------------------------------------
    @staticmethod
    def _clear_index(c: sqlite3.Connection, doc_id: str) -> None:
        c.execute("DELETE FROM parts_fts WHERE rowid IN (SELECT id FROM parts WHERE document_id=?)", (doc_id,))
        c.execute("DELETE FROM passages_fts WHERE rowid IN (SELECT id FROM passages WHERE document_id=?)", (doc_id,))
        c.execute("DELETE FROM parts WHERE document_id=?", (doc_id,))
        c.execute("DELETE FROM passages WHERE document_id=?", (doc_id,))

    def replace_index(
        self,
        doc_id: str,
        parts: Sequence[Part],
        passages: Sequence[Passage],
        embeddings: Sequence[bytes | None] | None = None,
    ) -> None:
        """Replace everything indexed for a document in one transaction, so reprocessing is idempotent."""
        with self._write_lock, self.connect() as c:
            self._clear_index(c, doc_id)
            for i, p in enumerate(parts):
                emb = embeddings[i] if embeddings else None
                cur = c.execute(
                    "INSERT INTO parts (document_id, part_number, name, description, manufacturer, manufacturer_part_number,"
                    " quantity, unit, attributes, page, locator, evidence, embedding, part_number_norm, mpn_norm)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        doc_id, p.part_number, p.name, p.description, p.manufacturer, p.manufacturer_part_number,
                        p.quantity, p.unit, json.dumps(p.attributes, ensure_ascii=False), p.page, p.locator, p.evidence, emb,
                        normalize_code(p.part_number) or None, normalize_code(p.manufacturer_part_number) or None,
                    ),
                )
                attrs = " ".join(f"{k} {v}" for k, v in p.attributes.items())
                c.execute(
                    "INSERT INTO parts_fts (rowid, part_number, name, description, manufacturer, manufacturer_part_number,"
                    " attributes, numbers) VALUES (?,?,?,?,?,?,?,?)",
                    (
                        cur.lastrowid, p.part_number or "", p.name, p.description or "", p.manufacturer or "",
                        p.manufacturer_part_number or "", attrs,
                        code_tokens(p.part_number, p.manufacturer_part_number, p.name, p.description, attrs),
                    ),
                )
            for ps in passages:
                cur = c.execute(
                    "INSERT INTO passages (document_id, page, locator, text) VALUES (?,?,?,?)",
                    (doc_id, ps.page, ps.locator, ps.text),
                )
                c.execute("INSERT INTO passages_fts (rowid, text, numbers) VALUES (?,?,?)", (cur.lastrowid, ps.text, code_tokens(ps.text)))

    def get_part(self, part_id: int) -> dict[str, Any] | None:
        with self.connect() as c:
            row = c.execute(
                "SELECT p.*, d.filename FROM parts p JOIN documents d ON d.id=p.document_id WHERE p.id=?", (part_id,)
            ).fetchone()
        return part_row(row) if row else None

    def list_parts(self, doc_id: str, limit: int = 1000, offset: int = 0) -> list[dict[str, Any]]:
        with self.connect() as c:
            rows = c.execute(
                "SELECT p.*, d.filename FROM parts p JOIN documents d ON d.id=p.document_id WHERE p.document_id=?"
                " ORDER BY COALESCE(p.page, 0), p.id LIMIT ? OFFSET ?",
                (doc_id, limit, offset),
            ).fetchall()
        return [part_row(r) for r in rows]


def part_row(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for internal in ("embedding", "part_number_norm", "mpn_norm"):
        d.pop(internal, None)
    d["attributes"] = json.loads(d.get("attributes") or "{}")
    return d


def part_as_dict(p: Part) -> dict[str, Any]:
    return asdict(p)
