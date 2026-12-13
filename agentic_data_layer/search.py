"""Part and passage search: exact part-number matches first, then BM25 full text, fused with
vector similarity when embeddings are enabled."""

from __future__ import annotations

import logging
import re
import sqlite3
from typing import Any

import numpy as np

from .bedrock import Embedder
from .db import Store, normalize_code, part_row

_WORD = re.compile(r"[\w][\w\-./]*", re.UNICODE)
_RRF_K = 60
_MIN_SIMILARITY = 0.2

log = logging.getLogger(__name__)


def fts_query(query: str) -> str | None:
    """A safe FTS5 OR-query: every word as a quoted prefix term, plus code-like words in their
    punctuation-free form against the 'numbers' column (so 'ABC 123' finds 'ABC-123')."""
    terms: list[str] = []
    words = _WORD.findall(query)
    for w in words:
        for piece in re.split(r"[\-./]+", w):
            piece = piece.replace('"', "")
            if piece:
                terms.append(f'"{piece}"*')
        n = normalize_code(w)
        if len(n) >= 2 and re.search(r"\d", n):
            terms.append(f'numbers:"{n}"*')
    whole = normalize_code(query)
    if len(whole) >= 3 and re.search(r"\d", whole) and len(words) > 1:
        terms.append(f'numbers:"{whole}"*')
    if not terms:
        return None
    return " OR ".join(dict.fromkeys(terms))


def search_parts(
    store: Store,
    query: str,
    *,
    document_id: str | None = None,
    limit: int = 10,
    embedder: Embedder | None = None,
) -> list[dict[str, Any]]:
    query = query.strip()
    if not query:
        return []
    limit = max(1, min(limit, 100))
    norm = normalize_code(query)
    doc_filter = "AND p.document_id = ?" if document_id else ""
    doc_args: tuple = (document_id,) if document_id else ()
    ranked: dict[int, dict[str, Any]] = {}

    def add(rows, how: str, base: float) -> None:
        for rank, row in enumerate(rows):
            r = ranked.setdefault(row["id"], {"row": row, "score": 0.0, "matched_on": []})
            r["score"] += base / (_RRF_K + rank)
            if how not in r["matched_on"]:
                r["matched_on"].append(how)

    with store.connect() as c:
        # 1. exact part-number match, ignoring punctuation and case
        if len(norm) >= 2:
            rows = c.execute(
                f"""SELECT p.*, d.filename FROM parts p JOIN documents d ON d.id = p.document_id
                    WHERE (p.part_number_norm = ? OR p.mpn_norm = ?) {doc_filter} ORDER BY p.id LIMIT 200""",
                (norm, norm, *doc_args),
            ).fetchall()
            add(rows, "exact part number", 10.0)

        # 2. BM25 full text; part numbers weigh most
        q = fts_query(query)
        if q:
            try:
                rows = c.execute(
                    f"""SELECT p.*, d.filename FROM parts_fts f
                        JOIN parts p ON p.id = f.rowid JOIN documents d ON d.id = p.document_id
                        WHERE parts_fts MATCH ? {doc_filter}
                        ORDER BY bm25(parts_fts, 10.0, 4.0, 1.5, 2.0, 8.0, 1.0, 8.0) LIMIT ?""",
                    (q, *doc_args, limit * 5),
                ).fetchall()
                add(rows, "text", 1.0)
            except sqlite3.OperationalError as e:  # a query FTS can't parse should degrade, not error
                log.warning("FTS query %r failed: %s", q, e)

        # 3. semantic similarity
        if embedder is not None:
            rows = c.execute(
                f"SELECT p.*, d.filename FROM parts p JOIN documents d ON d.id = p.document_id WHERE p.embedding IS NOT NULL {doc_filter}",
                doc_args,
            ).fetchall()
            qv = np.frombuffer(embedder.embed([query])[0], dtype=np.float32) if rows else None
            # Rows embedded by a different model (another dimension) cannot be compared: skip them.
            rows = [r for r in rows if qv is not None and len(r["embedding"]) == qv.nbytes]
            if rows:
                mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
                sims = mat @ qv
                top = np.argsort(-sims)[: limit * 5]
                add([rows[i] for i in top if sims[i] > _MIN_SIMILARITY], "semantic", 1.0)

    out = []
    for r in sorted(ranked.values(), key=lambda x: -x["score"])[:limit]:
        d = part_row(r["row"])
        d["score"] = round(r["score"] * 1000, 2)
        d["matched_on"] = r["matched_on"]
        out.append(d)
    return out


def search_passages(store: Store, query: str, *, document_id: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
    q = fts_query(query)
    if not q:
        return []
    doc_filter = "AND ps.document_id = ?" if document_id else ""
    args: tuple = (document_id,) if document_id else ()
    with store.connect() as c:
        try:
            rows = c.execute(
                f"""SELECT ps.id, ps.document_id, d.filename, ps.page, ps.locator,
                           snippet(passages_fts, 0, '«', '»', ' … ', 40) AS snippet
                    FROM passages_fts f JOIN passages ps ON ps.id = f.rowid JOIN documents d ON d.id = ps.document_id
                    WHERE passages_fts MATCH ? {doc_filter}
                    ORDER BY bm25(passages_fts, 1.0, 4.0) LIMIT ?""",
                (q, *args, max(1, min(limit, 50))),
            ).fetchall()
        except sqlite3.OperationalError as e:
            log.warning("FTS query %r failed: %s", q, e)
            return []
    return [dict(r) for r in rows]
