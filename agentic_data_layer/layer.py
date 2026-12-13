"""The data layer: entities, an arrivals ledger, and a bitemporal link table.

Every fact is a link ``src -rel-> dst`` with two clocks:

* valid time ``[valid_from, valid_to)``: when the fact was true in the world (dates);
* transaction time ``[recorded_at, retracted_at)``: when this system believed it (timestamps).

Rows are never updated in place except to stamp ``retracted_at`` and to repoint evidence
(see ``_reconcile``). Changing a fact means retracting the row and recording its replacement,
so "what did we believe last Tuesday?" always has an answer. Every link carries its evidence:
the document, page, part row and a verbatim snippet it was derived from, and the arrival
(processing run) that wrote it.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from .db import Store, normalize_code

SCHEMA = """
CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,              -- assembly | part | org | document
    key TEXT NOT NULL,               -- normalized identity: 'cel2170050k', 'kestrelenergy', a document id
    name TEXT NOT NULL,              -- how people write it
    created_at REAL NOT NULL,
    UNIQUE (kind, key)
);

CREATE TABLE IF NOT EXISTS arrivals (  -- the episode log: one row per processing run, never deleted
    id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL,
    kind TEXT NOT NULL,              -- processed | forgotten
    model_id TEXT,
    prompt_version TEXT,
    received_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS links (
    id INTEGER PRIMARY KEY,
    src INTEGER NOT NULL REFERENCES entities(id),
    rel TEXT NOT NULL,               -- uses | about | mentions | made_by
    dst INTEGER NOT NULL REFERENCES entities(id),
    props TEXT NOT NULL DEFAULT '{}',
    valid_from TEXT NOT NULL,        -- valid time, ISO dates, [from, to)
    valid_to TEXT,
    recorded_at REAL NOT NULL,       -- transaction time, epoch seconds, [recorded, retracted)
    retracted_at REAL,
    document_id TEXT,                -- evidence
    part_id INTEGER,
    page INTEGER,
    evidence TEXT,
    arrival_id INTEGER REFERENCES arrivals(id),
    method TEXT NOT NULL DEFAULT 'model'   -- model | rule | person
);
CREATE INDEX IF NOT EXISTS links_src ON links(src, rel) WHERE retracted_at IS NULL;
CREATE INDEX IF NOT EXISTS links_dst ON links(dst, rel) WHERE retracted_at IS NULL;
CREATE INDEX IF NOT EXISTS links_doc ON links(document_id) WHERE retracted_at IS NULL;
"""

# Facts a single document asserts on its own. "uses" is different: it is derived from the
# sequence of parts lists for a subject, so it is rebuilt per subject (see rebuild_uses).
DOCUMENT_RELS = ("about", "mentions", "made_by")

_ORG_SUFFIXES = re.compile(r"\b(inc|incorporated|ltd|limited|llc|gmbh|ag|sa|spa|bv|co|corp|corporation|company|plc|kg)\b\.?")


# ---- entity resolution -----------------------------------------------------------------
def org_key(name: str) -> str:
    """'Halden Metals GmbH & Co. KG' and 'HALDEN METALS' resolve to the same organization."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    ascii_name = _ORG_SUFFIXES.sub(" ", ascii_name.replace("&", " "))
    return re.sub(r"[^a-z0-9]+", "", ascii_name) or normalize_code(name)


def part_key(part_number: str | None, mpn: str | None, name: str) -> str:
    """A part is identified by its own number, else the manufacturer's, else its name."""
    for code in (part_number, mpn):
        if code and len(normalize_code(code)) >= 3:
            return normalize_code(code)
    return "name:" + re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def resolve(c: sqlite3.Connection, kind: str, key: str, name: str, now: float) -> int:
    row = c.execute("SELECT id FROM entities WHERE kind=? AND key=?", (kind, key)).fetchone()
    if row:
        return row["id"]
    return c.execute(
        "INSERT INTO entities (kind, key, name, created_at) VALUES (?,?,?,?)", (kind, key, name, now)
    ).lastrowid


# ---- writing -----------------------------------------------------------------------------
@dataclass(frozen=True)
class Fact:
    src: int
    rel: str
    dst: int
    valid_from: str
    valid_to: str | None = None
    props: str = "{}"
    document_id: str | None = None
    part_id: int | None = None
    page: int | None = None
    evidence: str | None = None

    @property
    def identity(self) -> tuple:
        """Two rows saying the same thing, from the same source, over the same interval."""
        return (self.src, self.rel, self.dst, self.valid_from, self.valid_to, self.props, self.document_id)


def _insert(c: sqlite3.Connection, f: Fact, now: float, arrival_id: int, method: str = "model") -> None:
    c.execute(
        "INSERT INTO links (src, rel, dst, props, valid_from, valid_to, recorded_at, document_id, part_id, page,"
        " evidence, arrival_id, method) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (f.src, f.rel, f.dst, f.props, f.valid_from, f.valid_to, now, f.document_id, f.part_id, f.page,
         f.evidence, arrival_id, method),
    )


def _reconcile(c: sqlite3.Connection, live: list[sqlite3.Row], desired: Iterable[Fact], now: float, arrival_id: int) -> tuple[int, int]:
    """Make the live rows equal `desired`: retract what is no longer said, record what is new.

    Rows that already say exactly the same thing are left alone, so re-running is a no-op. Their
    evidence pointers are refreshed, though: reprocessing a document replaces its part rows, and
    a link must not keep pointing at a part row that no longer exists. That changes where the
    evidence is found, not what the link asserts or when, so both clocks stay as they were.
    """
    want = {f.identity: f for f in desired}
    have = {
        (r["src"], r["rel"], r["dst"], r["valid_from"], r["valid_to"], r["props"], r["document_id"]): r for r in live
    }
    retract = [have[k]["id"] for k in have.keys() - want.keys()]
    c.executemany("UPDATE links SET retracted_at=? WHERE id=?", [(now, i) for i in retract])
    repoint = [
        (f.part_id, f.page, f.evidence, have[k]["id"])
        for k, f in want.items()
        if k in have and (have[k]["part_id"], have[k]["page"], have[k]["evidence"]) != (f.part_id, f.page, f.evidence)
    ]
    c.executemany("UPDATE links SET part_id=?, page=?, evidence=? WHERE id=?", repoint)
    added = want.keys() - have.keys()
    for k in added:
        _insert(c, want[k], now, arrival_id)
    return len(added), len(retract)


def _effective(doc: sqlite3.Row) -> str:
    """A document's facts start at its effective date, else the day it arrived."""
    return doc["effective_date"] or datetime.fromtimestamp(doc["created_at"], UTC).date().isoformat()


def apply_document(store: Store, doc_id: str, *, now: float | None = None, finish: dict[str, Any] | None = None) -> dict[str, int]:
    """Project one processed document into the link table. Idempotent per document.

    `finish` holds the document's final fields (status, subject, dates...). They are written in the
    same transaction as its facts, so no reader ever sees a document marked done without them.
    """
    now = now or time.time()
    with store._write_lock, store.connect() as c:
        if finish:
            store.update_document_in(c, doc_id, finish)
        doc = c.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        if doc is None:
            raise KeyError(doc_id)
        arrival = c.execute(
            "INSERT INTO arrivals (document_id, kind, model_id, prompt_version, received_at) VALUES (?, 'processed', ?, ?, ?)",
            (doc_id, doc["model_id"], doc["prompt_version"], now),
        ).lastrowid
        t = _effective(doc)
        d = resolve(c, "document", doc_id, doc["filename"], now)
        subject = resolve(c, "assembly", doc["subject_key"], doc["subject"], now) if doc["subject_key"] else None

        facts: list[Fact] = []
        if subject:
            facts.append(Fact(d, "about", subject, t, document_id=doc_id, evidence=doc["summary"]))
        for p in c.execute("SELECT * FROM parts WHERE document_id=?", (doc_id,)):
            key = part_key(p["part_number"], p["manufacturer_part_number"], p["name"])
            if subject and key == doc["subject_key"]:
                continue  # an assembly is not a part of itself
            pe = resolve(c, "part", key, p["part_number"] or p["manufacturer_part_number"] or p["name"], now)
            ev = dict(document_id=doc_id, part_id=p["id"], page=p["page"], evidence=p["evidence"])
            facts.append(Fact(d, "mentions", pe, t, **ev))
            if p["manufacturer"]:
                org = resolve(c, "org", org_key(p["manufacturer"]), p["manufacturer"], now)
                props = json.dumps({"mpn": p["manufacturer_part_number"]} if p["manufacturer_part_number"] else {})
                facts.append(Fact(pe, "made_by", org, t, props=props, **ev))

        live = c.execute(
            f"SELECT * FROM links WHERE document_id=? AND rel IN ({','.join('?' * len(DOCUMENT_RELS))}) AND retracted_at IS NULL",
            (doc_id, *DOCUMENT_RELS),
        ).fetchall()
        added, retracted = _reconcile(c, live, facts, now, arrival)

        # Parts lists of every subject this document touches (now or before) are re-derived.
        subjects = {subject} | {r["dst"] for r in live if r["rel"] == "about"}
        subjects |= {
            r["src"] for r in c.execute("SELECT DISTINCT src FROM links WHERE document_id=? AND rel='uses' AND retracted_at IS NULL", (doc_id,))
        }
        for s in subjects - {None}:
            a, r = rebuild_uses(c, s, now, arrival)
            added, retracted = added + a, retracted + r
    return {"arrival_id": arrival, "added": added, "retracted": retracted}


def forget_document(store: Store, doc_id: str, *, now: float | None = None) -> None:
    """A deleted document stops asserting anything from now on; history keeps what it said."""
    now = now or time.time()
    with store._write_lock, store.connect() as c:
        arrival = c.execute(
            "INSERT INTO arrivals (document_id, kind, received_at) VALUES (?, 'forgotten', ?)", (doc_id, now)
        ).lastrowid
        subjects = [r["dst"] for r in c.execute("SELECT dst FROM links WHERE document_id=? AND rel='about' AND retracted_at IS NULL", (doc_id,))]
        c.execute("UPDATE links SET retracted_at=? WHERE document_id=? AND retracted_at IS NULL", (now, doc_id))
        c.execute("UPDATE documents SET is_parts_list=0, subject_key=NULL WHERE id=?", (doc_id,))
        for s in subjects:
            rebuild_uses(c, s, now, arrival)


def rebuild_uses(c: sqlite3.Connection, subject: int, now: float, arrival_id: int) -> tuple[int, int]:
    """Derive "subject uses part" intervals from the subject's parts lists, ordered by effective date.

    Each parts list is a complete snapshot: a part on it is used from that date, a part that
    disappears from the next snapshot stops being used on the next snapshot's date. Arrivals out
    of order, reprocessing and deletions all reduce to: derive the desired intervals, diff, apply.
    """
    key = c.execute("SELECT key FROM entities WHERE id=?", (subject,)).fetchone()["key"]
    snapshots = c.execute(
        "SELECT * FROM documents WHERE subject_key=? AND is_parts_list=1 AND status='done'"
        " ORDER BY COALESCE(effective_date, date(created_at, 'unixepoch')), created_at",
        (key,),
    ).fetchall()

    open_: dict[int, Fact] = {}  # part entity -> interval still open
    desired: list[Fact] = []
    for doc in snapshots:
        t = _effective(doc)
        current: dict[int, Fact] = {}
        for p in c.execute("SELECT * FROM parts WHERE document_id=? ORDER BY id", (doc["id"],)):
            k = part_key(p["part_number"], p["manufacturer_part_number"], p["name"])
            if k == key:
                continue
            pe = c.execute("SELECT id FROM entities WHERE kind='part' AND key=?", (k,)).fetchone()
            if pe is None:
                continue
            props = json.dumps({k2: v for k2, v in (("quantity", p["quantity"]), ("unit", p["unit"])) if v is not None})
            current[pe["id"]] = Fact(subject, "uses", pe["id"], t, None, props, doc["id"], p["id"], p["page"], p["evidence"])
        for part, f in list(open_.items()):
            same = part in current and current[part].props == f.props
            if not same:  # removed, or quantity changed: the old interval ends here
                if f.valid_from < t:
                    desired.append(Fact(**{**f.__dict__, "valid_to": t}))
                del open_[part]
        for part, f in current.items():
            open_.setdefault(part, f)  # unchanged parts keep their original start and evidence
    desired.extend(open_.values())

    live = c.execute("SELECT * FROM links WHERE src=? AND rel='uses' AND retracted_at IS NULL", (subject,)).fetchall()
    return _reconcile(c, live, desired, now, arrival_id)


# ---- reading: the memory tools -----------------------------------------------------------
def _known(known_at: float | None) -> float:
    return known_at if known_at is not None else time.time() + 1


def find_entities(store: Store, query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Exact normalized key first, then name substring."""
    keys = {normalize_code(query), org_key(query)}
    like = "%" + re.sub(r"([\\%_])", r"\\\1", query.strip()) + "%"
    with store.connect() as c:
        rows = c.execute(
            f"""SELECT e.*, (SELECT COUNT(*) FROM links l WHERE (l.src=e.id OR l.dst=e.id) AND l.retracted_at IS NULL) AS degree
                FROM entities e WHERE e.key IN ({','.join('?' * len(keys))}) OR e.name LIKE ? ESCAPE '\\'
                ORDER BY (e.key IN ({','.join('?' * len(keys))})) DESC, degree DESC LIMIT ?""",
            (*keys, like, *keys, limit),
        ).fetchall()
    return [dict(r) for r in rows]


_LINK_SELECT = """
SELECT l.*, s.kind AS src_kind, s.name AS src_name, d.kind AS dst_kind, d.name AS dst_name, doc.filename
FROM links l JOIN entities s ON s.id = l.src JOIN entities d ON d.id = l.dst
LEFT JOIN documents doc ON doc.id = l.document_id
"""


def _link(r: sqlite3.Row) -> dict[str, Any]:
    out = {k: r[k] for k in ("id", "rel", "valid_from", "valid_to", "document_id", "filename", "page", "evidence", "method")}
    out["src"] = {"id": r["src"], "kind": r["src_kind"], "name": r["src_name"]}
    out["dst"] = {"id": r["dst"], "kind": r["dst_kind"], "name": r["dst_name"]}
    out["props"] = json.loads(r["props"] or "{}")
    out["recorded_at"] = datetime.fromtimestamp(r["recorded_at"], UTC).isoformat(timespec="seconds")
    if r["retracted_at"]:
        out["retracted_at"] = datetime.fromtimestamp(r["retracted_at"], UTC).isoformat(timespec="seconds")
    return out


def walk(
    store: Store, entity_id: int, *, as_of: str | None = None, known_at: float | None = None, rels: Iterable[str] | None = None
) -> dict[str, Any]:
    """Everything true about an entity on `as_of`, as this system knew it at `known_at`."""
    as_of = parse_as_of(as_of)
    tx = _known(known_at)
    rel_filter = ""
    rel_args: tuple = ()
    if rels:
        rels = tuple(rels)
        rel_filter = f"AND l.rel IN ({','.join('?' * len(rels))})"
        rel_args = rels
    with store.connect() as c:
        entity = c.execute("SELECT * FROM entities WHERE id=?", (entity_id,)).fetchone()
        if entity is None:
            raise KeyError(entity_id)
        rows = c.execute(
            _LINK_SELECT + f"""
            WHERE (l.src=? OR l.dst=?) {rel_filter}
              AND l.valid_from <= ? AND (l.valid_to IS NULL OR l.valid_to > ?)
              AND l.recorded_at <= ? AND (l.retracted_at IS NULL OR l.retracted_at > ?)
            ORDER BY l.rel, l.valid_from""",
            (entity_id, entity_id, *rel_args, as_of, as_of, tx, tx),
        ).fetchall()
    return {"entity": dict(entity), "as_of": as_of, "known_at": _iso(tx), "links": [_link(r) for r in rows]}


def timeline(store: Store, entity_id: int, *, known_at: float | None = None) -> list[dict[str, Any]]:
    """Dated events about an entity: each fact starting, and each fact ending."""
    tx = _known(known_at)
    with store.connect() as c:
        if c.execute("SELECT 1 FROM entities WHERE id=?", (entity_id,)).fetchone() is None:
            raise KeyError(entity_id)
        rows = c.execute(
            _LINK_SELECT + """
            WHERE (l.src=? OR l.dst=?) AND l.recorded_at <= ? AND (l.retracted_at IS NULL OR l.retracted_at > ?)""",
            (entity_id, entity_id, tx, tx),
        ).fetchall()
    events = []
    for r in rows:
        link = _link(r)
        events.append({"date": r["valid_from"], "event": "starts", "link": link})
        if r["valid_to"]:
            events.append({"date": r["valid_to"], "event": "ends", "link": link})
    return sorted(events, key=lambda e: (e["date"], e["event"] != "ends", e["link"]["rel"]))


def evidence(store: Store, link_id: int) -> dict[str, Any]:
    """A link with everything needed to check it: the part row, the page's text, the arrival."""
    with store.connect() as c:
        r = c.execute(_LINK_SELECT + " WHERE l.id=?", (link_id,)).fetchone()
        if r is None:
            raise KeyError(link_id)
        out = _link(r)
        if r["part_id"]:
            part = c.execute("SELECT * FROM parts WHERE id=?", (r["part_id"],)).fetchone()
            if part:
                out["part"] = {k: part[k] for k in ("id", "part_number", "name", "manufacturer", "manufacturer_part_number", "quantity", "unit")}
        if r["document_id"] and r["page"] is not None:
            ps = c.execute("SELECT text FROM passages WHERE document_id=? AND page=?", (r["document_id"], r["page"])).fetchone()
            if ps:
                out["page_text"] = ps["text"][:4000]
        arrival = c.execute("SELECT * FROM arrivals WHERE id=?", (r["arrival_id"],)).fetchone()
        if arrival:
            out["arrival"] = {"id": arrival["id"], "model_id": arrival["model_id"], "prompt_version": arrival["prompt_version"],
                              "received_at": _iso(arrival["received_at"])}
    return out


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).isoformat(timespec="seconds")


def parse_as_of(value: str | None) -> str:
    """A valid-time date, YYYY-MM-DD (default today). Anything else is a ValueError, not a silent string compare."""
    if not value:
        return date.today().isoformat()
    try:
        return date.fromisoformat(value.strip()).isoformat()
    except ValueError:
        raise ValueError(f"as_of must be a date, YYYY-MM-DD; got {value!r}") from None


def parse_known_at(value: str | None) -> float | None:
    """'2025-02-01' or '2025-02-01T10:00:00Z' -> epoch seconds (end of day for a bare date).

    A timestamp without a zone is read as UTC, like everything else in the layer.
    """
    if not value:
        return None
    value = value.strip()
    try:
        if len(value) == 10:
            return datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp() + 86_399
        ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"known_at must be YYYY-MM-DD or an ISO timestamp; got {value!r}") from None
    return (ts if ts.tzinfo else ts.replace(tzinfo=UTC)).timestamp()
