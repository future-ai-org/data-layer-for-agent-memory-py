"""MCP server: search the parts the dashboard extracted.

Reads the same SQLite index the dashboard writes. Run over stdio for desktop clients
(desktop assistants, IDEs, agent frameworks) or over streamable HTTP for remote clients.
"""

from __future__ import annotations

import argparse
import hmac
import os
import sys
from typing import Any

from mcp.server.fastmcp import FastMCP

from . import layer
from .config import load_settings
from .db import Store
from .pipeline import make_embedder
from .search import search_parts as _search_parts
from .search import search_passages

INSTRUCTIONS = """A data layer over documents: parts (components, materials, SKUs) extracted by Amazon Bedrock from uploaded documents \
such as BOMs, catalogs, datasheets, drawings and invoices.
Start with search_parts: it matches part numbers exactly (ignoring punctuation and case), then names, \
descriptions, manufacturers and specifications. Use list_documents to see what has been uploaded and \
get_document_parts to read a whole parts list. search_document_text finds passages in the documents' text \
when a part was not extracted.
For questions about time ("what was in X when Y happened?"), use the data layer: find_entities to get an \
entity id, timeline to see what happened to it and when, walk with as_of to see what was true on a date \
(and known_at to see what was believed at a moment), and get_evidence to check a link before you rely on it.
Always cite the document and page you got a fact from."""

settings = load_settings()
store = Store(settings.db_path)
embedder = make_embedder(settings)
mcp = FastMCP("agentic-data-layer", instructions=INSTRUCTIONS, log_level="WARNING")


def _slim(p: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "id", "part_number", "name", "description", "manufacturer", "manufacturer_part_number", "quantity", "unit",
        "attributes", "page", "locator", "document_id", "filename", "score", "matched_on", "evidence",
    )
    return {k: p[k] for k in keep if p.get(k) not in (None, "", {}, [])}


@mcp.tool()
def search_parts(query: str, document_id: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
    """Find parts by part number, manufacturer part number, name, description, manufacturer or specification.

    Args:
        query: e.g. "21700-50K", "M3 stainless screw", "10k thermistor", "Arcwell".
        document_id: restrict to one document (ids come from list_documents).
        limit: maximum results, 1-100.
    Returns the best matches first, each with its source document, page and why it matched.
    """
    return [_slim(p) for p in _search_parts(store, query, document_id=document_id, limit=limit, embedder=embedder)]


@mcp.tool()
def get_part(part_id: int) -> dict[str, Any]:
    """Every field of one part, including all extracted specifications and the source snippet."""
    p = store.get_part(part_id)
    if p is None:
        raise ValueError(f"No part with id {part_id}")
    return p


@mcp.tool()
def list_documents() -> list[dict[str, Any]]:
    """The uploaded documents with their processing status, type, summary and number of parts."""
    keep = ("id", "filename", "status", "document_type", "summary", "part_count", "size_bytes", "error", "created_at")
    return [{k: d[k] for k in keep if d.get(k) is not None} for d in store.list_documents()]


@mcp.tool()
def get_document_parts(document_id: str, limit: int = 200, offset: int = 0) -> dict[str, Any]:
    """All parts extracted from one document, in page order. Page through long lists with offset."""
    doc = store.get_document(document_id)
    if doc is None:
        raise ValueError(f"No document with id {document_id}")
    limit = max(1, min(limit, 1000))
    parts = store.list_parts(document_id, limit=limit, offset=offset)
    return {
        "document": {k: doc[k] for k in ("id", "filename", "status", "document_type", "summary", "part_count")},
        "offset": offset,
        "returned": len(parts),
        "has_more": offset + len(parts) < doc["part_count"],
        "parts": [_slim(p) for p in parts],
    }


@mcp.tool()
def search_document_text(query: str, document_id: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
    """Full-text search over the documents' own text (pages, paragraphs, spreadsheet rows).

    Use it to find context around a part, or something the parts list does not hold.
    Matches are marked «like this» in the snippet.
    """
    return search_passages(store, query, document_id=document_id, limit=limit)


@mcp.tool()
def find_entities(query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Resolve a name or code to data-layer entities (assemblies, parts, organizations, documents).

    Matching ignores punctuation and case for codes and legal suffixes for companies, so
    "bp 7", "BP-7" and "Halden Metals GmbH" all resolve. Returns ids for walk, timeline and get_evidence.
    """
    return [{k: e[k] for k in ("id", "kind", "name", "key", "degree")} for e in layer.find_entities(store, query, limit)]


@mcp.tool()
def walk(entity_id: int, as_of: str | None = None, known_at: str | None = None, rels: list[str] | None = None) -> dict[str, Any]:
    """Every fact about an entity that was true on a date, as the data layer knew it at a moment.

    Args:
        entity_id: from find_entities.
        as_of: valid time, YYYY-MM-DD (default today): "what was true then?"
        known_at: transaction time, YYYY-MM-DD or ISO timestamp (default now): "what did we believe then?"
        rels: only these relations: uses, about, mentions, made_by.
    Each link carries its evidence (document, page, snippet) and its id for get_evidence.
    """
    try:
        return layer.walk(store, entity_id, as_of=as_of, known_at=layer.parse_known_at(known_at), rels=rels)
    except KeyError:
        raise ValueError(f"No entity with id {entity_id}; get ids from find_entities") from None


@mcp.tool()
def timeline(entity_id: int, known_at: str | None = None) -> list[dict[str, Any]]:
    """Dated events about an entity, oldest first: each fact starting and ending (parts added and
    removed, documents about it arriving). Use it to find the date to pass to walk."""
    try:
        return layer.timeline(store, entity_id, known_at=layer.parse_known_at(known_at))
    except KeyError:
        raise ValueError(f"No entity with id {entity_id}; get ids from find_entities") from None


@mcp.tool()
def get_evidence(link_id: int) -> dict[str, Any]:
    """The evidence behind one link: the source part row, the page text, and the processing run
    (model and prompt version) that recorded it."""
    try:
        return layer.evidence(store, link_id)
    except KeyError:
        raise ValueError(f"No link with id {link_id}") from None


def main() -> None:
    ap = argparse.ArgumentParser(description="Agentic Data Layer MCP server")
    ap.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument(
        "--allowed-host", action="append", default=[], help="Host header to accept in http mode (repeatable), e.g. parts.example.com"
    )
    args = ap.parse_args()
    if args.transport == "stdio":
        mcp.run()
        return
    _run_http(args.host, args.port, args.allowed_host)


class _BearerAuth:
    """Requires 'Authorization: Bearer <ADL_MCP_TOKEN>' on every HTTP request."""

    def __init__(self, app, token: str):
        self.app, self.expected = app, f"Bearer {token}".encode()

    async def __call__(self, scope, receive, send):
        given = dict(scope.get("headers") or []).get(b"authorization", b"")
        if scope["type"] == "http" and not hmac.compare_digest(given, self.expected):
            headers = [(b"content-type", b"text/plain"), (b"www-authenticate", b"Bearer")]
            await send({"type": "http.response.start", "status": 401, "headers": headers})
            await send({"type": "http.response.body", "body": b"unauthorized"})
            return
        await self.app(scope, receive, send)


def _run_http(host: str, port: int, allowed_hosts: list[str]) -> None:
    import uvicorn
    from mcp.server.transport_security import TransportSecuritySettings

    if host not in ("127.0.0.1", "localhost", "::1"):
        # Behind a load balancer the Host header is the public name: accept the ones given, or any if none were.
        hosts = [*allowed_hosts, *(f"{h}:*" for h in allowed_hosts)]
        mcp.settings.transport_security = TransportSecuritySettings(enable_dns_rebinding_protection=bool(hosts), allowed_hosts=hosts)
    app = mcp.streamable_http_app()
    token = os.environ.get("ADL_MCP_TOKEN")
    if token:
        app = _BearerAuth(app, token)
    elif host not in ("127.0.0.1", "localhost", "::1"):
        print(f"warning: MCP over HTTP on {host} without ADL_MCP_TOKEN: anyone who can reach port {port} can read the index", file=sys.stderr)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
