"""Bedrock calls: part extraction (Converse + forced tool use) and optional Titan embeddings."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol

from .db import Part, normalize_code
from .loaders import Chunk

log = logging.getLogger(__name__)

TOOL_NAME = "record_parts"
# Bump when the prompt or schema changes: every derived row records it, so stale rows can be found and rebuilt.
PROMPT_VERSION = "2026-12-12.2"

SYSTEM_PROMPT = """You extract parts from technical and commercial documents: bills of materials, parts lists, \
catalogs, datasheets, drawings, quotes, purchase orders, invoices, maintenance manuals and spec sheets.

A "part" is any distinct physical item, component, material, assembly or orderable product the document \
identifies: it has a part/item/catalog/SKU/model number, or a clear name with specifications or a quantity.

Rules:
- Record every part in the content you are given, in reading order. Do not skip rows of a table.
- Copy part numbers exactly as written (keep dashes, dots, slashes, letter case).
- Put the document's own item number in part_number; put a manufacturer's or vendor's number in \
manufacturer_part_number.
- attributes holds specifications as short key/value strings (material, size, thread, voltage, rating, \
finish, tolerance, reference designators, price, etc.). Keep units with values.
- page is the page of the ORIGINAL document where the part appears, when the content gives page numbers.
- evidence is a short verbatim snippet (under 200 characters) from the source that names the part.
- Never invent parts, numbers or values that are not in the content. If there are no parts, record an empty list.

About the document as a whole:
- subject is the code of the assembly, product, kit or system the document is about (e.g. "BP-7"), exactly as written, or null. A part is never its own subject.
- effective_date is the date the document's facts take effect (effective, revision or issue date), as YYYY-MM-DD, or null if the content does not state one. Never guess a date.
- is_parts_list is true only when the content lists the complete set of parts of the subject as of that date (a bill of materials, kit list, or change order restating the full list), so that a part missing from it has been removed. Reports, quotes, invoices and catalogs are not parts lists.
Always answer by calling the record_parts tool."""

EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "document_type": {
            "type": "string",
            "description": "What kind of document this is, e.g. 'bill of materials', 'datasheet', 'invoice', 'catalog'.",
        },
        "summary": {"type": "string", "description": "One or two sentences on what this content covers."},
        "subject": {"type": ["string", "null"], "description": "Code of the assembly/product/kit/system the document is about."},
        "effective_date": {"type": ["string", "null"], "description": "YYYY-MM-DD the document's facts take effect."},
        "is_parts_list": {"type": "boolean", "description": "True if this is the complete parts list of the subject as of effective_date."},
        "parts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "part_number": {"type": ["string", "null"]},
                    "name": {"type": "string", "description": "Short name of the part."},
                    "description": {"type": ["string", "null"]},
                    "manufacturer": {"type": ["string", "null"]},
                    "manufacturer_part_number": {"type": ["string", "null"]},
                    "quantity": {"type": ["number", "null"]},
                    "unit": {"type": ["string", "null"], "description": "Unit of the quantity: ea, m, kg, ft..."},
                    "attributes": {"type": "object", "additionalProperties": {"type": "string"}},
                    "page": {"type": ["integer", "null"]},
                    "evidence": {"type": ["string", "null"]},
                },
                "required": ["name"],
            },
        },
    },
    "required": ["parts"],
}


@dataclass
class ChunkResult:
    parts: list[Part]
    document_type: str | None = None
    summary: str | None = None
    subject: str | None = None
    effective_date: str | None = None
    is_parts_list: bool = False
    truncated: bool = False
    usage: dict[str, int] = field(default_factory=dict)


class Extractor(Protocol):
    model_id: str

    def extract(self, chunk: Chunk, *, filename: str) -> ChunkResult: ...


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[bytes]: ...


def _as_str(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def parse_date(v: Any) -> str | None:
    """Only a real calendar date survives; the model must not be able to smuggle in '2025-13-45' or 'Q3'."""
    s = _as_str(v)
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10]).isoformat()
    except ValueError:
        return None


def parse_parts(raw: list[dict[str, Any]], chunk: Chunk) -> list[Part]:
    out: list[Part] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        name = _as_str(item.get("name")) or _as_str(item.get("description")) or _as_str(item.get("part_number"))
        if not name:
            continue
        qty = item.get("quantity")
        try:
            qty = float(qty) if qty not in (None, "") else None
        except (TypeError, ValueError):
            qty = None
        page = item.get("page")
        try:
            page = int(page) if page not in (None, "") else None
        except (TypeError, ValueError):
            page = None
        if chunk.first_page is not None and (page is None or not chunk.first_page <= page <= (chunk.last_page or page)):
            page = chunk.first_page if chunk.first_page == chunk.last_page else None
        attrs = item.get("attributes") or {}
        attrs = {str(k): str(v) for k, v in attrs.items() if v not in (None, "")} if isinstance(attrs, dict) else {}
        evidence = _as_str(item.get("evidence"))
        out.append(
            Part(
                name=name[:500],
                part_number=_as_str(item.get("part_number")),
                description=_as_str(item.get("description")),
                manufacturer=_as_str(item.get("manufacturer")),
                manufacturer_part_number=_as_str(item.get("manufacturer_part_number")),
                quantity=qty,
                unit=_as_str(item.get("unit")),
                attributes=attrs,
                page=page,
                locator=chunk.label if chunk.first_page is None else None,
                evidence=evidence[:300] if evidence else None,
            )
        )
    return out


class BedrockExtractor:
    def __init__(self, model_id: str, *, region: str | None = None, max_output_tokens: int = 16_000, client: Any = None):
        self.model_id = model_id
        self.max_output_tokens = max_output_tokens
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "bedrock-runtime",
                region_name=region,
                config=Config(retries={"max_attempts": 10, "mode": "adaptive"}, read_timeout=600),
            )
        self.client = client

    def extract(self, chunk: Chunk, *, filename: str) -> ChunkResult:
        prompt = (
            f"File: {filename}\nThis content is {chunk.label} of the file."
            + (f" Page numbers in the original run from {chunk.first_page} to {chunk.last_page}." if chunk.first_page else "")
            + "\nRecord every part it contains with the record_parts tool."
        )
        resp = self.client.converse(
            modelId=self.model_id,
            system=[{"text": SYSTEM_PROMPT}],
            messages=[{"role": "user", "content": [*chunk.blocks, {"text": prompt}]}],
            toolConfig={
                "tools": [
                    {"toolSpec": {"name": TOOL_NAME, "description": "Record the parts found in the content.",
                                  "inputSchema": {"json": EXTRACTION_SCHEMA}}}
                ],
                "toolChoice": {"tool": {"name": TOOL_NAME}},
            },
            inferenceConfig={"maxTokens": self.max_output_tokens, "temperature": 0},
        )
        truncated = resp.get("stopReason") == "max_tokens"
        tool_input: dict[str, Any] | None = None
        for block in resp.get("output", {}).get("message", {}).get("content", []):
            if "toolUse" in block and block["toolUse"].get("name") == TOOL_NAME:
                tool_input = block["toolUse"].get("input")
                if isinstance(tool_input, str):  # some SDK paths hand back the raw JSON string
                    try:
                        tool_input = json.loads(tool_input)
                    except json.JSONDecodeError:
                        tool_input, truncated = None, True
        usage = {k: int(v) for k, v in (resp.get("usage") or {}).items() if isinstance(v, int)}
        if not tool_input:
            return ChunkResult(parts=[], truncated=truncated, usage=usage)
        return ChunkResult(
            parts=parse_parts(tool_input.get("parts", []), chunk),
            document_type=_as_str(tool_input.get("document_type")),
            summary=_as_str(tool_input.get("summary")),
            subject=_as_str(tool_input.get("subject")),
            effective_date=parse_date(tool_input.get("effective_date")),
            is_parts_list=bool(tool_input.get("is_parts_list")),
            truncated=truncated,
            usage=usage,
        )


class TitanEmbedder:
    def __init__(self, model_id: str, *, region: str | None = None, dimensions: int = 512, concurrency: int = 8, client: Any = None):
        self.model_id = model_id
        self.dimensions = dimensions
        self.concurrency = concurrency
        if client is None:
            import boto3

            client = boto3.client("bedrock-runtime", region_name=region)
        self.client = client

    def _embed_one(self, text: str) -> bytes:
        body = json.dumps({"inputText": text[:8000], "dimensions": self.dimensions, "normalize": True})
        resp = self.client.invoke_model(modelId=self.model_id, body=body, contentType="application/json", accept="application/json")
        vec = json.loads(resp["body"].read())["embedding"]
        return struct.pack(f"{len(vec)}f", *vec)

    def embed(self, texts: list[str]) -> list[bytes]:
        """One Titan call per text (the model takes one input), several in flight; results keep input order."""
        if len(texts) <= 1:
            return [self._embed_one(t) for t in texts]
        with ThreadPoolExecutor(max_workers=min(self.concurrency, len(texts)), thread_name_prefix="embed") as pool:
            return list(pool.map(self._embed_one, texts))


# ---- offline stub ------------------------------------------------------------------------
_CODE = re.compile(r"\b(?=[A-Za-z0-9\-./]*\d)(?=[A-Za-z0-9\-./]*[A-Za-z])[A-Za-z0-9][A-Za-z0-9\-./]{2,}\b")
_SUBJECT = re.compile(r"\b(?:assembly|kit)\s*[:#]?\s*([A-Z]{1,5}-?\d[A-Z0-9\-]*)", re.I)
_DATE = re.compile(r"\b(?:effective|date|issued)\s*[:\-]?\s*(\d{4}-\d{2}-\d{2})", re.I)
_PARTS_LIST = re.compile(r"bill of materials|parts list|kit list|full parts list", re.I)
_ROW_START = re.compile(r"[A-Z0-9][A-Z0-9\-./]{2,}")
_DOC_ID = re.compile(r"\b(?:ECO|FR|IR|PO|INV)-\d+\b")
_QTY = re.compile(r"(?:qty|quantity)\s*[:=]?\s*(\d+(?:\.\d+)?)", re.I)


class StubExtractor:
    """Heuristic stand-in for Bedrock: every line or CSV row containing a part-number-like code becomes a part.

    Good enough to try the dashboard and MCP server without AWS credentials; real runs use BedrockExtractor.
    """

    model_id = "stub"

    def extract(self, chunk: Chunk, *, filename: str) -> ChunkResult:
        parts: list[Part] = []
        page = chunk.first_page
        seen: set[str] = set()
        lines = chunk.text.splitlines()
        consumed: set[int] = set()
        is_list = bool(_PARTS_LIST.search(chunk.text))
        for i, line in enumerate(lines):
            m = re.match(r"=== Page (\d+) ===", line)
            if m:
                page = int(m.group(1))
                continue
            if i in consumed:
                continue
            code = _CODE.search(line)
            if not code or _SUBJECT.search(line) or _DATE.search(line) or _DOC_ID.search(line):
                continue
            layout_cells = [c.strip() for c in re.split(r" {2,}", line.strip())]
            if len(layout_cells) >= 3 and code.group(0) in layout_cells[:2]:  # a table row in layout text
                cells = layout_cells
            elif (delimited := [c.strip() for c in next(csv.reader([line.replace("|", ",").replace("\t", ",")]))]) \
                    and len(delimited) >= 3 and code.group(0) in delimited[:2]:  # a CSV / pipe / tab row
                cells = delimited
            elif line.strip() == code.group(0):
                # PDF tables come out one cell per line: the row is this code and the cells after it,
                # up to the next row's item number.
                cells = [line.strip()]
                for j in range(i + 1, min(i + 7, len(lines))):
                    nxt = lines[j].strip()
                    if nxt.startswith("===") or (nxt.isdigit() and j + 1 < len(lines) and _ROW_START.fullmatch(lines[j + 1].strip())):
                        break
                    cells.append(nxt)
                    consumed.add(j)
            elif is_list:
                continue  # in a parts list only table rows are parts; prose lines are notes
            else:
                cells = [line.strip()]
            key = normalize_code(code.group(0)) + "|" + str(page)
            if key in seen:
                continue
            seen.add(key)
            qty = next((float(c) for c in reversed(cells) if re.fullmatch(r"\d+(?:\.\d+)?", c)), None)
            words = [c for c in cells if c and c != code.group(0) and not re.fullmatch(r"[\d.]+", c)]
            codes = [c for c in words if _CODE.fullmatch(c) or re.fullmatch(r"[A-Z0-9][A-Z0-9 \-]*\d[A-Z0-9 \-]*", c)]
            text_cells = [c for c in words if c not in codes]
            name = text_cells[0] if text_cells else re.sub(r"\s{2,}", " ", line.replace(code.group(0), " ")).strip(" -:,") or code.group(0)
            q = _QTY.search(line)
            parts.append(
                Part(
                    name=name[:120],
                    part_number=code.group(0),
                    manufacturer=text_cells[1] if len(text_cells) > 1 else None,
                    manufacturer_part_number=codes[0] if codes else None,
                    quantity=qty if qty is not None else (float(q.group(1)) if q else None),
                    page=page if chunk.first_page is not None else None,
                    locator=chunk.label if chunk.first_page is None else None,
                    evidence=" | ".join(cells)[:200] if len(cells) > 1 else line.strip()[:200],
                )
            )
        text = chunk.text
        subject_m = _SUBJECT.search(text)
        date_m = _DATE.search(text)
        subject = subject_m.group(1) if subject_m else None
        if subject:
            parts = [p for p in parts if normalize_code(p.part_number) != normalize_code(subject)]
        return ChunkResult(
            parts=parts,
            document_type="unknown (stub extractor)",
            subject=subject,
            effective_date=parse_date(date_m.group(1)) if date_m else None,
            is_parts_list=bool(_PARTS_LIST.search(text)),
        )


class HashEmbedder:
    """Deterministic bag-of-words embedder for offline mode and tests."""

    def __init__(self, dimensions: int = 256):
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> list[bytes]:
        out = []
        for t in texts:
            v = [0.0] * self.dimensions
            for tok in re.findall(r"[a-z0-9]+", t.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                v[h % self.dimensions] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append(struct.pack(f"{self.dimensions}f", *(x / n for x in v)))
        return out
