"""Upload -> raw storage -> chunk -> Bedrock extraction -> merge -> (embed) -> index."""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import layer
from .bedrock import (
    PROMPT_VERSION,
    BedrockExtractor,
    ChunkResult,
    Embedder,
    Extractor,
    HashEmbedder,
    StubExtractor,
    TitanEmbedder,
)
from .config import Settings
from .db import Part, Store, normalize_code
from .loaders import SUPPORTED, Chunk, UnsupportedFile, extension, load

log = logging.getLogger(__name__)

# Chunks of one document sent to Bedrock at the same time.
CHUNK_CONCURRENCY = 3
BUSY = ("queued", "processing")


class DocumentBusy(RuntimeError):
    """The document is queued or being processed; it cannot be reprocessed or deleted until it finishes."""


class RawStorage:
    """Keeps the original upload: S3 when a bucket is configured, else the local data dir."""

    def __init__(self, settings: Settings, s3_client: Any = None):
        self.settings = settings
        self._s3 = s3_client

    @property
    def s3(self):
        if self._s3 is None:
            import boto3

            self._s3 = boto3.client("s3", region_name=self.settings.aws_region)
        return self._s3

    def put(self, doc_key: str, filename: str, data: bytes, content_type: str | None) -> str:
        safe = re.sub(r"[^A-Za-z0-9._\- ]+", "_", Path(filename).name) or "upload"
        if self.settings.s3_bucket:
            key = f"{self.settings.s3_prefix.strip('/')}/{doc_key}/{safe}"
            self.s3.put_object(Bucket=self.settings.s3_bucket, Key=key, Body=data, ContentType=content_type or "application/octet-stream")
            return f"s3://{self.settings.s3_bucket}/{key}"
        path = self.settings.uploads_dir / doc_key / safe
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path.as_uri()

    def get(self, uri: str) -> bytes:
        if uri.startswith("s3://"):
            bucket, _, key = uri[5:].partition("/")
            return self.s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        if uri.startswith("file://"):
            from urllib.parse import unquote, urlparse

            return Path(unquote(urlparse(uri).path)).read_bytes()
        raise ValueError(f"Unknown storage URI {uri}")


def make_extractor(settings: Settings) -> Extractor:
    if settings.stub_bedrock:
        return StubExtractor()
    if not settings.model_id:
        raise RuntimeError(
            "Set ADL_MODEL_ID to a Bedrock model or inference profile ID that supports tool use "
            "(or ADL_BEDROCK_STUB=1 to run offline)."
        )
    return BedrockExtractor(settings.model_id, region=settings.aws_region, max_output_tokens=settings.max_output_tokens)


def make_embedder(settings: Settings) -> Embedder | None:
    if not settings.embeddings:
        return None
    if settings.stub_bedrock:
        return HashEmbedder()
    return TitanEmbedder(settings.embedding_model_id, region=settings.aws_region)


@dataclass
class Submitted:
    document_id: str
    duplicate: bool  # these bytes were already uploaded: document_id is the existing document
    reprocessing: bool = False  # ...and it was queued again (force, or its last run failed)


class Pipeline:
    def __init__(
        self,
        settings: Settings,
        store: Store,
        *,
        extractor: Extractor | None = None,
        embedder: Embedder | None | bool = False,
        storage: RawStorage | None = None,
    ):
        self.settings = settings
        self.store = store
        self.extractor = extractor or make_extractor(settings)
        self.embedder = make_embedder(settings) if embedder is False else (embedder or None)
        self.storage = storage or RawStorage(settings)
        self.executor = ThreadPoolExecutor(max_workers=settings.workers, thread_name_prefix="doc")
        self._queue_lock = threading.Lock()  # makes "is it busy? then queue it" one step

    # ---- entry points ------------------------------------------------------------------
    def submit(self, filename: str, data: bytes, content_type: str | None = None, *, force: bool = False) -> Submitted:
        """Store the upload and queue it.

        The same bytes again return the existing document, so one file is one document (and one
        parts-list snapshot). It is processed again when `force` is set or its last run failed.
        """
        ext = extension(filename)
        if ext not in SUPPORTED:  # validate before storing anything
            raise UnsupportedFile(f"Unsupported file type .{ext}. Supported: {', '.join(SUPPORTED)}")
        if len(data) > self.settings.max_upload_mb * 1024 * 1024:
            raise UnsupportedFile(f"File is larger than {self.settings.max_upload_mb} MB")
        sha = hashlib.sha256(data).hexdigest()
        existing = self.store.find_by_sha(sha)
        if existing:
            if existing["status"] in BUSY or not (force or existing["status"] == "failed"):
                return Submitted(existing["id"], duplicate=True)
            try:
                self.reprocess(existing["id"])
            except DocumentBusy:  # another request queued it in the meantime
                return Submitted(existing["id"], duplicate=True)
            return Submitted(existing["id"], duplicate=True, reprocessing=True)
        uri = self.storage.put(sha[:16], filename, data, content_type)
        doc_id = self.store.create_document(
            filename=filename, content_type=content_type, size_bytes=len(data), sha256=sha, storage_uri=uri, model_id=self.extractor.model_id
        )
        self.executor.submit(self._run_safely, doc_id, filename, data)
        return Submitted(doc_id, duplicate=False)

    def reprocess(self, doc_id: str) -> None:
        with self._queue_lock:
            doc = self.store.get_document(doc_id)
            if doc is None:
                raise KeyError(doc_id)
            if doc["status"] in BUSY:
                raise DocumentBusy(doc_id)
            data = self.storage.get(doc["storage_uri"])
            self.store.update_document(
                doc_id, status="queued", error=None, progress_done=0, progress_total=0, model_id=self.extractor.model_id
            )
        self.executor.submit(self._run_safely, doc_id, doc["filename"], data)

    def delete(self, doc_id: str) -> None:
        """Retract the document's facts (history keeps what it said), then drop its parts and passages."""
        with self._queue_lock:
            doc = self.store.get_document(doc_id)
            if doc is None:
                raise KeyError(doc_id)
            if doc["status"] in BUSY:
                raise DocumentBusy(doc_id)
            layer.forget_document(self.store, doc_id)
            self.store.delete_document(doc_id)

    def process_now(self, doc_id: str, filename: str, data: bytes) -> None:
        """Synchronous processing (tests, CLI)."""
        self._run(doc_id, filename, data)

    # ---- the work ----------------------------------------------------------------------
    def _run_safely(self, doc_id: str, filename: str, data: bytes) -> None:
        try:
            self._run(doc_id, filename, data)
        except Exception as e:  # surface every failure on the dashboard instead of in a log nobody reads
            log.exception("processing %s failed", doc_id)
            self.store.update_document(doc_id, status="failed", error=f"{type(e).__name__}: {e}"[:2000])

    def _run(self, doc_id: str, filename: str, data: bytes) -> None:
        s = self.settings
        self.store.update_document(doc_id, status="processing", error=None)
        loaded = load(
            filename, data, pdf_pages_per_call=s.pdf_pages_per_call, rows_per_call=s.rows_per_call, chars_per_call=s.chars_per_call
        )
        progress = _Progress(self.store, doc_id, total=len(loaded.chunks))

        with ThreadPoolExecutor(max_workers=CHUNK_CONCURRENCY) as pool:
            results = list(pool.map(lambda c: self._extract_chunk(c, filename, progress), loaded.chunks))

        flat: list[ChunkResult] = [r for group in results for r in group]
        parts = merge_parts([p for r in flat for p in r.parts])
        if loaded.page_texts:
            attribute_pages(parts, loaded.page_texts)
        doc_type = next((r.document_type for r in flat if r.document_type), None)
        summary = next((r.summary for r in flat if r.summary), None)
        # Document-level facts: the subject most chunks agree on, the first stated date, and a parts
        # list if any chunk saw the header that says so (later pages of a BOM rarely repeat it).
        subjects = Counter(r.subject for r in flat if r.subject)
        subject = subjects.most_common(1)[0][0] if subjects else None
        effective_date = next((r.effective_date for r in flat if r.effective_date), None)
        is_parts_list = bool(subject) and any(r.is_parts_list for r in flat)
        truncated = sum(1 for r in flat if r.truncated)

        embeddings = None
        if self.embedder and parts:
            embeddings = self.embedder.embed([p.search_text() for p in parts])

        self.store.replace_index(doc_id, parts, loaded.passages, embeddings)
        warn = f"{truncated} chunk(s) hit the output limit and may be missing parts" if truncated else None
        layer.apply_document(self.store, doc_id, finish=dict(
            status="done", document_type=doc_type, summary=summary, error=warn,
            subject=subject, subject_key=(normalize_code(subject) or None) if subject else None,
            effective_date=effective_date, is_parts_list=int(is_parts_list), prompt_version=PROMPT_VERSION,
        ))

    def _extract_chunk(self, chunk: Chunk, filename: str, progress: _Progress) -> list[ChunkResult]:
        result = self.extractor.extract(chunk, filename=filename)
        if result.truncated and chunk.split:
            halves = chunk.split()
            if halves:  # the answer was cut off: retry as two smaller chunks
                log.info("%s: %s truncated, splitting", filename, chunk.label)
                progress.add(len(halves) - 1)
                return [r for h in halves for r in self._extract_chunk(h, filename, progress)]
        progress.tick()
        return [result]


class _Progress:
    def __init__(self, store: Store, doc_id: str, total: int):
        self.store, self.doc_id = store, doc_id
        self.done, self.total = 0, total
        self.lock = threading.Lock()
        store.update_document(doc_id, progress_done=0, progress_total=total)

    def tick(self) -> None:
        with self.lock:
            self.done += 1
            self.store.update_document(self.doc_id, progress_done=self.done, progress_total=self.total)

    def add(self, n: int) -> None:
        with self.lock:
            self.total += n


def merge_parts(parts: list[Part]) -> list[Part]:
    """Drop exact repeats (same number, name and page), which overlapping chunks and retries produce."""
    seen: dict[tuple, Part] = {}
    for p in parts:
        key = (normalize_code(p.part_number), normalize_code(p.manufacturer_part_number), normalize_code(p.name), p.page, p.locator)
        if key in seen:
            kept = seen[key]
            for k, v in p.attributes.items():
                kept.attributes.setdefault(k, v)
            kept.description = kept.description or p.description
            kept.quantity = kept.quantity if kept.quantity is not None else p.quantity
            continue
        seen[key] = p
    return list(seen.values())


def attribute_pages(parts: list[Part], page_texts: dict[int, str]) -> None:
    """Fix or fill each part's page from where its number actually appears in the PDF text."""
    norm_pages = {p: normalize_code(t) for p, t in page_texts.items()}
    for part in parts:
        needles = [normalize_code(x) for x in (part.part_number, part.manufacturer_part_number) if x]
        needles = [n for n in needles if len(n) >= 3]
        if not needles:
            continue
        if part.page and any(n in norm_pages.get(part.page, "") for n in needles):
            continue
        hits = [p for p, t in norm_pages.items() if any(n in t for n in needles)]
        if hits:
            part.page = min(hits, key=lambda p: abs(p - (part.page or p)))
