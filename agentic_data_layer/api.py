"""Dashboard: upload files, watch Bedrock processing, browse and search extracted parts, walk the data layer."""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse

from . import __version__, layer
from .config import Settings, load_settings
from .db import Store
from .loaders import SUPPORTED, UnsupportedFile
from .pipeline import DocumentBusy, Pipeline
from .search import search_parts, search_passages

STATIC = Path(__file__).parent / "static"
_READ_CHUNK = 1024 * 1024
CSV_COLUMNS = ["part_number", "name", "description", "manufacturer", "manufacturer_part_number", "quantity", "unit", "page", "locator",
               "evidence"]


async def _read_capped(f: UploadFile, limit: int) -> bytes | None:
    """The upload's bytes, or None as soon as it is over `limit` (without reading the rest into memory)."""
    buf = bytearray()
    while chunk := await f.read(_READ_CHUNK):
        buf += chunk
        if len(buf) > limit:
            return None
    return bytes(buf)


def create_app(settings: Settings | None = None, pipeline: Pipeline | None = None) -> FastAPI:
    settings = settings or load_settings()
    if pipeline is None:
        pipeline = Pipeline(settings, Store(settings.db_path))
    store = pipeline.store
    app = FastAPI(title="Agentic Data Layer", version=__version__)
    app.state.pipeline = pipeline

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/healthz")
    def health() -> dict:
        return {"ok": True}

    @app.get("/api/config")
    def config() -> dict:
        return {
            "model_id": pipeline.extractor.model_id,
            "stub": settings.stub_bedrock,
            "embeddings": pipeline.embedder is not None,
            "storage": f"s3://{settings.s3_bucket}/{settings.s3_prefix}" if settings.s3_bucket else "local",
            "region": settings.aws_region,
            "supported": SUPPORTED,
            "max_upload_mb": settings.max_upload_mb,
        }

    @app.post("/api/documents")
    async def upload(files: list[UploadFile] = File(...), force: bool = Query(False)) -> list[dict]:
        out = []
        limit = settings.max_upload_mb * 1024 * 1024
        for f in files:
            name = f.filename or "upload"
            data = await _read_capped(f, limit)
            if data is None:
                out.append({"filename": name, "error": f"File is larger than {settings.max_upload_mb} MB"})
                continue
            try:
                # Hashing and storing (possibly to S3) block: keep them off the event loop.
                sub = await run_in_threadpool(pipeline.submit, name, data, f.content_type, force=force)
            except UnsupportedFile as e:
                out.append({"filename": name, "error": str(e)})
                continue
            out.append({"filename": name, "document_id": sub.document_id, "duplicate": sub.duplicate, "reprocessing": sub.reprocessing})
        return out

    @app.get("/api/documents")
    def documents() -> list[dict]:
        return store.list_documents()

    @app.get("/api/documents/{doc_id}")
    def document(doc_id: str) -> dict:
        doc = store.get_document(doc_id)
        if not doc:
            raise HTTPException(404, "document not found")
        return doc

    @app.get("/api/documents/{doc_id}/parts")
    def parts(doc_id: str, limit: int = Query(500, ge=1, le=5000), offset: int = Query(0, ge=0)) -> list[dict]:
        return store.list_parts(doc_id, limit=limit, offset=offset)

    @app.get("/api/documents/{doc_id}/parts.csv")
    def parts_csv(doc_id: str) -> StreamingResponse:
        doc = store.get_document(doc_id)
        if not doc:
            raise HTTPException(404, "document not found")
        rows = store.list_parts(doc_id, limit=1_000_000)
        attr_keys = sorted({k for r in rows for k in r["attributes"]})
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(CSV_COLUMNS + attr_keys)
        for r in rows:
            w.writerow([r.get(k) if r.get(k) is not None else "" for k in CSV_COLUMNS] + [r["attributes"].get(k, "") for k in attr_keys])
        name = Path(doc["filename"]).stem.replace('"', "") + "-parts.csv"
        return StreamingResponse(
            iter([buf.getvalue()]), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{name}"'}
        )

    @app.post("/api/documents/{doc_id}/reprocess")
    def reprocess(doc_id: str) -> dict:
        try:
            pipeline.reprocess(doc_id)
        except KeyError:
            raise HTTPException(404, "document not found") from None
        except DocumentBusy:
            raise HTTPException(409, "document is still being processed") from None
        return {"document_id": doc_id, "status": "queued"}

    @app.delete("/api/documents/{doc_id}")
    def delete(doc_id: str) -> dict:
        try:
            pipeline.delete(doc_id)  # retracts its facts first: history keeps what it said
        except KeyError:
            raise HTTPException(404, "document not found") from None
        except DocumentBusy:
            raise HTTPException(409, "document is still being processed; delete it when it is done") from None
        return {"deleted": doc_id}

    # ---- the data layer -----------------------------------------------------------------
    @app.get("/api/entities")
    def entities(q: str, limit: int = Query(10, ge=1, le=100)) -> list[dict]:
        return layer.find_entities(store, q, limit)

    @app.get("/api/entities/{entity_id}/walk")
    def walk(entity_id: int, as_of: str | None = None, known_at: str | None = None, rel: list[str] | None = Query(None)) -> dict:
        try:
            return layer.walk(store, entity_id, as_of=as_of, known_at=layer.parse_known_at(known_at), rels=rel)
        except KeyError:
            raise HTTPException(404, "entity not found") from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    @app.get("/api/entities/{entity_id}/timeline")
    def timeline(entity_id: int, known_at: str | None = None) -> list[dict]:
        try:
            return layer.timeline(store, entity_id, known_at=layer.parse_known_at(known_at))
        except KeyError:
            raise HTTPException(404, "entity not found") from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    @app.get("/api/links/{link_id}/evidence")
    def link_evidence(link_id: int) -> dict:
        try:
            return layer.evidence(store, link_id)
        except KeyError:
            raise HTTPException(404, "link not found") from None

    @app.get("/api/parts/{part_id}")
    def part(part_id: int) -> dict:
        p = store.get_part(part_id)
        if not p:
            raise HTTPException(404, "part not found")
        return p

    @app.get("/api/search")
    def search(q: str, document_id: str | None = None, limit: int = Query(20, ge=1, le=100)) -> dict:
        return {
            "query": q,
            "parts": search_parts(store, q, document_id=document_id, limit=limit, embedder=pipeline.embedder),
            "passages": search_passages(store, q, document_id=document_id, limit=5),
        }

    return app


def main() -> None:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description="Agentic Data Layer dashboard")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8011)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
