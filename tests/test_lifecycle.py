"""Document lifecycle edge cases: reprocessing, duplicates, busy documents, migrations, bad input."""

import sqlite3
import threading
import time

import pytest
from fastapi.testclient import TestClient

from agentic_data_layer import layer
from agentic_data_layer.api import create_app
from agentic_data_layer.bedrock import HashEmbedder, StubExtractor
from agentic_data_layer.db import Part, Store
from agentic_data_layer.pipeline import DocumentBusy, Pipeline
from agentic_data_layer.search import search_parts


@pytest.fixture
def pipe(settings):
    p = Pipeline(settings, Store(settings.db_path), extractor=StubExtractor(), embedder=None)
    yield p
    p.executor.shutdown(wait=True)


def wait(pipe, doc_id, timeout=20):
    deadline = time.monotonic() + timeout
    while pipe.store.get_document(doc_id)["status"] in ("queued", "processing"):
        assert time.monotonic() < deadline, "document never finished"
        time.sleep(0.01)


def ingest(pipe, path, **kw):
    sub = pipe.submit(path.name, path.read_bytes(), **kw)
    wait(pipe, sub.document_id)
    return sub


def test_reprocessing_keeps_evidence_pointing_at_live_part_rows(pipe, samples):
    bom = ingest(pipe, samples / "battery-bp7-bom.pdf").document_id
    ingest(pipe, samples / "battery-bp7-bom.csv")  # newer part rows, so reprocessing cannot reuse the old ids
    pipe.reprocess(bom)
    wait(pipe, bom)

    s = pipe.store
    bp7 = layer.find_entities(s, "bp7")[0]["id"]
    for link in layer.walk(s, bp7, as_of="2024-06-01", rels=["uses"])["links"]:
        ev = layer.evidence(s, link["id"])
        assert "part" in ev, f"link {link['id']} points at a deleted part row"
        assert ev["part"]["part_number"] == link["dst"]["name"]


def test_same_bytes_are_one_document_and_force_reprocesses_it(pipe, samples):
    first = ingest(pipe, samples / "battery-bp7-bom.pdf")
    again = ingest(pipe, samples / "battery-bp7-bom.pdf")
    assert again.duplicate and not again.reprocessing and again.document_id == first.document_id

    forced = ingest(pipe, samples / "battery-bp7-bom.pdf", force=True)
    assert forced.duplicate and forced.reprocessing and forced.document_id == first.document_id
    assert len(pipe.store.list_documents()) == 1
    assert pipe.store.get_document(first.document_id)["status"] == "done"


def test_a_failed_document_is_retried_when_uploaded_again(settings, samples):
    class FlakyOnce(StubExtractor):
        calls = 0

        def extract(self, chunk, *, filename):
            FlakyOnce.calls += 1
            if FlakyOnce.calls == 1:
                raise RuntimeError("ThrottlingException")
            return super().extract(chunk, filename=filename)

    pipe = Pipeline(settings, Store(settings.db_path), extractor=FlakyOnce(), embedder=None)
    first = ingest(pipe, samples / "battery-bp7-bom.csv")
    assert pipe.store.get_document(first.document_id)["status"] == "failed"
    retry = ingest(pipe, samples / "battery-bp7-bom.csv")
    assert retry.reprocessing and retry.document_id == first.document_id
    assert pipe.store.get_document(first.document_id)["status"] == "done"
    pipe.executor.shutdown(wait=True)


def test_busy_documents_cannot_be_reprocessed_or_deleted(settings, samples):
    release = threading.Event()

    class Slow(StubExtractor):
        def extract(self, chunk, *, filename):
            release.wait(10)
            return super().extract(chunk, filename=filename)

    pipe = Pipeline(settings, Store(settings.db_path), extractor=Slow(), embedder=None)
    client = TestClient(create_app(settings, pipe))
    doc = pipe.submit("bom.csv", (samples / "battery-bp7-bom.csv").read_bytes()).document_id
    try:
        with pytest.raises(DocumentBusy):
            pipe.reprocess(doc)
        assert client.post(f"/api/documents/{doc}/reprocess").status_code == 409
        assert client.delete(f"/api/documents/{doc}").status_code == 409
    finally:
        release.set()
        pipe.executor.shutdown(wait=True)
    assert client.delete(f"/api/documents/{doc}").status_code == 200
    assert client.delete(f"/api/documents/{doc}").status_code == 404


def test_exact_match_ignores_any_punctuation(settings):
    store = Store(settings.db_path)
    doc = store.create_document(filename="x.txt", content_type=None, size_bytes=1, sha256="x", storage_uri="file:///x", model_id="m")
    store.replace_index(doc, [Part(name="Seal kit", part_number="SK#4471/B,2")], [])
    hits = search_parts(store, "sk 4471 b 2")
    assert hits and "exact part number" in hits[0]["matched_on"]
    assert "part_number_norm" not in hits[0]  # internal columns stay internal


def test_old_databases_are_migrated_and_backfilled(settings, samples):
    store = Store(settings.db_path)
    doc = store.create_document(filename="x.txt", content_type=None, size_bytes=1, sha256="x", storage_uri="file:///x", model_id="m")
    store.replace_index(doc, [Part(name="Thermistor", part_number="THM-NTC-10K")], [])
    with sqlite3.connect(settings.db_path) as c:  # turn it into a database from before the columns existed
        c.execute("DROP INDEX parts_pn_norm")
        c.execute("DROP INDEX parts_mpn_norm")
        c.execute("ALTER TABLE parts DROP COLUMN part_number_norm")
        c.execute("ALTER TABLE parts DROP COLUMN mpn_norm")
    reopened = Store(settings.db_path)
    assert search_parts(reopened, "thmntc10k")[0]["matched_on"][0] == "exact part number"


def test_embeddings_of_another_dimension_are_skipped_not_fatal(settings, samples):
    store = Store(settings.db_path)
    pipe = Pipeline(settings, store, extractor=StubExtractor(), embedder=HashEmbedder(256))
    ingest(pipe, samples / "battery-bp7-bom.csv")
    hits = search_parts(store, "thermal pad", embedder=HashEmbedder(128))  # e.g. switched models since indexing
    assert hits and all("semantic" not in h["matched_on"] for h in hits)
    pipe.executor.shutdown(wait=True)


def test_bad_input_is_a_client_error(pipe, samples, settings):
    ingest(pipe, samples / "battery-bp7-bom.pdf")
    client = TestClient(create_app(settings, pipe))
    bp7 = client.get("/api/entities", params={"q": "BP-7"}).json()[0]["id"]
    assert client.get(f"/api/entities/{bp7}/walk", params={"as_of": "last tuesday"}).status_code == 400
    assert client.get(f"/api/entities/{bp7}/walk", params={"known_at": "soon"}).status_code == 400
    assert client.get("/api/entities/999999/timeline").status_code == 404
    only_uses = client.get(f"/api/entities/{bp7}/walk", params={"as_of": "2024-06-01", "rel": "uses"}).json()
    assert only_uses["links"] and {link["rel"] for link in only_uses["links"]} == {"uses"}
    # LIKE wildcards are literal characters, not "match everything"
    assert client.get("/api/entities", params={"q": "%"}).json() == []
    assert client.get("/api/entities", params={"q": "_"}).json() == []


def test_oversized_uploads_are_refused_before_storing(settings, monkeypatch):
    monkeypatch.setenv("ADL_MAX_UPLOAD_MB", "1")
    from agentic_data_layer.config import load_settings

    small = load_settings()
    client = TestClient(create_app(small))
    res = client.post("/api/documents", files=[("files", ("big.csv", b"a,b\n" * 300_000))]).json()
    assert "larger than 1 MB" in res[0]["error"]
    assert client.get("/api/documents").json() == []
    assert not any(small.uploads_dir.iterdir())
