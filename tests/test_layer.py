"""The data layer: bitemporal links derived from documents, and the memory tools that read them."""

import asyncio
import os
import sys
import time

import pytest
from fastapi.testclient import TestClient

from agentic_data_layer import layer
from agentic_data_layer.api import create_app
from agentic_data_layer.bedrock import StubExtractor
from agentic_data_layer.db import Store
from agentic_data_layer.pipeline import Pipeline


@pytest.fixture
def pipe(settings):
    p = Pipeline(settings, Store(settings.db_path), extractor=StubExtractor(), embedder=None)
    yield p
    p.executor.shutdown(wait=True)


def ingest(pipe, path):
    doc_id = pipe.submit(path.name, path.read_bytes()).document_id
    while pipe.store.get_document(doc_id)["status"] not in ("done", "failed"):
        time.sleep(0.01)
    assert pipe.store.get_document(doc_id)["status"] == "done"
    return doc_id


def uses(store, entity, as_of, known_at=None):
    w = layer.walk(store, entity, as_of=as_of, known_at=known_at, rels=["uses"])
    return {l["dst"]["name"]: l["props"].get("quantity") for l in w["links"]}


def bp7(store):
    return layer.find_entities(store, "bp 7")[0]["id"]


def test_two_clocks(pipe, samples):
    ingest(pipe, samples / "battery-bp7-bom.pdf")
    before_eco = time.time()
    time.sleep(0.01)
    ingest(pipe, samples / "battery-bp7-eco23.pdf")
    s = pipe.store
    a = bp7(s)

    # valid time: what was true on a date
    assert uses(s, a, "2024-06-01")["CEL-21700-50V"] == 16.0
    after = uses(s, a, "2025-02-14")
    assert "CEL-21700-50V" not in after and after["CEL-21700-50K"] == 16.0
    assert after["THM-NTC-10K"] == 8.0 and uses(s, a, "2024-06-01")["THM-NTC-10K"] == 6.0
    assert uses(s, a, "2023-12-31") == {}

    # transaction time: before the ECO arrived we believed the Voltaris cells were still in use
    believed = uses(s, a, "2025-02-14", known_at=before_eco)
    assert "CEL-21700-50V" in believed and "CEL-21700-50K" not in believed

    # unchanged parts keep one interval from their first snapshot
    bolts = [e for e in layer.timeline(s, a) if e["link"]["dst"]["name"] == "BUS-NI-0.2"]
    assert [(e["date"], e["event"]) for e in bolts] == [("2024-01-08", "starts")]
    ends = {e["link"]["dst"]["name"] for e in layer.timeline(s, a) if e["event"] == "ends"}
    assert ends == {"CEL-21700-50V", "THM-NTC-10K"}


def test_out_of_order_arrivals_give_the_same_history(pipe, samples):
    ingest(pipe, samples / "battery-bp7-eco23.pdf")
    ingest(pipe, samples / "battery-bp7-bom.pdf")  # the older revision arrives last
    s = pipe.store
    assert "CEL-21700-50V" in uses(s, bp7(s), "2024-06-01")
    assert "CEL-21700-50K" in uses(s, bp7(s), "2025-02-14")
    assert "CEL-21700-50V" not in uses(s, bp7(s), "2025-02-14")


def test_reapplying_a_document_changes_nothing(pipe, samples):
    doc = ingest(pipe, samples / "battery-bp7-eco23.pdf")
    again = layer.apply_document(pipe.store, doc)
    assert (again["added"], again["retracted"]) == (0, 0)


def test_deleting_a_document_retracts_without_erasing(pipe, samples, settings):
    ingest(pipe, samples / "battery-bp7-bom.pdf")
    eco = ingest(pipe, samples / "battery-bp7-eco23.pdf")
    client = TestClient(create_app(settings, pipe))
    before_delete = time.time()
    time.sleep(0.01)
    assert client.delete(f"/api/documents/{eco}").status_code == 200
    s = pipe.store
    assert "CEL-21700-50V" in uses(s, bp7(s), "2025-02-14")  # rev A is the latest list again
    assert "CEL-21700-50K" in uses(s, bp7(s), "2025-02-14", known_at=before_delete)  # history kept


def test_failure_report_question_end_to_end(pipe, samples, settings):
    for name in ("battery-bp7-bom.pdf", "battery-bp7-eco23.pdf", "incident-report-ir88.txt"):
        ingest(pipe, samples / name)
    client = TestClient(create_app(settings, pipe))
    a = client.get("/api/entities", params={"q": "BP-7"}).json()[0]
    assert a["kind"] == "assembly"
    tl = client.get(f"/api/entities/{a['id']}/timeline").json()
    report = next(e for e in tl if e["link"]["rel"] == "about" and e["link"]["filename"] == "incident-report-ir88.txt")
    on_that_day = client.get(f"/api/entities/{a['id']}/walk", params={"as_of": report["date"]}).json()
    cells = next(l for l in on_that_day["links"] if l["rel"] == "uses" and l["dst"]["name"].startswith("CEL"))
    assert cells["dst"]["name"] == "CEL-21700-50K" and cells["filename"] == "battery-bp7-eco23.pdf"
    ev = client.get(f"/api/links/{cells['id']}/evidence").json()
    assert "CEL-21700-50K" in ev["page_text"] and ev["part"]["manufacturer"] == "Kestrel Energy"
    assert ev["arrival"]["prompt_version"]


def test_entity_resolution():
    assert layer.org_key("Halden Metals GmbH & Co. KG") == layer.org_key("HALDEN METALS") == "haldenmetals"
    assert layer.part_key("CEL-21700-50V", None, "x") == layer.part_key(None, "cel 21700 50v", "y")
    assert layer.part_key(None, None, "O-Ring, NBR") == "name:o ring nbr"


def test_memory_tools_over_mcp(pipe, samples, settings):
    for name in ("battery-bp7-bom.pdf", "battery-bp7-eco23.pdf"):
        ingest(pipe, samples / name)
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run():
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "agentic_data_layer.mcp_server"],
            env={**os.environ, "ADL_DATA_DIR": str(settings.data_dir), "ADL_BEDROCK_STUB": "1"},
        )
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            found = (await session.call_tool("find_entities", {"query": "bp7"})).structuredContent["result"]
            w = (await session.call_tool("walk", {"entity_id": found[0]["id"], "as_of": "2024-06-01", "rels": ["uses"]})).structuredContent
            link = next(l for l in w["links"] if l["dst"]["name"] == "CEL-21700-50V")
            ev = (await session.call_tool("get_evidence", {"link_id": link["id"]})).structuredContent
            assert ev["document_id"] and ev["evidence"]
            assert (await session.call_tool("get_evidence", {"link_id": 10**9})).isError

    asyncio.run(run())
