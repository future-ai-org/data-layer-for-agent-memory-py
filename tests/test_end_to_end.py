"""Dashboard API end to end (offline stub extractor), then the MCP server over stdio on the same index."""

import asyncio
import os
import sys
import time

from fastapi.testclient import TestClient

from agentic_data_layer.api import create_app


def _wait_done(client, doc_id, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        doc = client.get(f"/api/documents/{doc_id}").json()
        if doc["status"] in ("done", "failed"):
            return doc
        time.sleep(0.05)
    raise AssertionError("document never finished")


def test_upload_process_search_export(samples, settings):
    client = TestClient(create_app(settings))
    assert client.get("/").status_code == 200
    assert client.get("/api/config").json()["stub"] is True

    files = [("files", (n, (samples / n).read_bytes())) for n in ("battery-bp7-bom.pdf", "spares.xlsx", "service-kit-sk4.docx")]
    files.append(("files", ("notes.exe", b"MZ")))
    res = client.post("/api/documents", files=files).json()
    assert "Unsupported" in res[3]["error"]
    docs = {r["filename"]: _wait_done(client, r["document_id"]) for r in res[:3]}
    for d in docs.values():
        assert d["status"] == "done" and d["part_count"] > 0, d

    # same bytes again: the existing document, not a second copy
    again = client.post("/api/documents", files=[("files", ("copy.pdf", (samples / "battery-bp7-bom.pdf").read_bytes()))]).json()[0]
    assert again["duplicate"] and again["document_id"] == docs["battery-bp7-bom.pdf"]["id"]

    # part number typed without punctuation still matches exactly, across documents
    hits = client.get("/api/search", params={"q": "thm ntc 10k"}).json()["parts"]
    assert hits and hits[0]["part_number"] == "THM-NTC-10K"
    assert {h["filename"] for h in hits if h["part_number"] == "THM-NTC-10K"} >= {"battery-bp7-bom.pdf", "spares.xlsx", "service-kit-sk4.docx"}
    exact = client.get("/api/search", params={"q": "THMNTC-10K"}).json()["parts"]
    assert "exact part number" in exact[0]["matched_on"]

    # words
    words = client.get("/api/search", params={"q": "stainless screw"}).json()
    assert any(p["part_number"] == "SCR-M3-8-SS" for p in words["parts"])
    assert words["passages"] and "«" in words["passages"][0]["snippet"]

    # scoped to one document
    pdf_id = docs["battery-bp7-bom.pdf"]["id"]
    scoped = client.get("/api/search", params={"q": "cell", "document_id": pdf_id}).json()["parts"]
    assert scoped and all(p["document_id"] == pdf_id for p in scoped)

    # page attribution: the USB cable is on page 2 of the PDF
    cable = next(p for p in client.get(f"/api/documents/{pdf_id}/parts").json() if p["part_number"] == "CON-XT90-AS")
    assert cable["page"] == 2

    csv_text = client.get(f"/api/documents/{pdf_id}/parts.csv").text
    assert csv_text.startswith("part_number,name") and "BUS-NI-0.2" in csv_text

    # reprocess is idempotent: same parts, not doubled
    n = docs["spares.xlsx"]["part_count"]
    client.post(f"/api/documents/{docs['spares.xlsx']['id']}/reprocess")
    assert _wait_done(client, docs["spares.xlsx"]["id"])["part_count"] == n

    assert client.delete(f"/api/documents/{pdf_id}").status_code == 200
    assert all(h["document_id"] != pdf_id for h in client.get("/api/search", params={"q": "cell"}).json()["parts"])


def test_mcp_server_searches_the_same_index(samples, settings):
    client = TestClient(create_app(settings))
    r = client.post("/api/documents", files=[("files", ("bom.csv", (samples / "battery-bp7-bom.csv").read_bytes()))]).json()[0]
    _wait_done(client, r["document_id"])

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run():
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "agentic_data_layer.mcp_server"],
            env={**os.environ, "ADL_DATA_DIR": str(settings.data_dir), "ADL_BEDROCK_STUB": "1"},
        )
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            tools = {t.name for t in (await session.list_tools()).tools}
            assert tools == {"search_parts", "get_part", "list_documents", "get_document_parts", "search_document_text",
                             "find_entities", "walk", "timeline", "get_evidence"}

            res = await session.call_tool("search_parts", {"query": "KS-NTC10K"})
            assert not res.isError
            hit = res.structuredContent["result"][0]
            assert hit["part_number"] == "THM-NTC-10K" and hit["filename"] == "bom.csv"

            part = (await session.call_tool("get_part", {"part_id": hit["id"]})).structuredContent
            assert part["evidence"]

            docs = (await session.call_tool("list_documents", {})).structuredContent["result"]
            assert docs[0]["part_count"] == 6
            page = (await session.call_tool("get_document_parts", {"document_id": docs[0]["id"], "limit": 4})).structuredContent
            assert page["returned"] == 4 and page["has_more"]

            missing = await session.call_tool("get_part", {"part_id": 999999})
            assert missing.isError

    asyncio.run(run())
