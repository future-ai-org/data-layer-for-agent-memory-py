"""The Bedrock extractor's request shape, response parsing, and the split-on-truncation retry."""

import copy

from agentic_data_layer.bedrock import TOOL_NAME, BedrockExtractor
from agentic_data_layer.db import Store
from agentic_data_layer.loaders import load
from agentic_data_layer.pipeline import Pipeline


class FakeBedrock:
    """Answers Converse like Bedrock does; truncates any request covering more than `max_pages` PDF pages."""

    def __init__(self, parts_by_page: dict[int, list[dict]], max_pages: int = 99):
        self.parts_by_page = parts_by_page
        self.max_pages = max_pages
        self.calls: list[dict] = []

    def converse(self, **req):
        self.calls.append(copy.deepcopy(req))
        prompt = req["messages"][0]["content"][-1]["text"]
        import re

        m = re.search(r"run from (\d+) to (\d+)", prompt)
        first, last = (int(m.group(1)), int(m.group(2))) if m else (1, 1)
        if last - first + 1 > self.max_pages:
            # Bedrock cut off mid tool call: no complete toolUse block comes back
            return {"stopReason": "max_tokens", "output": {"message": {"role": "assistant", "content": [{"text": "…"}]}}, "usage": {"inputTokens": 10, "outputTokens": 16000}}
        parts = [p for pg in range(first, last + 1) for p in self.parts_by_page.get(pg, [])]
        tool_input = {"document_type": "bill of materials", "summary": "Pump BOM.", "parts": parts}
        return {
            "stopReason": "tool_use",
            "output": {"message": {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": TOOL_NAME, "input": tool_input}}]}},
            "usage": {"inputTokens": 100, "outputTokens": 50},
        }


PAGE_PARTS = {
    1: [
        {"part_number": "CEL-21700-50V", "name": "Li-ion cell", "manufacturer": "Voltaris Cells", "manufacturer_part_number": "VC-21700-50S",
         "quantity": 2, "unit": "ea", "attributes": {"capacity": "5.0 Ah"}, "page": 1, "evidence": "CEL-21700-50V Li-ion cell 21700"},
        {"part_number": "BUS-NI-0.2", "name": "Nickel busbar strip", "quantity": "12", "page": 7},  # wrong page: must be corrected
    ],
    2: [{"part_number": "CON-XT90-AS", "name": "Connector XT90", "manufacturer": "Arcwell", "quantity": 3, "page": 2}],
}


def test_request_uses_converse_with_forced_tool_and_pdf_document(samples):
    fake = FakeBedrock(PAGE_PARTS)
    ex = BedrockExtractor("us.example.text-model-v1", client=fake)
    chunk = load("bom.pdf", (samples / "battery-bp7-bom.pdf").read_bytes()).chunks[0]
    result = ex.extract(chunk, filename="bom.pdf")

    req = fake.calls[0]
    assert req["modelId"] == "us.example.text-model-v1"
    assert req["toolConfig"]["toolChoice"] == {"tool": {"name": TOOL_NAME}}
    assert req["inferenceConfig"]["temperature"] == 0
    doc = req["messages"][0]["content"][0]["document"]
    assert doc["format"] == "pdf" and doc["source"]["bytes"].startswith(b"%PDF")
    assert doc["name"] == "pages 1-2"

    assert result.document_type == "bill of materials"
    cell = next(p for p in result.parts if p.part_number == "CEL-21700-50V")
    assert cell.quantity == 2.0 and cell.attributes == {"capacity": "5.0 Ah"} and cell.page == 1
    bolt = next(p for p in result.parts if p.part_number == "BUS-NI-0.2")
    assert bolt.quantity == 12.0 and bolt.page is None  # page 7 is outside pages 1-2, so it is dropped


def test_truncated_chunk_is_split_and_pages_are_attributed(samples, settings):
    fake = FakeBedrock(PAGE_PARTS, max_pages=1)
    store = Store(settings.db_path)
    pipe = Pipeline(settings, store, extractor=BedrockExtractor("m", client=fake), embedder=None)
    sub = pipe.submit("bom.pdf", (samples / "battery-bp7-bom.pdf").read_bytes())
    pipe.executor.shutdown(wait=True)

    doc = store.get_document(sub.document_id)
    assert doc["status"] == "done", doc["error"]
    assert len(fake.calls) == 3  # pages 1-2 truncated, then page 1 and page 2
    parts = {p["part_number"]: p for p in store.list_parts(sub.document_id)}
    assert set(parts) == {"CEL-21700-50V", "BUS-NI-0.2", "CON-XT90-AS"}
    assert parts["BUS-NI-0.2"]["page"] == 1  # found on page 1 of the PDF text
    assert parts["CON-XT90-AS"]["page"] == 2
    assert doc["progress_done"] == doc["progress_total"] == 2


def test_failure_is_reported_on_the_document(samples, settings):
    class Broken:
        model_id = "broken"

        def extract(self, chunk, *, filename):
            raise RuntimeError("AccessDeniedException: no access to model")

    store = Store(settings.db_path)
    pipe = Pipeline(settings, store, extractor=Broken(), embedder=None)
    sub = pipe.submit("bom.csv", (samples / "battery-bp7-bom.csv").read_bytes())
    pipe.executor.shutdown(wait=True)
    doc = store.get_document(sub.document_id)
    assert doc["status"] == "failed" and "AccessDenied" in doc["error"]
