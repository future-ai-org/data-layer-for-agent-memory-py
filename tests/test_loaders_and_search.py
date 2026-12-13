import io

from agentic_data_layer.bedrock import HashEmbedder, StubExtractor
from agentic_data_layer.db import Store, normalize_code
from agentic_data_layer.loaders import MAX_IMAGE_BYTES, load
from agentic_data_layer.pipeline import Pipeline
from agentic_data_layer.search import fts_query, search_parts


def test_scanned_pdf_pages_are_sent_as_images():
    from PIL import Image
    from pypdf import PdfWriter

    w = PdfWriter()
    w.add_blank_page(width=612, height=792)  # no text layer, like a scan
    buf = io.BytesIO()
    w.write(buf)
    chunk = load("scan.pdf", buf.getvalue()).chunks[0]
    kinds = [next(iter(b)) for b in chunk.blocks]
    assert kinds[0] == "document" and "image" in kinds
    img = next(b["image"] for b in chunk.blocks if "image" in b)
    assert img["format"] == "jpeg" and Image.open(io.BytesIO(img["source"]["bytes"])).size[0] > 0


def test_large_image_is_shrunk_under_bedrock_limit():
    import numpy as np
    from PIL import Image

    noise = Image.fromarray(np.random.default_rng(0).integers(0, 255, (2600, 2600, 3), dtype=np.uint8))
    buf = io.BytesIO()
    noise.save(buf, format="PNG")
    assert buf.tell() > MAX_IMAGE_BYTES
    block = load("drawing.png", buf.getvalue()).chunks[0].blocks[0]["image"]
    assert block["format"] == "jpeg" and len(block["source"]["bytes"]) <= MAX_IMAGE_BYTES


def test_fts_query_is_safe_and_normalizes_codes():
    assert fts_query('"; DROP TABLE parts; --') is not None
    q = fts_query("21700-50K cell")
    assert 'numbers:"2170050k"*' in q and '"cell"*' in q
    assert normalize_code("ABC-12.5/x") == "abc125x"


def test_semantic_search_is_fused_with_text(samples, settings):
    store = Store(settings.db_path)
    emb = HashEmbedder()
    pipe = Pipeline(settings, store, extractor=StubExtractor(), embedder=emb)
    pipe.submit("bom.csv", (samples / "battery-bp7-bom.csv").read_bytes())
    pipe.executor.shutdown(wait=True)
    hits = search_parts(store, "thermal pad", embedder=emb)
    assert hits[0]["part_number"] == "GAP-PAD-2MM"
    assert set(hits[0]["matched_on"]) >= {"text", "semantic"}
