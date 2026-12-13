"""Turn an uploaded file into Bedrock-sized chunks and searchable text passages.

Every chunk carries Converse content blocks (what the model sees) and plain text (what
the stub extractor and page attribution read). Chunks that come back truncated can be
split in half and retried.
"""

from __future__ import annotations

import csv
import html
import io
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import PurePath

from .db import Passage

# Bedrock Converse limits (per request): documents <= 4.5 MB, images <= 3.75 MB and <= 8000 px.
MAX_DOC_BYTES = 4_500_000
MAX_IMAGE_BYTES = 3_750_000
MAX_IMAGE_SIDE = 7_900
SCANNED_PAGE_MIN_CHARS = 40

IMAGE_FORMATS = {"png": "png", "jpg": "jpeg", "jpeg": "jpeg", "gif": "gif", "webp": "webp"}
TEXT_FORMATS = {"txt", "md", "markdown", "html", "htm", "json", "xml"}
SUPPORTED = sorted({"pdf", "docx", "xlsx", "xlsm", "csv", "tsv", *IMAGE_FORMATS, *TEXT_FORMATS})


class UnsupportedFile(ValueError):
    pass


@dataclass
class Chunk:
    label: str  # "pages 1-8", "Sheet1 rows 2-151", "image"
    blocks: list[dict]
    text: str  # plain text the chunk covers ('' for images)
    first_page: int | None = None
    last_page: int | None = None
    split: Callable[[], list[Chunk]] | None = field(default=None, repr=False)


@dataclass
class Loaded:
    kind: str
    chunks: list[Chunk]
    passages: list[Passage]
    page_texts: dict[int, str] = field(default_factory=dict)  # page -> text, for attributing parts to pages


def extension(filename: str) -> str:
    return PurePath(filename).suffix.lower().lstrip(".")


def _doc_name(label: str) -> str:
    # Converse document names allow letters, digits, single spaces, hyphens, parentheses and brackets.
    cleaned = re.sub(r"[^A-Za-z0-9\-\(\)\[\] ]+", " ", label)
    return re.sub(r"\s+", " ", cleaned).strip()[:200] or "document"


def load(filename: str, data: bytes, *, pdf_pages_per_call: int = 8, rows_per_call: int = 150, chars_per_call: int = 24_000) -> Loaded:
    ext = extension(filename)
    if ext == "pdf":
        return _load_pdf(data, pdf_pages_per_call)
    if ext in IMAGE_FORMATS:
        return _load_image(data, ext)
    if ext == "docx":
        return _load_text(_docx_text(data), chars_per_call, kind="docx")
    if ext in {"xlsx", "xlsm"}:
        return _load_tables(_xlsx_tables(data), rows_per_call)
    if ext in {"csv", "tsv"}:
        return _load_tables([("table", _csv_rows(data, "\t" if ext == "tsv" else None))], rows_per_call)
    if ext in TEXT_FORMATS:
        text = data.decode("utf-8", errors="replace")
        if ext in {"html", "htm"}:
            text = _strip_html(text)
        return _load_text(text, chars_per_call, kind="text")
    raise UnsupportedFile(f"Unsupported file type .{ext}. Supported: {', '.join(SUPPORTED)}")


# ---- PDF ---------------------------------------------------------------------------------
def _load_pdf(data: bytes, pages_per_call: int) -> Loaded:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    n = len(reader.pages)
    page_texts: dict[int, str] = {}
    for i, page in enumerate(reader.pages, start=1):
        try:
            page_texts[i] = (page.extract_text() or "").strip()
        except Exception:  # a malformed page must not sink the whole document
            page_texts[i] = ""
    passages = [Passage(text=t, page=p, locator=f"page {p}") for p, t in page_texts.items() if t]
    # Layout-preserving text keeps table columns apart (runs of spaces between cells): it is what
    # the model gets when a slice is too big to attach as a PDF, and what the offline stub parses.
    layout_texts = {p: _layout_text(reader.pages[p - 1]) or page_texts[p] for p in page_texts}
    chunks = [_pdf_chunk(data, layout_texts, start, min(start + pages_per_call - 1, n)) for start in range(1, n + 1, pages_per_call)]
    return Loaded(kind="pdf", chunks=chunks, passages=passages, page_texts=page_texts)


def _layout_text(page) -> str:
    try:
        return (page.extract_text(extraction_mode="layout") or "").strip()
    except Exception:
        return ""


def _pdf_chunk(data: bytes, page_texts: dict[int, str], first: int, last: int) -> Chunk:
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(io.BytesIO(data))
    writer = PdfWriter()
    for i in range(first - 1, last):
        writer.add_page(reader.pages[i])
    buf = io.BytesIO()
    writer.write(buf)
    pdf_bytes = buf.getvalue()
    label = f"pages {first}-{last}" if last > first else f"page {first}"

    blocks: list[dict] = []
    if len(pdf_bytes) <= MAX_DOC_BYTES:
        blocks.append({"document": {"format": "pdf", "name": _doc_name(label), "source": {"bytes": pdf_bytes}}})
    else:  # too big to attach as a PDF: send its text instead, page by page
        blocks.append({"text": "\n\n".join(f"=== Page {p} ===\n{page_texts.get(p, '')}" for p in range(first, last + 1))})
    # Scanned pages carry no text layer; send them as images so the model can read them.
    for p in range(first, last + 1):
        if len(page_texts.get(p, "")) < SCANNED_PAGE_MIN_CHARS:
            img = _render_pdf_page(data, p)
            if img:
                blocks.append({"text": f"Image of page {p} (scanned, no text layer):"})
                blocks.append({"image": {"format": "jpeg", "source": {"bytes": img}}})

    def split() -> list[Chunk]:
        if last <= first:
            return []
        mid = (first + last) // 2
        return [_pdf_chunk(data, page_texts, first, mid), _pdf_chunk(data, page_texts, mid + 1, last)]

    text = "\n\n".join(f"=== Page {p} ===\n{page_texts.get(p, '')}" for p in range(first, last + 1))
    return Chunk(label=label, blocks=blocks, text=text, first_page=first, last_page=last, split=split)


def _render_pdf_page(data: bytes, page_no: int) -> bytes | None:
    try:
        import pypdfium2 as pdfium
    except ImportError:
        return None
    try:
        pdf = pdfium.PdfDocument(data)
        pil = pdf[page_no - 1].render(scale=2).to_pil()
        return _jpeg_within_limits(pil)
    except Exception:
        return None


# ---- images ------------------------------------------------------------------------------
def _jpeg_within_limits(pil) -> bytes:
    from PIL import Image

    img = pil.convert("RGB")
    if max(img.size) > MAX_IMAGE_SIDE:
        img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.LANCZOS)
    while True:
        for quality in (85, 70, 55, 40):
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality)
            if buf.tell() <= MAX_IMAGE_BYTES:
                return buf.getvalue()
        img.thumbnail((img.width * 3 // 4, img.height * 3 // 4), Image.LANCZOS)


def _load_image(data: bytes, ext: str) -> Loaded:
    from PIL import Image

    fmt = IMAGE_FORMATS[ext]
    with Image.open(io.BytesIO(data)) as im:
        # GIFs may be animated; oversized images must be shrunk. Both are re-encoded as JPEG.
        if ext == "gif" or len(data) > MAX_IMAGE_BYTES or max(im.size) > MAX_IMAGE_SIDE:
            data, fmt = _jpeg_within_limits(im), "jpeg"
    chunk = Chunk(label="image", blocks=[{"image": {"format": fmt, "source": {"bytes": data}}}], text="", first_page=1, last_page=1)
    return Loaded(kind="image", chunks=[chunk], passages=[])


# ---- prose -------------------------------------------------------------------------------
def _docx_text(data: bytes) -> str:
    import docx

    d = docx.Document(io.BytesIO(data))
    out: list[str] = []
    # Body order: paragraphs and tables interleaved as they appear.
    for el in d.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            t = "".join(n.text or "" for n in el.iter() if n.tag.endswith("}t"))
            if t.strip():
                out.append(t)
        elif tag == "tbl":
            for tr in el.iter():
                if tr.tag.endswith("}tr"):
                    cells = []
                    for tc in tr.iterchildren():
                        if tc.tag.endswith("}tc"):
                            cells.append(" ".join("".join(n.text or "" for n in tc.iter() if n.tag.endswith("}t")).split()))
                    out.append(" | ".join(cells))
            out.append("")
    return "\n".join(out)


def _strip_html(text: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
    text = re.sub(r"(?i)<br\s*/?>|</(p|div|tr|li|h\d)>", "\n", text)
    text = re.sub(r"(?i)</t[dh]>", " | ", text)
    return html.unescape(re.sub(r"<[^>]+>", "", text))


def _load_text(text: str, chars_per_call: int, *, kind: str) -> Loaded:
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=\S)", text) if p.strip()]
    passages: list[Passage] = []
    buf: list[str] = []
    size = 0
    for p in paras:  # group lines into ~1 KB passages
        buf.append(p)
        size += len(p)
        if size >= 1000:
            passages.append(Passage(text="\n".join(buf), locator=f"passage {len(passages) + 1}"))
            buf, size = [], 0
    if buf:
        passages.append(Passage(text="\n".join(buf), locator=f"passage {len(passages) + 1}"))

    def make(start: int, end: int) -> Chunk:
        body = text[start:end]

        def split() -> list[Chunk]:
            if end - start < 2_000:
                return []
            mid = text.rfind("\n", start, (start + end) // 2) + 1 or (start + end) // 2
            mid = mid if start < mid < end else (start + end) // 2
            return [make(start, mid), make(mid, end)]

        return Chunk(label=f"chars {start}-{end}", blocks=[{"text": f"Document text:\n\n{body}"}], text=body, split=split)

    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chars_per_call)
        if end < len(text):  # break on a line boundary
            nl = text.rfind("\n", start + chars_per_call // 2, end)
            end = nl + 1 if nl > 0 else end
        chunks.append(make(start, end))
        start = end
    return Loaded(kind=kind, chunks=chunks, passages=passages)


# ---- tables ------------------------------------------------------------------------------
def _csv_rows(data: bytes, delimiter: str | None) -> list[list[str]]:
    text = data.decode("utf-8-sig", errors="replace")
    if delimiter is None:
        try:
            delimiter = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
        except csv.Error:
            delimiter = ","
    return [row for row in csv.reader(io.StringIO(text), delimiter=delimiter)]


def _xlsx_tables(data: bytes) -> list[tuple[str, list[list[str]]]]:
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    out = []
    for ws in wb.worksheets:
        rows = [["" if v is None else str(v) for v in row] for row in ws.iter_rows(values_only=True)]
        rows = [r for r in rows if any(c.strip() for c in r)]
        if rows:
            out.append((ws.title, rows))
    return out


def _to_csv(rows: list[list[str]]) -> str:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue()


def _load_tables(tables: list[tuple[str, list[list[str]]]], rows_per_call: int) -> Loaded:
    chunks: list[Chunk] = []
    passages: list[Passage] = []
    for sheet, rows in tables:
        if not rows:
            continue
        header, body = rows[0], rows[1:]
        for i in range(0, len(body), 20):  # passages of 20 rows, header repeated
            seg = body[i : i + 20]
            passages.append(Passage(text=_to_csv([header, *seg]), locator=f"{sheet} rows {i + 2}-{i + 1 + len(seg)}"))

        def make(start: int, end: int, sheet: str = sheet, header: list[str] = header, body: list[list[str]] = body) -> Chunk:
            label = f"{sheet} rows {start + 2}-{end + 1}"
            csv_text = _to_csv([header, *body[start:end]])

            def split() -> list[Chunk]:
                if end - start < 2:
                    return []
                mid = (start + end) // 2
                return [make(start, mid), make(mid, end)]

            blocks = [{"text": f"Spreadsheet '{sheet}', {label} (first line is the header row), as CSV:\n\n{csv_text}"}]
            return Chunk(label=label, blocks=blocks, text=csv_text, split=split)

        if not body:
            chunks.append(make(0, 0))
        for start in range(0, len(body), rows_per_call):
            chunks.append(make(start, min(len(body), start + rows_per_call)))
    return Loaded(kind="table", chunks=chunks, passages=passages)
