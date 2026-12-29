"""Turn file bytes into an ordered list of blocks (headings, paragraphs, tables).

Keeping structure here is what lets the chunker cut at section boundaries and keep every
table row next to its column headers.
"""
import io
import logging
import re
from collections import Counter
from dataclasses import dataclass, field

from app.connectors.base import DOCX, MD, PDF, TXT

log = logging.getLogger(__name__)


class ParseError(Exception):
    """The file cannot be turned into text; the reason is stored and shown by GET /documents."""


@dataclass
class Block:
    kind: str  # "heading" | "text" | "table"
    text: str = ""
    page: int | None = None
    rows: list[list[str]] = field(default_factory=list)  # tables only; rows[0] is the header


def parse(data: bytes, mime: str, ocr: bool = True) -> list[Block]:
    if not data.strip():
        raise ParseError("empty file")
    if mime == PDF:
        blocks = parse_pdf(data, ocr)
    elif mime == DOCX:
        blocks = parse_docx(data)
    elif mime in (TXT, MD):
        blocks = parse_text(decode_text(data))
    else:
        raise ParseError(f"unsupported file type {mime}")
    if not any(b.text.strip() or b.rows for b in blocks):
        raise ParseError("no extractable text")
    return blocks


def decode_text(data: bytes) -> str:
    # UTF-8 first (with or without BOM); cp1252 covers Windows/Latin-1 files and maps 0x80-0x9F sensibly.
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            pass
    return data.decode("latin-1")  # never fails


def parse_text(text: str) -> list[Block]:
    return [Block("text", p) for p in re.split(r"\n\s*\n", text) if p.strip()]


# ---------------------------------------------------------------- DOCX (and Google Docs exported as DOCX)

def parse_docx(data: bytes) -> list[Block]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        d = docx.Document(io.BytesIO(data))
    except Exception as e:
        raise ParseError(f"unreadable DOCX: {e}") from e

    blocks = []
    for el in d.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(el, d)
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name if p.style is not None else "") or ""
            blocks.append(Block("heading" if style.startswith(("Heading", "Title")) else "text", text))
        elif tag == "tbl":
            rows = []
            for r in Table(el, d).rows:
                cells, seen = [], set()
                for c in r.cells:  # merged cells repeat the same cell object
                    if id(c._tc) not in seen:
                        seen.add(id(c._tc))
                        cells.append(c.text.strip())
                rows.append(cells)
            if rows:
                blocks.append(Block("table", rows=rows))
    return blocks


# ---------------------------------------------------------------- PDF

PAGE_NUM = re.compile(r"^\s*(page\s*)?\d+(\s*(of|/)\s*\d+)?\s*$", re.I)


def parse_pdf(data: bytes, ocr: bool) -> list[Block]:
    import pdfplumber
    from pdfminer.pdfdocument import PDFPasswordIncorrect

    try:
        pdf = pdfplumber.open(io.BytesIO(data), password="")
        pages = list(pdf.pages)
    except PDFPasswordIncorrect as e:
        raise ParseError("encrypted PDF (password required)") from e
    except Exception as e:
        if "password" in str(e).lower() or "encrypt" in str(e).lower():
            raise ParseError("encrypted PDF (password required)") from e
        raise ParseError(f"corrupt or unreadable PDF: {type(e).__name__}") from e

    try:
        per_page = [_pdf_page_blocks(p, i + 1, ocr) for i, p in enumerate(pages)]
    except Exception as e:
        raise ParseError(f"corrupt or unreadable PDF: {type(e).__name__}: {e}") from e
    finally:
        pdf.close()

    # Running headers/footers: a short line (digits ignored) in the top or bottom two lines of most pages.
    norm = lambda t: re.sub(r"\d+", "#", t.strip().lower())  # noqa: E731
    edge = lambda blocks: {norm(b.text) for b in blocks[:2] + blocks[-2:] if b.kind != "table" and len(b.text) < 100}  # noqa: E731
    counts = Counter(k for page_blocks in per_page for k in edge(page_blocks))
    repeated = {k for k, n in counts.items() if len(per_page) > 1 and n >= max(2, len(per_page) * 0.6)}
    kept = [
        b for page_blocks in per_page for i, b in enumerate(page_blocks)
        if b.kind == "table"
        or not (PAGE_NUM.match(b.text) or ((i < 2 or i >= len(page_blocks) - 2) and norm(b.text) in repeated))
    ]
    return _merge_lines(kept)


def _pdf_page_blocks(page, page_no: int, ocr: bool) -> list[Block]:
    tables = page.find_tables()
    boxes = [t.bbox for t in tables]

    def outside(obj) -> bool:
        cx, cy = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
        return not any(x0 <= cx <= x1 and top <= cy <= bottom for x0, top, x1, bottom in boxes)

    lines = (page.filter(outside) if boxes else page).extract_text_lines(return_chars=True)
    items: list[tuple[float, Block]] = []

    sizes = [c["size"] for ln in lines for c in ln["chars"] if c["text"].strip()]
    body = sorted(sizes)[len(sizes) // 2] if sizes else 0
    for ln in lines:
        chars = [c for c in ln["chars"] if c["text"].strip()]
        if not chars:
            continue
        size = max(c["size"] for c in chars)
        bold = all("bold" in c["fontname"].lower() for c in chars)
        heading = (bold or size > body * 1.15) and len(ln["text"]) < 120
        items.append((ln["top"], Block("heading" if heading else "text", ln["text"].strip(), page_no)))

    for t in tables:
        rows = [[(c or "").strip() for c in row] for row in t.extract()]
        rows = [r for r in rows if any(r)]
        if rows:
            items.append((t.bbox[1], Block("table", page=page_no, rows=rows)))

    if not items and ocr:
        text = _ocr_page(page)
        if text:
            log.info("OCR used for page %s", page_no)
            # OCR drops the space after colons ("Vendor:Kaveri"), which glues words into one search token
            text = re.sub(r"(?<=\w):(?=[A-Za-z])", ": ", text)
            return [Block("text", ln, page_no) for ln in text.splitlines() if ln.strip()]

    items.sort(key=lambda it: it[0])
    return [b for _, b in items]


def _merge_lines(blocks: list[Block]) -> list[Block]:
    """PDF text comes line by line; join consecutive body lines into paragraphs (also across a page break)."""
    out: list[Block] = []
    for b in blocks:
        if b.kind == "text" and out and out[-1].kind == "text":
            prev = out[-1].text
            out[-1].text = prev[:-1] + b.text if prev.endswith("-") else f"{prev} {b.text}"
        else:
            out.append(b)
    return out


_ocr_engine = None


def _ocr_page(page) -> str:
    """Scanned pages have no text layer: render at 200 dpi and OCR (RapidOCR, pure pip, no system binary)."""
    global _ocr_engine
    try:
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        log.warning("rapidocr-onnxruntime not installed; scanned page skipped")
        return ""
    if _ocr_engine is None:
        _ocr_engine = RapidOCR()
    img = np.array(page.to_image(resolution=200).original.convert("RGB"))
    result, _ = _ocr_engine(img)
    if not result:
        return ""
    # result rows are [box, text, score]; order by line (top edge, 15 px bands), then left to right
    result.sort(key=lambda r: (round(r[0][0][1] / 15), r[0][0][0]))
    return "\n".join(text for _, text, score in result if score > 0.5)
