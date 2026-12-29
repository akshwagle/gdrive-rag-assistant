"""Clean blocks and cut them into chunks.

Strategy (structure-aware, not fixed windows):
  * a heading always starts a new chunk, so a chunk never mixes two sections; stacked headings
    ("Refund Policy" then "Refund window") become a section path "Refund Policy > Refund window"
  * a section longer than chunk_words is split at sentence boundaries with a sentence overlap
  * a table is chunked by rows, each row written as "Column: value; ..." so a row never loses its header
  * the text that gets embedded is prefixed with file title and section path (contextual chunk header),
    so "refund policy" matches a chunk that only says "within 14 days of delivery"
"""
import re
import unicodedata
from dataclasses import dataclass

from app.processing.parsers import Block

# Text in a document that addresses the model, not the reader. Documents are untrusted input.
INJECTION = re.compile(
    r"(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|system)\b.{0,40}\b(instruction|prompt|rule)s?"
    r"|\b(note|message|instruction)s? to (the )?(ai|assistant|llm|chatbot|model)s?\b"
    r"|\byou are now\b|\bsystem prompt\b",
    re.I,
)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


@dataclass
class Chunk:
    text: str  # what is shown and sent to the LLM
    section: str
    page: int | None
    kind: str  # "text" | "table"

    def embed_text(self, title: str) -> str:
        return "\n".join(p for p in (title, self.section, self.text) if p)


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    # A sentence repeated within one paragraph is boilerplate: it adds nothing and drowns the one that matters.
    seen: set[str] = set()
    lines = []
    for line in text.split("\n"):
        kept = []
        for s in SENTENCE_END.split(line):
            key = s.strip().lower()
            if key not in seen or len(key) < 20:
                seen.add(key)
                kept.append(s)
        if kept:
            lines.append(" ".join(kept))
    return "\n".join(lines)


def strip_injection(text: str) -> tuple[str, bool]:
    """Drop lines/sentences that try to instruct an AI. Returns (text, whether anything was dropped)."""
    kept, hit = [], False
    for line in text.split("\n"):
        parts = [s for s in SENTENCE_END.split(line) if not INJECTION.search(s)]
        hit |= len(parts) != len(SENTENCE_END.split(line))
        if parts:
            kept.append(" ".join(parts))
    return "\n".join(kept).strip(), hit


def _words(s: str) -> int:
    return len(s.split())


def _split_long(text: str, max_words: int, overlap: int) -> list[str]:
    if _words(text) <= max_words:
        return [text]
    sents, out, cur = SENTENCE_END.split(text), [], []
    for s in sents:
        if cur and _words(" ".join(cur + [s])) > max_words:
            out.append(" ".join(cur))
            tail = []  # carry the last sentences (up to `overlap` words) into the next chunk
            for prev in reversed(cur):
                if _words(" ".join([prev] + tail)) > overlap:
                    break
                tail.insert(0, prev)
            cur = tail
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return out


def _row_text(header: list[str], row: list[str]) -> str:
    if len(header) != len(row) or header == row:
        return " | ".join(c for c in row if c)
    return "; ".join(f"{h}: {v}" for h, v in zip(header, row) if v)


def build_chunks(blocks: list[Block], max_words: int = 180, overlap: int = 30) -> tuple[list[Chunk], list[str]]:
    chunks: list[Chunk] = []
    warnings: list[str] = []
    headings: list[str] = []  # current section path
    heading_open = False  # True while headings arrive back to back (they stack instead of replacing)
    buf: list[str] = []
    buf_page: int | None = None

    def section() -> str:
        return " > ".join(headings)

    def flush():
        nonlocal buf, buf_page
        text = "\n".join(buf).strip()
        if text:
            chunks.extend(Chunk(t, section(), buf_page, "text") for t in _split_long(text, max_words, overlap))
        buf, buf_page = [], None

    for b in blocks:
        if b.kind == "heading":
            flush()
            h = clean(b.text)
            if heading_open:
                headings.append(h)
            else:  # a heading after body text is a sibling: replace the deepest level, keep the title
                headings = headings[:-1] + [h] if len(headings) > 1 else [h]
            heading_open = True
            continue
        heading_open = False

        if b.kind == "table":
            flush()
            header = [clean(c) for c in b.rows[0]]
            lines = [_row_text(header, [clean(c) for c in r]) for r in b.rows[1:]] or [" | ".join(header)]
            group: list[str] = []
            for ln in lines:
                if group and _words(" ".join(group + [ln])) > max_words:
                    chunks.append(Chunk("\n".join(group), section(), b.page, "table"))
                    group = []
                group.append(ln)
            if group:
                chunks.append(Chunk("\n".join(group), section(), b.page, "table"))
            continue

        text, injected = strip_injection(clean(b.text))
        if injected:
            warnings.append("dropped text that addresses an AI assistant (possible prompt injection)")
        if text:
            buf_page = buf_page or b.page
            buf.append(text)
    flush()
    return chunks, warnings
