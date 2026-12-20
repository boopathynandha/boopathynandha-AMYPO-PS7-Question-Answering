"""Document loading and chunking. Pure Python, no ML dependencies.

Chunks follow the document's own structure: each section heading is kept and
prepended to every chunk of that section, so a retrieved passage always says
what it is about (e.g. "ATTENDANCE POLICY ..."). CSV files become one chunk
per row, which keeps structured records (grades, schedules) addressable.
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".csv"}
MIN_CHUNK_WORDS = 10

# split after . ! ? but not after common abbreviations such as "Rs." or "Dr."
_SENTENCE_SPLIT = re.compile(
    r"(?<=[.!?])(?<!\bRs\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bMrs\.)(?<!\bNo\.)\s+"
)


@dataclass(frozen=True)
class Chunk:
    record_id: str
    source: str
    text: str


def read_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    if ext == ".docx":
        import docx

        document = docx.Document(str(path))
        parts = [p.text for p in document.paragraphs]
        for table in document.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        return "\n".join(parts)
    return path.read_text(encoding="utf-8", errors="ignore")


def _is_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 80:
        return False
    if s.startswith("#"):
        return True
    letters = [c for c in s if c.isalpha()]
    return (
        len(letters) >= 4
        and all(c.isupper() for c in letters)
        and not s.endswith((".", ",", ";"))
    )


def _split_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    heading, buf = "", []
    for line in text.splitlines():
        if _is_heading(line):
            if buf:
                sections.append((heading, " ".join(buf)))
            heading, buf = line.strip().lstrip("#").strip(), []
        elif line.strip():
            buf.append(line.strip())
    if buf:
        sections.append((heading, " ".join(buf)))
    return sections


def _pack_sentences(body: str, max_words: int, overlap: int) -> list[str]:
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(body) if s.strip()]
    chunks: list[str] = []
    current: list[str] = []
    words = 0
    for sentence in sentences:
        n = len(sentence.split())
        if current and words + n > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap:] if overlap else []
            words = sum(len(x.split()) for x in current)
        current.append(sentence)
        words += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_document(text: str, source: str, max_words: int = 110, overlap_sentences: int = 1) -> list[Chunk]:
    raw: list[str] = []
    for heading, body in _split_sections(text):
        for piece in _pack_sentences(body, max_words, overlap_sentences):
            raw.append(f"{heading}\n{piece}" if heading else piece)
    kept = [c for c in raw if len(c.split()) >= MIN_CHUNK_WORDS] or raw
    return [Chunk(f"{source}#chunk{i}", source, c) for i, c in enumerate(kept)]


def chunk_csv(text: str, source: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for i, row in enumerate(csv.DictReader(io.StringIO(text)), start=1):
        parts = [f"{k.strip()}: {str(v).strip()}" for k, v in row.items() if k and v not in (None, "")]
        if parts:
            chunks.append(Chunk(f"{source}#row{i}", source, "; ".join(parts)))
    return chunks


def load_chunks(path: Path, max_words: int = 110) -> list[Chunk]:
    text = read_text(path)
    if path.suffix.lower() == ".csv":
        return chunk_csv(text, path.name)
    return chunk_document(text, path.name, max_words=max_words)
