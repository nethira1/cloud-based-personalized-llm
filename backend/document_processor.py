"""
Handles turning uploaded files (PDF, DOCX, TXT, MD, and audio/video files,
which are transcribed automatically) into clean text, then splitting that
text into overlapping chunks suitable for embedding.
"""

import re
from pathlib import Path
from typing import List, Dict, Optional, Callable

from pypdf import PdfReader
from docx import Document as DocxDocument

from transcriber import MEDIA_EXTENSIONS, transcribe


def extract_text(file_path: str, filename: str, progress_cb: Optional[Callable] = None) -> str:
    """Extract raw text from a supported file type."""
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        return _extract_pdf(file_path)
    elif ext == ".docx":
        return _extract_docx(file_path)
    elif ext in (".txt", ".md"):
        return Path(file_path).read_text(encoding="utf-8", errors="ignore")
    elif ext in MEDIA_EXTENSIONS:
        return transcribe(file_path, filename, progress_cb=progress_cb)
    else:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: .pdf, .docx, .txt, .md, "
            f"plus audio/video ({', '.join(sorted(MEDIA_EXTENSIONS))})"
        )


def _extract_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"[Page {i + 1}]\n{text}")
    return "\n\n".join(pages)


def _extract_docx(file_path: str) -> str:
    doc = DocxDocument(file_path)
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    # also pull table content, since notes/specs often live in tables
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n\n".join(parts)


def clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 150,
    source: str = "",
) -> List[Dict]:
    """
    Split text into overlapping chunks by word count. Overlap preserves context
    across chunk boundaries so answers don't lose meaning mid-sentence.
    Returns a list of {"text": ..., "source": ..., "chunk_index": ...}.
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    idx = 0
    step = max(chunk_size - overlap, 1)

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk_str = " ".join(chunk_words).strip()
        if chunk_str:
            chunks.append(
                {
                    "text": chunk_str,
                    "source": source,
                    "chunk_index": idx,
                }
            )
            idx += 1
        if end == len(words):
            break
        start += step

    return chunks


def process_file(file_path: str, filename: str, progress_cb: Optional[Callable] = None) -> List[Dict]:
    """Full pipeline: extract -> clean -> chunk. Returns list of chunk dicts."""
    raw = extract_text(file_path, filename, progress_cb=progress_cb)
    cleaned = clean_text(raw)
    if not cleaned:
        raise ValueError("No extractable text found in this file.")
    return chunk_text(cleaned, source=filename)
