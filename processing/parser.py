"""Document text extraction, cleaning, normalization, and chunking."""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import pymupdf

logger = logging.getLogger(__name__)


def _extract_pdf(path: Path) -> str:
    try:
        with pymupdf.open(path) as doc:
            if doc.is_encrypted:
                logger.warning("Skipping password-protected PDF: %s", path.name)
                return ""
            return "\n".join(page.get_text("text") for page in doc)
    except Exception as exc:
        logger.warning("Skipping unreadable PDF %s: %s", path.name, exc)
        return ""


def _extract_docx(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paragraphs = []
        for p in root.findall(".//w:p", ns):
            texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
            if texts:
                paragraphs.append("".join(texts))
        return "\n".join(paragraphs)
    except Exception as exc:
        logger.warning("Skipping unreadable DOCX %s: %s", path.name, exc)
        return ""


def _extract_txt(path: Path) -> str:
    raw = path.read_bytes()
    if not raw:
        return ""
    for enc in ("utf-8", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def extract_text(path: Path, mime_type: str = "") -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf" or mime_type == "application/pdf":
        return _extract_pdf(path)
    if suffix == ".docx" or "wordprocessingml" in mime_type:
        return _extract_docx(path)
    return _extract_txt(path)


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[\r\t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ ]{2,}", " ", text)
    return text.strip()


def chunk_text(text: str, size: int = 180, overlap: int = 35) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    chunks: list[str] = []
    for i in range(0, len(words), step):
        chunks.append(" ".join(words[i : i + size]))
        if i + size >= len(words):
            break
    return chunks


def process_document(doc: dict[str, Any], chunk_size: int = 180, overlap: int = 35) -> list[dict[str, Any]]:
    """Extract, clean, chunk a document, and attach required metadata."""
    raw = extract_text(Path(doc["local_path"]), doc.get("mime_type", ""))
    cleaned = clean_text(raw)
    if not cleaned:
        return []

    chunks = chunk_text(cleaned, size=chunk_size, overlap=overlap)
    return [
        {
            "chunk_text": chunk,
            "doc_id": doc["doc_id"],
            "file_name": doc["file_name"],
            "source": doc.get("source", "gdrive"),
            "modified_time": doc.get("modified_time", ""),
            "chunk_index": idx,
        }
        for idx, chunk in enumerate(chunks)
    ]
