from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from .models import Chunk, Document
from .utils import excerpt, normalize

SUPPORTED_SUFFIXES = {".pdf", ".csv", ".txt", ".md", ".json"}


def load_documents(paths: list[str | Path]) -> list[Document]:
    documents: list[Document] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise ValueError(f"Unsupported document type: {suffix}")
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n\n".join(pages)
            kind = "pdf"
        elif suffix == ".csv":
            text = _csv_to_text(path.read_text(encoding="utf-8-sig", errors="replace"))
            kind = "csv"
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
            kind = suffix.lstrip(".")
        documents.append(
            Document(
                name=path.name,
                text=text,
                kind=kind,
                metadata={"path": str(path), "size_bytes": path.stat().st_size},
            )
        )
    return documents


def load_uploaded_documents(files: list[Any], temp_dir: Path) -> list[Document]:
    temp_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for file in files:
        name = Path(getattr(file, "name", "uploaded.txt")).name
        target = temp_dir / name
        if hasattr(file, "getbuffer"):
            target.write_bytes(file.getbuffer())
        else:
            target.write_bytes(file.read())
        paths.append(target)
    return load_documents(paths)


def _csv_to_text(content: str) -> str:
    reader = csv.DictReader(io.StringIO(content))
    if not reader.fieldnames:
        return content
    lines = ["Columns: " + ", ".join(reader.fieldnames)]
    for index, row in enumerate(reader, start=1):
        cells = [f"{key}={value}" for key, value in row.items() if value not in (None, "")]
        lines.append(f"Row {index}: " + "; ".join(cells))
    return "\n".join(lines)


def document_inventory(documents: list[Document]) -> str:
    lines = []
    for document in documents:
        preview = excerpt(re.sub(r"\s+", " ", document.text), 220)
        lines.append(f"- {document.name} ({document.kind}, {len(document.text)} chars): {preview}")
    return "\n".join(lines) or "No documents supplied."


def document_excerpts(
    documents: list[Document],
    per_document: int = 3,
    max_chars: int = 2400,
) -> str:
    blocks: list[str] = []
    for document in documents:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n", document.text) if p.strip()]
        selected = paragraphs[:per_document]
        if len(paragraphs) > per_document:
            step = max(1, len(paragraphs) // per_document)
            selected = paragraphs[::step][:per_document]
        body = "\n".join(excerpt(p, 420) for p in selected)
        if len(body) > max_chars:
            body = body[:max_chars].rstrip() + "..."
        blocks.append(f"DOCUMENT: {document.name}\n{body}")
    return "\n\n".join(blocks) or "No documents supplied."


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 900,
    chunk_overlap: int = 140,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        text = re.sub(r"\n{3,}", "\n\n", document.text).strip()
        if not text:
            continue
        start = 0
        index = 0
        while start < len(text):
            end = min(len(text), start + max(200, chunk_size))
            if end < len(text):
                boundary = max(text.rfind("\n\n", start, end), text.rfind(". ", start, end))
                if boundary > start + chunk_size // 2:
                    end = boundary + 1
            body = text[start:end].strip()
            if body:
                chunks.append(
                    Chunk(
                        doc_name=document.name,
                        chunk_id=f"{document.name}::{index:03d}",
                        text=body,
                        start=start,
                        end=end,
                    )
                )
                index += 1
            if end >= len(text):
                break
            start = max(start + 1, end - max(0, chunk_overlap))
    return chunks
