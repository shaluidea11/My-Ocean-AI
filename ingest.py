"""Load supported document formats and split text into citation-preserving chunks."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md", ".csv"}


def chunk_text(
    text: str,
    *,
    doc: str,
    page: int,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[dict[str, Any]]:
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    words = text.split()
    chunks: list[dict[str, Any]] = []
    start = 0
    while start < len(words):
        end = start
        length = 0
        while end < len(words) and length + len(words[end]) + (end > start) <= chunk_size:
            length += len(words[end]) + (end > start)
            end += 1
        if end == start:
            end += 1
        chunks.append({"doc": doc, "page": page, "text": " ".join(words[start:end])})
        if end == len(words):
            break
        next_start = end
        retained = 0
        while next_start > start and retained < overlap:
            next_start -= 1
            retained += len(words[next_start]) + (next_start < end - 1)
        start = max(start + 1, next_start)
    return chunks


def _read_pages(path: Path) -> list[tuple[int, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        return [(index, page.extract_text() or "") for index, page in enumerate(PdfReader(path).pages, 1)]
    if suffix in {".txt", ".md"}:
        return [(1, path.read_text(encoding="utf-8", errors="replace"))]
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8-sig", errors="replace") as stream:
            rows = csv.DictReader(stream)
            text = "\n".join(
                ", ".join(f"{key}: {value}" for key, value in row.items() if key and value)
                for row in rows
            )
        return [(1, text)]
    raise ValueError(f"Unsupported document type: {path.suffix}")


def load_documents(
    source: str | Path,
    *,
    chunk_size: int = 800,
    overlap: int = 120,
    exclude_names: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Read one supported file or all supported files under a directory."""
    source_path = Path(source)
    excluded = {name.casefold() for name in (exclude_names or set())}
    paths = ([source_path] if source_path.is_file() and source_path.name.casefold() not in excluded else []) if source_path.is_file() else sorted(
        path for path in source_path.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        and path.name.casefold() not in excluded
    )
    chunks: list[dict[str, Any]] = []
    for path in paths:
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(f"Unsupported document type: {path.suffix}")
        for page, text in _read_pages(path):
            chunks.extend(
                chunk_text(text, doc=path.name, page=page, chunk_size=chunk_size, overlap=overlap)
            )
    return chunks