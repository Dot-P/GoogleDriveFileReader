from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List

from llama_index.core import SimpleDirectoryReader
from llama_index.core.schema import Document

from app.services.doc_reader import AntiwordDocReader, DocxReader

logger = logging.getLogger(__name__)


def load_uploaded_documents(paths: Iterable[str]) -> List[Document]:
    input_files: list[str] = []
    for raw in paths:
        if not raw:
            continue
        path = Path(raw)
        if not path.exists():
            logger.warning("Uploaded file not found: %s", raw)
            continue
        input_files.append(str(path))

    if not input_files:
        return []

    reader = SimpleDirectoryReader(
        input_files=input_files,
        file_extractor=_build_file_extractor(),
        raise_on_error=False,
    )
    try:
        return reader.load_data()
    except Exception as exc:
        logger.warning("Failed to read uploaded documents: %s", exc)
        return []


def format_uploaded_documents(documents: Iterable[Document]) -> List[str]:
    formatted: list[str] = []
    for doc in documents:
        text = (doc.text or "").strip()
        if not text:
            continue
        metadata = doc.metadata or {}
        name = (metadata.get("file_name") or metadata.get("file_path") or "").strip()
        if name:
            formatted.append(f"{name}\n{text}".strip())
        else:
            formatted.append(text)
    return formatted


def _build_file_extractor() -> dict[str, object]:
    return {
        ".doc": AntiwordDocReader(),
        ".docx": DocxReader(),
    }


__all__ = ["load_uploaded_documents", "format_uploaded_documents"]
