from __future__ import annotations

import asyncio
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
from typing import Callable, Dict, Iterable, List, Sequence

import faiss  # type: ignore
import numpy as np
from openai import OpenAI
from sqlalchemy import (
    Column,
    DateTime,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    func,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import declarative_base, sessionmaker

logger = logging.getLogger(__name__)

APP_ROOT = Path(os.getenv("CHAINLIT_APP_ROOT", Path(__file__).resolve().parents[1]))
MEMORY_DATA_DIR = Path(os.getenv("MEMORY_DATA_DIR", APP_ROOT / ".chainlit"))
MEMORY_DATA_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_DB_PATH = MEMORY_DATA_DIR / "google_drive.db"
DATABASE_URL = os.getenv("MEMORY_DATABASE_URL") or f"sqlite:///{DEFAULT_DB_PATH}"
INDEX_PATH = MEMORY_DATA_DIR / "google_drive.index"
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_CLIENT = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
CONTENT_CHAR_LIMIT = int(os.getenv("MEMORY_SNIPPET_CHAR_LIMIT", "2000"))
EMBED_CHUNK_CHARS = 2000
EMBED_BATCH_SIZE = 16

Base = declarative_base()


class GoogleDriveEntry(Base):
    __tablename__ = "google_drive_entries"
    __table_args__ = (
        UniqueConstraint("user_id", "file_id", name="uq_google_drive_user_file"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(255), nullable=False, index=True)
    folder_id = Column(String(255), nullable=False, index=True)
    file_id = Column(String(255), nullable=False, index=True)
    file_name = Column(String(512), nullable=False, default="")
    content = Column(Text, nullable=False, default="")
    embedding = Column(LargeBinary, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


def _build_engine(database_url: str) -> Engine:
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(database_url, connect_args=connect_args, future=True)


engine = _build_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
_TABLES_READY = False

_faiss_index: faiss.Index | None = None
_index_lock = threading.Lock()
_index_dim: int | None = None


@dataclass(frozen=True)
class GoogleDriveMatch:
    entry: GoogleDriveEntry
    score: float


def _ensure_tables_created() -> None:
    global _TABLES_READY
    if _TABLES_READY:
        return
    Base.metadata.create_all(bind=engine)
    _TABLES_READY = True


def _load_or_initialize_index() -> None:
    global _faiss_index, _index_dim
    if _faiss_index is not None:
        return
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    if INDEX_PATH.exists():
        try:
            _faiss_index = faiss.read_index(str(INDEX_PATH))
            _index_dim = _faiss_index.d
            logger.info("Loaded GoogleDrive FAISS index from %s", INDEX_PATH)
            return
        except Exception as exc:  # pragma: no cover - best effort logging
            logger.warning("Failed to load GoogleDrive FAISS index (%s). Rebuilding…", exc)

    _rebuild_index_from_db()


def _rebuild_index_from_db() -> None:
    global _faiss_index, _index_dim
    _ensure_tables_created()
    with SessionLocal() as session:
        rows: Sequence[tuple[int, bytes]] = session.execute(
            select(GoogleDriveEntry.id, GoogleDriveEntry.embedding)
        ).all()

    if not rows:
        _faiss_index = None
        _index_dim = None
        return

    vectors: list[np.ndarray] = []
    ids: list[int] = []
    dim: int | None = None
    for row_id, blob in rows:
        vec = _bytes_to_vector(blob)
        if vec.size == 0:
            continue
        if dim is None:
            dim = vec.shape[0]
        if vec.shape[0] != dim:
            logger.warning("Skipping embedding with mismatched dimension for record %s", row_id)
            continue
        vectors.append(_normalize_vector(vec))
        ids.append(row_id)

    if not vectors:
        _faiss_index = None
        _index_dim = None
        return

    index = _create_index(dim)
    index.add_with_ids(np.array(vectors, dtype="float32"), np.array(ids, dtype="int64"))
    _faiss_index = index
    _index_dim = dim
    _persist_index()


def _create_index(dimension: int) -> faiss.IndexIDMap2:
    quantizer = faiss.IndexFlatIP(dimension)
    return faiss.IndexIDMap2(quantizer)


def _persist_index() -> None:
    if _faiss_index is None:
        return
    try:
        faiss.write_index(_faiss_index, str(INDEX_PATH))
    except Exception as exc:  # pragma: no cover - persistence failures are logged
        logger.warning("Failed to persist GoogleDrive FAISS index: %s", exc)


def _embed_text(text: str) -> np.ndarray:
    response = EMBEDDING_CLIENT.embeddings.create(model=EMBEDDING_MODEL, input=text)
    embedding = response.data[0].embedding
    return np.asarray(embedding, dtype="float32")


def _embed_texts(texts: Sequence[str]) -> list[np.ndarray]:
    if not texts:
        return []
    vectors: list[np.ndarray] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start : start + EMBED_BATCH_SIZE]
        response = EMBEDDING_CLIENT.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        ordered = sorted(response.data, key=lambda item: item.index)
        for item in ordered:
            vectors.append(np.asarray(item.embedding, dtype="float32"))
    return vectors


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def _vector_to_bytes(vector: np.ndarray) -> bytes:
    return vector.astype("float32").tobytes()


def _bytes_to_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="float32")


def _build_document_text(file_name: str, content: str) -> str:
    name = (file_name or "").strip()
    body = (content or "").strip()
    if name:
        return f"{name}\n{body}".strip()
    return body


def _chunk_text(text: str, chunk_size: int) -> list[str]:
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]
    return [cleaned[idx : idx + chunk_size] for idx in range(0, len(cleaned), chunk_size)]


def _embed_document(text: str) -> np.ndarray | None:
    chunks = _chunk_text(text, EMBED_CHUNK_CHARS)
    if not chunks:
        return None
    vectors: list[np.ndarray] = []
    for vec in _embed_texts(chunks):
        if vec.size == 0:
            continue
        vectors.append(_normalize_vector(vec))
    if not vectors:
        return None
    stacked = np.stack(vectors, axis=0)
    averaged = np.mean(stacked, axis=0)
    return _normalize_vector(averaged)


async def index_documents(
    *,
    user_id: str | None,
    folder_id: str,
    documents: Iterable[Dict[str, str]],
    progress_callback: Callable[[int, int], None] | None = None,
) -> None:
    if not user_id:
        return
    await asyncio.to_thread(
        _index_documents_sync,
        user_id,
        folder_id,
        list(documents),
        progress_callback,
    )


def _index_documents_sync(
    user_id: str,
    folder_id: str,
    documents: List[Dict[str, str]],
    progress_callback: Callable[[int, int], None] | None = None,
) -> None:
    _ensure_tables_created()
    _load_or_initialize_index()

    deduped: Dict[str, Dict[str, str]] = {}
    for doc in documents:
        file_id = str(doc.get("id") or "").strip()
        if not file_id or file_id in deduped:
            continue
        deduped[file_id] = doc

    doc_ids = set(deduped.keys())

    total_docs = len(deduped)
    processed = 0

    with SessionLocal() as session:
        existing_rows = session.execute(
            select(GoogleDriveEntry).where(
                GoogleDriveEntry.user_id == user_id,
                GoogleDriveEntry.file_id.in_(doc_ids),
            )
        ).scalars().all()
        existing_map = {row.file_id: row for row in existing_rows}

        existing_rows_in_folder = session.execute(
            select(GoogleDriveEntry).where(
                GoogleDriveEntry.user_id == user_id,
                GoogleDriveEntry.folder_id == folder_id,
            )
        ).scalars().all()

        for row in existing_rows_in_folder:
            if row.file_id not in doc_ids:
                session.delete(row)

        for file_id, doc in deduped.items():
            try:
                file_name = str(doc.get("name") or "").strip()
                content = str(doc.get("content") or "").strip()
                if not content:
                    continue
                text = _build_document_text(file_name, content)
                try:
                    vector = _embed_document(text)
                except Exception as exc:
                    logger.warning("Failed to embed GoogleDrive file %s: %s", file_id, exc)
                    continue
                if vector is None:
                    continue

                row = existing_map.get(file_id)
                if row:
                    row.file_name = file_name
                    row.folder_id = folder_id
                    row.content = content
                    row.embedding = _vector_to_bytes(vector)
                else:
                    session.add(
                        GoogleDriveEntry(
                            user_id=user_id,
                            folder_id=folder_id,
                            file_id=file_id,
                            file_name=file_name,
                            content=content,
                            embedding=_vector_to_bytes(vector),
                        )
                    )
            finally:
                processed += 1
                if progress_callback:
                    progress_callback(processed, total_docs)

        session.commit()

    with _index_lock:
        _rebuild_index_from_db()


def prepare_google_drive_entries(
    *,
    user_id: str,
    folder_id: str,
    file_ids: Sequence[str],
) -> None:
    if not user_id:
        return
    _ensure_tables_created()
    keep_ids = {str(file_id).strip() for file_id in file_ids if str(file_id).strip()}
    with SessionLocal() as session:
        if not keep_ids:
            rows = session.execute(
                select(GoogleDriveEntry).where(
                    GoogleDriveEntry.user_id == user_id,
                    GoogleDriveEntry.folder_id == folder_id,
                )
            ).scalars().all()
        else:
            rows = session.execute(
                select(GoogleDriveEntry).where(
                    GoogleDriveEntry.user_id == user_id,
                    GoogleDriveEntry.folder_id == folder_id,
                    ~GoogleDriveEntry.file_id.in_(keep_ids),
                )
            ).scalars().all()
        for row in rows:
            session.delete(row)
        session.commit()


def get_google_drive_entry_updated_at(
    *,
    user_id: str,
    folder_id: str,
    file_ids: Sequence[str],
) -> Dict[str, datetime]:
    if not user_id or not file_ids:
        return {}
    _ensure_tables_created()
    target_ids = [str(file_id).strip() for file_id in file_ids if str(file_id).strip()]
    if not target_ids:
        return {}
    with SessionLocal() as session:
        rows: Sequence[tuple[str, datetime]] = session.execute(
            select(GoogleDriveEntry.file_id, GoogleDriveEntry.updated_at).where(
                GoogleDriveEntry.user_id == user_id,
                GoogleDriveEntry.folder_id == folder_id,
                GoogleDriveEntry.file_id.in_(target_ids),
            )
        ).all()
    return {str(file_id): updated_at for file_id, updated_at in rows if file_id and updated_at}


def delete_google_drive_entries_by_folder_id(
    *,
    user_id: str,
    folder_id: str,
) -> int:
    if not user_id:
        return 0
    target_id = (folder_id or "").strip()
    if not target_id:
        return 0
    _ensure_tables_created()
    with SessionLocal() as session:
        rows = session.execute(
            select(GoogleDriveEntry).where(
                GoogleDriveEntry.user_id == user_id,
                GoogleDriveEntry.folder_id == target_id,
            )
        ).scalars().all()
        deleted_count = len(rows)
        for row in rows:
            session.delete(row)
        session.commit()
    return deleted_count


def index_document(
    *,
    user_id: str,
    folder_id: str,
    document: Dict[str, str],
) -> bool:
    if not user_id:
        return False
    file_id = str(document.get("id") or "").strip()
    if not file_id:
        return False
    file_name = str(document.get("name") or "").strip()
    content = str(document.get("content") or "").strip()
    if not content:
        return False
    text = _build_document_text(file_name, content)
    try:
        vector = _embed_document(text)
    except Exception as exc:
        logger.warning("Failed to embed GoogleDrive file %s: %s", file_id, exc)
        return False
    if vector is None:
        return False

    _ensure_tables_created()
    with SessionLocal() as session:
        row = session.execute(
            select(GoogleDriveEntry).where(
                GoogleDriveEntry.user_id == user_id,
                GoogleDriveEntry.file_id == file_id,
            )
        ).scalar_one_or_none()
        if row:
            row.file_name = file_name
            row.folder_id = folder_id
            row.content = content
            row.embedding = _vector_to_bytes(vector)
        else:
            session.add(
                GoogleDriveEntry(
                    user_id=user_id,
                    folder_id=folder_id,
                    file_id=file_id,
                    file_name=file_name,
                    content=content,
                    embedding=_vector_to_bytes(vector),
                )
            )
        session.commit()
    return True


def upsert_documents(
    *,
    user_id: str,
    folder_id: str,
    documents: Sequence[Dict[str, str]],
) -> int:
    if not user_id:
        return 0
    _ensure_tables_created()

    deduped: Dict[str, Dict[str, str]] = {}
    for doc in documents:
        file_id = str(doc.get("id") or "").strip()
        if not file_id or file_id in deduped:
            continue
        deduped[file_id] = doc
    if not deduped:
        return 0

    file_ids = list(deduped.keys())
    indexed_count = 0
    with SessionLocal() as session:
        existing_rows = session.execute(
            select(GoogleDriveEntry).where(
                GoogleDriveEntry.user_id == user_id,
                GoogleDriveEntry.file_id.in_(file_ids),
            )
        ).scalars().all()
        existing_map = {row.file_id: row for row in existing_rows}

        for file_id, doc in deduped.items():
            file_name = str(doc.get("name") or "").strip()
            content = str(doc.get("content") or "").strip()
            if not content:
                continue
            text = _build_document_text(file_name, content)
            try:
                vector = _embed_document(text)
            except Exception as exc:
                logger.warning("Failed to embed GoogleDrive file %s: %s", file_id, exc)
                continue
            if vector is None:
                continue
            row = existing_map.get(file_id)
            if row:
                row.file_name = file_name
                row.folder_id = folder_id
                row.content = content
                row.embedding = _vector_to_bytes(vector)
            else:
                session.add(
                    GoogleDriveEntry(
                        user_id=user_id,
                        folder_id=folder_id,
                        file_id=file_id,
                        file_name=file_name,
                        content=content,
                        embedding=_vector_to_bytes(vector),
                    )
                )
            indexed_count += 1
        session.commit()
    return indexed_count


def finalize_google_drive_index() -> None:
    with _index_lock:
        _rebuild_index_from_db()


async def search_documents(
    query: str,
    *,
    user_id: str | None,
    top_k: int = 5,
) -> List[GoogleDriveEntry]:
    query = (query or "").strip()
    if not query:
        return []
    return await asyncio.to_thread(_search_sync, query, user_id, max(1, top_k))


def search_documents_sync(
    query: str,
    *,
    user_id: str | None,
    top_k: int = 5,
) -> List[GoogleDriveEntry]:
    query = (query or "").strip()
    if not query:
        return []
    return _search_sync(query, user_id, max(1, top_k))


def _search_sync(query: str, user_id: str | None, top_k: int) -> List[GoogleDriveEntry]:
    _ensure_tables_created()
    _load_or_initialize_index()

    with _index_lock:
        if _faiss_index is None or _faiss_index.ntotal == 0:
            return []

        query_vector = _normalize_vector(_embed_text(query)).reshape(1, -1)
        scores, ids = _faiss_index.search(query_vector, top_k * 3)

    flat_ids = ids.flatten()
    if not np.any(flat_ids >= 0):
        return []

    id_list = [int(idx) for idx in flat_ids if idx >= 0]
    with SessionLocal() as session:
        stmt = select(GoogleDriveEntry).where(GoogleDriveEntry.id.in_(id_list))
        rows = session.execute(stmt).scalars().all()

    row_map = {row.id: row for row in rows}
    matches: list[GoogleDriveMatch] = []
    for idx, score in zip(flat_ids, scores.flatten()):
        if idx < 0:
            continue
        entry = row_map.get(int(idx))
        if not entry:
            continue
        if user_id and entry.user_id != user_id:
            continue
        matches.append(GoogleDriveMatch(entry=entry, score=float(score)))
        if len(matches) >= top_k:
            break

    return [match.entry for match in matches]


def format_document_snippet(entry: GoogleDriveEntry) -> str:
    content = (entry.content or "").strip().replace("\n", " ")
    if len(content) > CONTENT_CHAR_LIMIT:
        content = content[: CONTENT_CHAR_LIMIT - 1] + "…"
    return f"{entry.file_name} ({entry.file_id})\n{content}".strip()


_load_or_initialize_index()


__all__ = [
    "index_documents",
    "index_document",
    "prepare_google_drive_entries",
    "get_google_drive_entry_updated_at",
    "delete_google_drive_entries_by_folder_id",
    "finalize_google_drive_index",
    "upsert_documents",
    "search_documents",
    "search_documents_sync",
    "format_document_snippet",
    "GoogleDriveEntry",
]
