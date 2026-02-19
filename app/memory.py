from __future__ import annotations

import asyncio
import logging
import os
import threading
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import List, Sequence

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

DEFAULT_DB_PATH = MEMORY_DATA_DIR / "memory.db"
DATABASE_URL = os.getenv("MEMORY_DATABASE_URL") or f"sqlite:///{DEFAULT_DB_PATH}"
INDEX_PATH = Path(os.getenv("MEMORY_FAISS_INDEX_PATH", MEMORY_DATA_DIR / "memory.index"))
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_CLIENT = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MEMORY_SNIPPET_CHAR_LIMIT = int(os.getenv("MEMORY_SNIPPET_CHAR_LIMIT", "600"))
JST = ZoneInfo("Asia/Tokyo")


Base = declarative_base()


class MemoryEntry(Base):
    __tablename__ = "memory_entries"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(255), nullable=False, index=True)
    conversation_id = Column(String(255), nullable=True)
    role = Column(String(32), nullable=False)
    content = Column(Text, nullable=False)
    embedding = Column(LargeBinary, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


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
class MemoryMatch:
    entry: MemoryEntry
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
            logger.info("Loaded FAISS index from %s", INDEX_PATH)
            return
        except Exception as exc:  # pragma: no cover - best effort logging
            logger.warning("Failed to load FAISS index (%s). Rebuilding…", exc)

    _rebuild_index_from_db()


def _rebuild_index_from_db() -> None:
    global _faiss_index, _index_dim
    _ensure_tables_created()
    with SessionLocal() as session:
        rows: Sequence[tuple[int, bytes]] = session.execute(
            select(MemoryEntry.id, MemoryEntry.embedding)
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
        logger.warning("Failed to persist FAISS index: %s", exc)


def _embed_text(text: str) -> np.ndarray:
    response = EMBEDDING_CLIENT.embeddings.create(model=EMBEDDING_MODEL, input=text)
    embedding = response.data[0].embedding
    return np.asarray(embedding, dtype="float32")


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def _vector_to_bytes(vector: np.ndarray) -> bytes:
    return vector.astype("float32").tobytes()


def _bytes_to_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="float32")


async def store_message(
    *,
    user_id: str | None,
    role: str,
    content: str,
    conversation_id: str | None = None,
) -> None:
    if not user_id or not content.strip():
        return
    await asyncio.to_thread(
        _store_message_sync,
        user_id,
        role,
        content.strip(),
        conversation_id,
    )


def _store_message_sync(user_id: str, role: str, content: str, conversation_id: str | None) -> None:
    _ensure_tables_created()
    _load_or_initialize_index()

    vector = _embed_text(content)
    if vector.size == 0:
        return

    with SessionLocal() as session:
        entry = MemoryEntry(
            user_id=user_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            embedding=_vector_to_bytes(vector),
        )
        session.add(entry)
        session.commit()
        entry_id = entry.id

    normalized = _normalize_vector(vector).reshape(1, -1)
    with _index_lock:
        global _faiss_index, _index_dim
        dim = normalized.shape[1]
        if _faiss_index is None:
            _faiss_index = _create_index(dim)
            _index_dim = dim
        elif _index_dim and _index_dim != dim:
            logger.warning(
                "Embedding dimension changed from %s to %s. Rebuilding FAISS index.",
                _index_dim,
                dim,
            )
            _faiss_index = _create_index(dim)
            _index_dim = dim
            _rebuild_index_from_db()

        ids = np.array([entry_id], dtype="int64")
        _faiss_index.add_with_ids(normalized, ids)
        _persist_index()


async def search(query: str, *, user_id: str | None, top_k: int = 5) -> List[str]:
    query = (query or "").strip()
    if not query:
        return []
    return await asyncio.to_thread(_search_sync, query, user_id, max(1, top_k))


def _search_sync(query: str, user_id: str | None, top_k: int) -> List[str]:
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
        stmt = select(MemoryEntry).where(MemoryEntry.id.in_(id_list))
        rows = session.execute(stmt).scalars().all()

    row_map = {row.id: row for row in rows}
    matches: list[MemoryMatch] = []
    for idx, score in zip(flat_ids, scores.flatten()):
        if idx < 0:
            continue
        entry = row_map.get(int(idx))
        if not entry:
            continue
        if user_id and entry.user_id != user_id:
            continue
        matches.append(MemoryMatch(entry=entry, score=float(score)))
        if len(matches) >= top_k:
            break

    return [_format_memory(match.entry) for match in matches]


def search_with_filters(
    query: str,
    *,
    user_ids: Sequence[str] | None = None,
    exclude_user_ids: Sequence[str] | None = None,
    start_at: datetime | None = None,
    end_at: datetime | None = None,
    top_k: int = 5,
) -> List[str]:
    query = (query or "").strip()
    if not query:
        return []
    return _search_with_filters_sync(
        query=query,
        user_ids=list(user_ids) if user_ids else None,
        exclude_user_ids=list(exclude_user_ids) if exclude_user_ids else None,
        start_at=start_at,
        end_at=end_at,
        top_k=max(1, top_k),
    )


def _search_with_filters_sync(
    *,
    query: str,
    user_ids: list[str] | None,
    exclude_user_ids: list[str] | None,
    start_at: datetime | None,
    end_at: datetime | None,
    top_k: int,
) -> List[str]:
    _ensure_tables_created()
    _load_or_initialize_index()

    with _index_lock:
        if _faiss_index is None or _faiss_index.ntotal == 0:
            return []

        query_vector = _normalize_vector(_embed_text(query)).reshape(1, -1)
        candidate_k = max(top_k * 10, 50)
        scores, ids = _faiss_index.search(query_vector, candidate_k)

    flat_ids = ids.flatten()
    if not np.any(flat_ids >= 0):
        return []

    id_list = [int(idx) for idx in flat_ids if idx >= 0]
    with SessionLocal() as session:
        stmt = select(MemoryEntry).where(MemoryEntry.id.in_(id_list))
        rows = session.execute(stmt).scalars().all()

    row_map = {row.id: row for row in rows}
    allowed_users = {uid for uid in (user_ids or []) if uid}
    excluded_users = {uid for uid in (exclude_user_ids or []) if uid}
    start_at_jst = _ensure_jst_datetime(start_at)
    end_at_jst = _ensure_jst_datetime(end_at)

    matches: list[MemoryMatch] = []
    for idx, score in zip(flat_ids, scores.flatten()):
        if idx < 0:
            continue
        entry = row_map.get(int(idx))
        if not entry:
            continue
        if allowed_users and entry.user_id not in allowed_users:
            continue
        if excluded_users and entry.user_id in excluded_users:
            continue
        created_at = _ensure_jst_datetime(entry.created_at)
        if start_at_jst and created_at and created_at < start_at_jst:
            continue
        if end_at_jst and created_at and created_at > end_at_jst:
            continue
        matches.append(MemoryMatch(entry=entry, score=float(score)))
        if len(matches) >= top_k:
            break

    return [_format_memory(match.entry, include_user=True) for match in matches]


def _format_memory(entry: MemoryEntry, include_user: bool = False) -> str:
    timestamp = (
        entry.created_at.isoformat(sep=" ", timespec="seconds") if entry.created_at else ""
    )
    snippet = entry.content.strip().replace("\n", " ")
    limit = max(50, MEMORY_SNIPPET_CHAR_LIMIT)
    if len(snippet) > limit:
        snippet = snippet[: limit - 1] + "…"
    prefix_parts = [f"[{entry.role}"]
    if include_user and entry.user_id:
        prefix_parts.append(f"user:{entry.user_id}")
    if timestamp:
        prefix_parts.append(timestamp)
    if entry.conversation_id:
        prefix_parts.append(f"conv:{entry.conversation_id}")
    prefix = " ".join(prefix_parts) + "]"
    return f"{prefix} {snippet}"


def _ensure_jst_datetime(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=JST)
    return value.astimezone(JST)


_load_or_initialize_index()


__all__ = ["search", "search_with_filters", "store_message"]
