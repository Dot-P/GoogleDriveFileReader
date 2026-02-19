from __future__ import annotations

import hashlib
import os
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Sequence

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    inspect,
    select,
    text,
)
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy import create_engine

APP_ROOT = Path(os.getenv("CHAINLIT_APP_ROOT", Path(__file__).resolve().parents[1]))
DEFAULT_DB_PATH = (APP_ROOT / ".chainlit" / "auth.db").resolve()
DATABASE_URL = os.getenv("AUTH_DATABASE_URL") or f"sqlite:///{DEFAULT_DB_PATH}"


def _build_engine(database_url: str) -> Engine:
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(database_url, connect_args=connect_args, future=True)


engine = _build_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
Base = declarative_base()
_TABLES_INITIALIZED = False


class AuthUserModel(Base):
    __tablename__ = "auth_users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(50), nullable=False, default="user")
    provider = Column(String(50), nullable=False, default="credentials")


class UserGuidPromptModel(Base):
    __tablename__ = "user_guid_prompts"
    __table_args__ = (UniqueConstraint("username", "mcp_key", name="uq_guid_user_mcp"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(255), nullable=False, index=True)
    mcp_key = Column(String(255), nullable=False)
    prompt = Column(Text, nullable=False, default="")
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class UserMcpSettingModel(Base):
    __tablename__ = "user_mcp_settings"
    __table_args__ = (UniqueConstraint("username", "mcp_key", name="uq_mcp_settings_user_mcp"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(255), nullable=False, index=True)
    mcp_key = Column(String(255), nullable=False)
    enabled = Column(Boolean, nullable=False, default=False)
    aws_access_key_id = Column(String(255), nullable=True)
    aws_secret_access_key = Column(String(255), nullable=True)
    google_drive_folder_id = Column(String(255), nullable=True)
    bitbucket_api_token = Column(String(255), nullable=True)
    bitbucket_email = Column(String(255), nullable=True)
    google_drive_refresh_token = Column(Text, nullable=True)
    google_drive_access_token = Column(Text, nullable=True)
    google_drive_token_expires_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class UserSettingsModel(Base):
    __tablename__ = "user_settings"
    __table_args__ = (UniqueConstraint("username", name="uq_user_settings_username"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(255), nullable=False, index=True)
    activity_search_visible = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class GoogleDriveLoadHistoryModel(Base):
    __tablename__ = "google_drive_load_histories"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(255), nullable=False, index=True)
    folder_id = Column(String(255), nullable=False)
    folder_name = Column(String(512), nullable=True)
    status = Column(String(64), nullable=False, default="indexed")
    file_count = Column(Integer, nullable=False, default=0)
    processed_count = Column(Integer, nullable=False, default=0)
    total_count = Column(Integer, nullable=False, default=0)
    current_file_id = Column(String(255), nullable=True)
    current_file_name = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class GoogleDriveLoadHistoryFileModel(Base):
    __tablename__ = "google_drive_load_history_files"

    id = Column(Integer, primary_key=True, autoincrement=True)
    history_id = Column(Integer, nullable=False, index=True)
    file_id = Column(String(255), nullable=True)
    file_name = Column(Text, nullable=True)
    skip_reason = Column(Text, nullable=True)


@dataclass(frozen=True)
class AuthenticatedUser:
    username: str
    identifier: str
    role: str
    provider: str


@dataclass(frozen=True)
class UserGuidRecord:
    username: str
    mcp_key: str
    prompt: str
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class UserMcpSettingRecord:
    username: str
    mcp_key: str
    enabled: bool
    aws_access_key_id: Optional[str]
    aws_secret_access_key: Optional[str]
    google_drive_folder_id: Optional[str]
    bitbucket_api_token: Optional[str]
    bitbucket_email: Optional[str]
    google_drive_refresh_token: Optional[str]
    google_drive_access_token: Optional[str]
    google_drive_token_expires_at: Optional[datetime]
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class GoogleDriveLoadHistoryRecord:
    id: int
    username: str
    folder_id: str
    folder_name: Optional[str]
    status: str
    file_count: int
    processed_count: int
    total_count: int
    current_file_id: Optional[str]
    current_file_name: Optional[str]
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class GoogleDriveLoadHistoryFileRecord:
    id: int
    history_id: int
    file_id: Optional[str]
    file_name: Optional[str]
    skip_reason: Optional[str]


@dataclass(frozen=True)
class UserGuidUpdate:
    mcp_key: str
    prompt: str = ""


@dataclass(frozen=True)
class UserMcpSettingUpdate:
    mcp_key: str
    enabled: bool = False
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None
    google_drive_folder_id: Optional[str] = None
    bitbucket_api_token: Optional[str] = None
    bitbucket_email: Optional[str] = None


@dataclass(frozen=True)
class GoogleDriveTokenRecord:
    refresh_token: Optional[str]
    access_token: Optional[str]
    expires_at: Optional[datetime]


@dataclass(frozen=True)
class GoogleDriveLoadHistoryFileInput:
    file_id: str
    file_name: str
    skip_reason: Optional[str] = None


class UserAlreadyExistsError(Exception):
    """Raised when attempting to create a duplicated username."""


class InvalidUserDataError(Exception):
    """Raised when validation of user inputs fails."""


class InvalidGuidEntryError(Exception):
    """Raised when guid entries fail validation."""


class InvalidMcpSettingError(Exception):
    """Raised when MCP settings fail validation."""


def init_auth_db() -> None:
    """Create tables and ensure a default admin user exists."""
    _prepare_database(DATABASE_URL)
    Base.metadata.create_all(bind=engine)
    global _TABLES_INITIALIZED
    _TABLES_INITIALIZED = True
    _ensure_default_admin()


def authenticate_credentials(username: str, password: str) -> Optional[AuthenticatedUser]:
    """Validate credentials against the database."""
    hashed = _hash_password(password)
    with SessionLocal() as session:
        stmt = select(AuthUserModel).where(AuthUserModel.username == username)
        user = session.execute(stmt).scalar_one_or_none()
        if not user:
            return None
        if not secrets.compare_digest(user.password_hash, hashed):
            return None

        return AuthenticatedUser(
            username=user.username,
            identifier=user.username,
            role=user.role,
            provider=user.provider,
        )


def _ensure_default_admin() -> None:
    """Seed a default admin/admin account for local testing."""
    default_username = os.getenv("AUTH_DEFAULT_USERNAME", "admin")
    default_password = os.getenv("AUTH_DEFAULT_PASSWORD", "admin")
    default_role = os.getenv("AUTH_DEFAULT_ROLE", "admin")
    with SessionLocal() as session:
        stmt = select(AuthUserModel).where(AuthUserModel.username == default_username)
        if session.execute(stmt).scalar_one_or_none():
            return

        session.add(
            AuthUserModel(
                username=default_username,
                password_hash=_hash_password(default_password),
                role=default_role,
                provider="credentials",
            )
        )
        session.commit()


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def create_user(username: str, password: str, role: str = "user") -> AuthenticatedUser:
    """Create a new auth user after validating the payload."""
    username = (username or "").strip()
    _validate_username(username)
    _validate_password(password)

    hashed = _hash_password(password)
    with SessionLocal() as session:
        stmt = select(AuthUserModel).where(AuthUserModel.username == username)
        if session.execute(stmt).scalar_one_or_none():
            raise UserAlreadyExistsError(username)

        user = AuthUserModel(
            username=username,
            password_hash=hashed,
            role=role,
            provider="credentials",
        )
        session.add(user)
        session.commit()

        return AuthenticatedUser(
            username=user.username,
            identifier=user.username,
            role=user.role,
            provider=user.provider,
        )


def list_user_guid_prompts(username: str) -> List[UserGuidRecord]:
    _ensure_tables_created()
    with SessionLocal() as session:
        stmt = (
            select(UserGuidPromptModel)
            .where(UserGuidPromptModel.username == username)
            .order_by(UserGuidPromptModel.mcp_key.asc())
        )
        rows = session.execute(stmt).scalars().all()
        return [_guid_model_to_record(row) for row in rows]


def list_user_mcp_settings(username: str) -> List[UserMcpSettingRecord]:
    _ensure_tables_created()
    with SessionLocal() as session:
        stmt = (
            select(UserMcpSettingModel)
            .where(UserMcpSettingModel.username == username)
            .order_by(UserMcpSettingModel.mcp_key.asc())
        )
        rows = session.execute(stmt).scalars().all()
        return [_mcp_settings_model_to_record(row) for row in rows]


def list_auth_usernames() -> List[str]:
    _ensure_tables_created()
    with SessionLocal() as session:
        rows = session.execute(select(AuthUserModel.username)).scalars().all()
        return [str(name) for name in rows if name]


def list_activity_search_visible_usernames() -> List[str]:
    _ensure_tables_created()
    with SessionLocal() as session:
        rows = session.execute(
            select(UserSettingsModel.username).where(UserSettingsModel.activity_search_visible.is_(True))
        ).scalars().all()
        return [str(name) for name in rows if name]


def get_activity_search_visibility(username: str) -> bool:
    _ensure_tables_created()
    with SessionLocal() as session:
        row = session.execute(
            select(UserSettingsModel).where(UserSettingsModel.username == username)
        ).scalar_one_or_none()
        if not row:
            return True
        return bool(row.activity_search_visible)


def set_activity_search_visibility(username: str, visible: bool) -> Optional[bool]:
    _ensure_tables_created()
    with SessionLocal() as session:
        user = session.execute(
            select(AuthUserModel).where(AuthUserModel.username == username)
        ).scalar_one_or_none()
        if not user:
            return None
        row = session.execute(
            select(UserSettingsModel).where(UserSettingsModel.username == username)
        ).scalar_one_or_none()
        if not row:
            row = UserSettingsModel(username=username, activity_search_visible=bool(visible))
            session.add(row)
        else:
            row.activity_search_visible = bool(visible)
        session.commit()
        return bool(row.activity_search_visible)


def get_google_drive_tokens(username: str) -> GoogleDriveTokenRecord:
    _ensure_tables_created()
    with SessionLocal() as session:
        stmt = select(UserMcpSettingModel).where(
            UserMcpSettingModel.username == username,
            UserMcpSettingModel.mcp_key == "google_drive_mcp",
        )
        row = session.execute(stmt).scalar_one_or_none()
        if not row:
            return GoogleDriveTokenRecord(refresh_token=None, access_token=None, expires_at=None)
        return GoogleDriveTokenRecord(
            refresh_token=row.google_drive_refresh_token,
            access_token=row.google_drive_access_token,
            expires_at=row.google_drive_token_expires_at,
        )


def update_google_drive_tokens(
    username: str,
    *,
    refresh_token: Optional[str] = None,
    access_token: Optional[str] = None,
    expires_at: Optional[datetime] = None,
) -> GoogleDriveTokenRecord:
    _ensure_tables_created()
    with SessionLocal() as session:
        stmt = select(UserMcpSettingModel).where(
            UserMcpSettingModel.username == username,
            UserMcpSettingModel.mcp_key == "google_drive_mcp",
        )
        row = session.execute(stmt).scalar_one_or_none()
        if not row:
            row = UserMcpSettingModel(
                username=username,
                mcp_key="google_drive_mcp",
                enabled=False,
            )
            session.add(row)
            session.flush()

        if refresh_token is not None:
            row.google_drive_refresh_token = (refresh_token or "").strip() or None
        if access_token is not None:
            row.google_drive_access_token = (access_token or "").strip() or None
        if expires_at is not None:
            row.google_drive_token_expires_at = expires_at

        session.commit()
        session.refresh(row)
        return GoogleDriveTokenRecord(
            refresh_token=row.google_drive_refresh_token,
            access_token=row.google_drive_access_token,
            expires_at=row.google_drive_token_expires_at,
        )


def clear_google_drive_tokens(username: str) -> None:
    _ensure_tables_created()
    with SessionLocal() as session:
        stmt = select(UserMcpSettingModel).where(
            UserMcpSettingModel.username == username,
            UserMcpSettingModel.mcp_key == "google_drive_mcp",
        )
        row = session.execute(stmt).scalar_one_or_none()
        if not row:
            return
        row.google_drive_refresh_token = None
        row.google_drive_access_token = None
        row.google_drive_token_expires_at = None
        session.commit()


def list_google_drive_load_histories(username: str) -> List[GoogleDriveLoadHistoryRecord]:
    _ensure_tables_created()
    with SessionLocal() as session:
        stmt = (
            select(GoogleDriveLoadHistoryModel)
            .where(GoogleDriveLoadHistoryModel.username == username)
            .order_by(GoogleDriveLoadHistoryModel.created_at.desc())
        )
        rows = session.execute(stmt).scalars().all()
        return [_google_drive_history_model_to_record(row) for row in rows]


def get_latest_google_drive_history(
    username: str,
    folder_id: str,
) -> Optional[GoogleDriveLoadHistoryRecord]:
    _ensure_tables_created()
    target_id = (folder_id or "").strip()
    if not target_id:
        return None
    with SessionLocal() as session:
        stmt = (
            select(GoogleDriveLoadHistoryModel)
            .where(
                GoogleDriveLoadHistoryModel.username == username,
                GoogleDriveLoadHistoryModel.folder_id == target_id,
            )
            .order_by(GoogleDriveLoadHistoryModel.created_at.desc())
        )
        row = session.execute(stmt).scalars().first()
        return _google_drive_history_model_to_record(row) if row else None


def has_active_google_drive_history(username: str, folder_id: str) -> bool:
    _ensure_tables_created()
    target_id = (folder_id or "").strip()
    if not target_id:
        return False
    with SessionLocal() as session:
        stmt = select(GoogleDriveLoadHistoryModel.id).where(
            GoogleDriveLoadHistoryModel.username == username,
            GoogleDriveLoadHistoryModel.folder_id == target_id,
            GoogleDriveLoadHistoryModel.status.in_(["starting", "indexing"]),
        )
        return session.execute(stmt).first() is not None


def get_google_drive_load_history(
    username: str, history_id: int
) -> Optional[GoogleDriveLoadHistoryRecord]:
    _ensure_tables_created()
    with SessionLocal() as session:
        stmt = select(GoogleDriveLoadHistoryModel).where(
            GoogleDriveLoadHistoryModel.id == history_id,
            GoogleDriveLoadHistoryModel.username == username,
        )
        row = session.execute(stmt).scalar_one_or_none()
        return _google_drive_history_model_to_record(row) if row else None


def list_google_drive_load_history_files(
    username: str, history_id: int
) -> List[GoogleDriveLoadHistoryFileRecord]:
    _ensure_tables_created()
    with SessionLocal() as session:
        stmt = select(GoogleDriveLoadHistoryModel).where(
            GoogleDriveLoadHistoryModel.id == history_id,
            GoogleDriveLoadHistoryModel.username == username,
        )
        history = session.execute(stmt).scalar_one_or_none()
        if not history:
            return []

        file_stmt = (
            select(GoogleDriveLoadHistoryFileModel)
            .where(GoogleDriveLoadHistoryFileModel.history_id == history.id)
            .order_by(GoogleDriveLoadHistoryFileModel.id.asc())
        )
        rows = session.execute(file_stmt).scalars().all()
        return [_google_drive_history_file_model_to_record(row) for row in rows]


def create_google_drive_load_history(
    username: str,
    folder_id: str,
    folder_name: Optional[str],
    status: str,
    files: Sequence[GoogleDriveLoadHistoryFileInput] | None = None,
    *,
    processed_count: int = 0,
    total_count: int = 0,
    file_count: Optional[int] = None,
    current_file_id: Optional[str] = None,
    current_file_name: Optional[str] = None,
) -> GoogleDriveLoadHistoryRecord:
    _ensure_tables_created()
    files = files or []
    resolved_file_count = len(files) if file_count is None else max(0, int(file_count))
    with SessionLocal() as session:
        now_jst = datetime.now(timezone(timedelta(hours=9)))
        history = GoogleDriveLoadHistoryModel(
            username=username,
            folder_id=folder_id,
            folder_name=(folder_name or "").strip() or None,
            status=status,
            file_count=resolved_file_count,
            processed_count=max(0, int(processed_count)),
            total_count=max(0, int(total_count)),
            current_file_id=(current_file_id or "").strip() or None,
            current_file_name=(current_file_name or "").strip() or None,
            created_at=now_jst,
            updated_at=now_jst,
        )
        session.add(history)
        session.flush()

        file_rows = []
        for entry in files:
            file_rows.append(
                GoogleDriveLoadHistoryFileModel(
                    history_id=history.id,
                    file_id=(entry.file_id or "").strip() or None,
                    file_name=(entry.file_name or "").strip() or None,
                    skip_reason=(entry.skip_reason or "").strip() or None,
                )
            )
        if file_rows:
            session.add_all(file_rows)
        session.commit()
        session.refresh(history)
        return _google_drive_history_model_to_record(history)


def add_google_drive_load_history_files(
    username: str,
    history_id: int,
    files: Sequence[GoogleDriveLoadHistoryFileInput],
) -> None:
    if not files:
        return
    _ensure_tables_created()
    with SessionLocal() as session:
        history = session.execute(
            select(GoogleDriveLoadHistoryModel).where(
                GoogleDriveLoadHistoryModel.id == history_id,
                GoogleDriveLoadHistoryModel.username == username,
            )
        ).scalar_one_or_none()
        if not history:
            return

        existing_rows = session.execute(
            select(GoogleDriveLoadHistoryFileModel).where(
                GoogleDriveLoadHistoryFileModel.history_id == history.id
            )
        ).scalars().all()
        existing_keys = {
            (row.file_id or "", row.file_name or "") for row in existing_rows
        }

        new_rows = []
        for entry in files:
            file_id = (entry.file_id or "").strip()
            file_name = (entry.file_name or "").strip()
            key = (file_id, file_name)
            if key in existing_keys:
                continue
            existing_keys.add(key)
            new_rows.append(
                GoogleDriveLoadHistoryFileModel(
                    history_id=history.id,
                    file_id=file_id or None,
                    file_name=file_name or None,
                    skip_reason=(entry.skip_reason or "").strip() or None,
                )
            )

        if not new_rows:
            return

        session.add_all(new_rows)
        session.commit()


def update_google_drive_load_history(
    username: str,
    history_id: int,
    *,
    status: Optional[str] = None,
    processed_count: Optional[int] = None,
    total_count: Optional[int] = None,
    file_count: Optional[int] = None,
    folder_name: Optional[str] = None,
    current_file_id: Optional[str] = None,
    current_file_name: Optional[str] = None,
) -> Optional[GoogleDriveLoadHistoryRecord]:
    _ensure_tables_created()
    with SessionLocal() as session:
        history = session.execute(
            select(GoogleDriveLoadHistoryModel).where(
                GoogleDriveLoadHistoryModel.id == history_id,
                GoogleDriveLoadHistoryModel.username == username,
            )
        ).scalar_one_or_none()
        if not history:
            return None

        if status is not None:
            history.status = status
        if processed_count is not None:
            history.processed_count = max(0, int(processed_count))
        if total_count is not None:
            history.total_count = max(0, int(total_count))
        if file_count is not None:
            history.file_count = max(0, int(file_count))
        if folder_name is not None:
            history.folder_name = (folder_name or "").strip() or None
        if current_file_id is not None:
            history.current_file_id = (current_file_id or "").strip() or None
        if current_file_name is not None:
            history.current_file_name = (current_file_name or "").strip() or None

        now_jst = datetime.now(timezone(timedelta(hours=9)))
        history.updated_at = now_jst
        session.commit()
        session.refresh(history)
        return _google_drive_history_model_to_record(history)


def replace_user_guid_prompts(username: str, updates: Sequence[UserGuidUpdate]) -> List[UserGuidRecord]:
    normalized = _normalize_guid_updates(updates)
    _ensure_tables_created()
    with SessionLocal() as session:
        stmt = select(UserGuidPromptModel).where(UserGuidPromptModel.username == username)
        current = {row.mcp_key: row for row in session.execute(stmt).scalars().all()}

        for mcp_key, prompt in normalized:
            row = current.pop(mcp_key, None)
            if row:
                row.prompt = prompt
            else:
                session.add(
                    UserGuidPromptModel(username=username, mcp_key=mcp_key, prompt=prompt)
                )

        for leftover in current.values():
            session.delete(leftover)

        session.commit()

    return list_user_guid_prompts(username)


def replace_user_mcp_settings(
    username: str, updates: Sequence[UserMcpSettingUpdate]
) -> List[UserMcpSettingRecord]:
    normalized = _normalize_mcp_settings_updates(updates)
    _ensure_tables_created()
    with SessionLocal() as session:
        stmt = select(UserMcpSettingModel).where(UserMcpSettingModel.username == username)
        current = {row.mcp_key: row for row in session.execute(stmt).scalars().all()}

        for update in normalized:
            row = current.pop(update.mcp_key, None)
            if row:
                row.enabled = update.enabled
                row.aws_access_key_id = update.aws_access_key_id
                row.aws_secret_access_key = update.aws_secret_access_key
                row.google_drive_folder_id = update.google_drive_folder_id
                row.bitbucket_api_token = update.bitbucket_api_token
                row.bitbucket_email = update.bitbucket_email
            else:
                session.add(
                    UserMcpSettingModel(
                        username=username,
                        mcp_key=update.mcp_key,
                        enabled=update.enabled,
                        aws_access_key_id=update.aws_access_key_id,
                        aws_secret_access_key=update.aws_secret_access_key,
                        google_drive_folder_id=update.google_drive_folder_id,
                        bitbucket_api_token=update.bitbucket_api_token,
                        bitbucket_email=update.bitbucket_email,
                    )
                )

        for leftover in current.values():
            session.delete(leftover)

        session.commit()

    return list_user_mcp_settings(username)


def _validate_username(username: str) -> None:
    if len(username) < 3:
        raise InvalidUserDataError("ユーザー名は3文字以上で入力してください。")
    if len(username) > 255:
        raise InvalidUserDataError("ユーザー名が長すぎます。255文字以内で入力してください。")
    if " " in username:
        raise InvalidUserDataError("ユーザー名に空白は使用できません。")


def _validate_password(password: str) -> None:
    if password is None or len(password) < 8:
        raise InvalidUserDataError("パスワードは8文字以上で入力してください。")
    if len(password) > 255:
        raise InvalidUserDataError("パスワードが長すぎます。255文字以内で入力してください。")


def _prepare_database(database_url: str) -> None:
    try:
        url = make_url(database_url)
    except Exception:
        return

    if url.get_backend_name() != "sqlite":
        return

    if not url.database or url.database == ":memory:":
        return

    db_path = Path(url.database)
    db_parent = db_path.expanduser().parent
    db_parent.mkdir(parents=True, exist_ok=True)


def _normalize_guid_updates(updates: Sequence[UserGuidUpdate]) -> List[tuple[str, str]]:
    seen = set()
    normalized: List[tuple[str, str]] = []
    for payload in updates:
        key = (payload.mcp_key or "").strip()
        if not key:
            raise InvalidGuidEntryError("MCPサーバーを選択してください。")
        if key in seen:
            raise InvalidGuidEntryError("同じMCPサーバーに複数の指示を登録することはできません。")
        seen.add(key)

        prompt = (payload.prompt or "").strip()
        if len(prompt) > 4000:
            raise InvalidGuidEntryError("指示は4000文字以内で入力してください。")

        normalized.append((key, prompt))

    return normalized


def _normalize_mcp_settings_updates(
    updates: Sequence[UserMcpSettingUpdate],
) -> List[UserMcpSettingUpdate]:
    seen = set()
    normalized: List[UserMcpSettingUpdate] = []
    for payload in updates:
        key = (payload.mcp_key or "").strip()
        if not key:
            raise InvalidMcpSettingError("MCPサーバーを選択してください。")
        if key in seen:
            raise InvalidMcpSettingError("同じMCPサーバーを複数指定することはできません。")
        seen.add(key)

        aws_access_key_id = (payload.aws_access_key_id or "").strip() or None
        aws_secret_access_key = (payload.aws_secret_access_key or "").strip() or None
        google_drive_folder_id = (payload.google_drive_folder_id or "").strip() or None
        bitbucket_api_token = (payload.bitbucket_api_token or "").strip() or None
        bitbucket_email = (payload.bitbucket_email or "").strip() or None
        if key != "aws_cloudwatch_mcp":
            aws_access_key_id = None
            aws_secret_access_key = None
        if key != "google_drive_mcp":
            google_drive_folder_id = None
        if key != "bitbucket_mcp":
            bitbucket_api_token = None
            bitbucket_email = None

        if aws_access_key_id and len(aws_access_key_id) > 255:
            raise InvalidMcpSettingError("AWSのAccess Key IDは255文字以内で入力してください。")
        if aws_secret_access_key and len(aws_secret_access_key) > 255:
            raise InvalidMcpSettingError("AWSのSecret Access Keyは255文字以内で入力してください。")
        if google_drive_folder_id and len(google_drive_folder_id) > 255:
            raise InvalidMcpSettingError("GoogleDriveのフォルダIDは255文字以内で入力してください。")
        if bitbucket_api_token and len(bitbucket_api_token) > 255:
            raise InvalidMcpSettingError("BitbucketのAPIトークンは255文字以内で入力してください。")
        if bitbucket_email and len(bitbucket_email) > 255:
            raise InvalidMcpSettingError("BitbucketのEmailは255文字以内で入力してください。")
        if key == "bitbucket_mcp" and payload.enabled:
            if not bitbucket_api_token:
                raise InvalidMcpSettingError("BitbucketのAPIトークンを入力してください。")
            if not bitbucket_email:
                raise InvalidMcpSettingError("BitbucketのEmailを入力してください。")

        normalized.append(
            UserMcpSettingUpdate(
                mcp_key=key,
                enabled=bool(payload.enabled),
                aws_access_key_id=aws_access_key_id,
                aws_secret_access_key=aws_secret_access_key,
                google_drive_folder_id=google_drive_folder_id,
                bitbucket_api_token=bitbucket_api_token,
                bitbucket_email=bitbucket_email,
            )
        )

    return normalized


def _guid_model_to_record(row: UserGuidPromptModel) -> UserGuidRecord:
    return UserGuidRecord(
        username=row.username,
        mcp_key=row.mcp_key,
        prompt=row.prompt or "",
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _mcp_settings_model_to_record(row: UserMcpSettingModel) -> UserMcpSettingRecord:
    return UserMcpSettingRecord(
        username=row.username,
        mcp_key=row.mcp_key,
        enabled=bool(row.enabled),
        aws_access_key_id=row.aws_access_key_id,
        aws_secret_access_key=row.aws_secret_access_key,
        google_drive_folder_id=row.google_drive_folder_id,
        bitbucket_api_token=row.bitbucket_api_token,
        bitbucket_email=row.bitbucket_email,
        google_drive_refresh_token=row.google_drive_refresh_token,
        google_drive_access_token=row.google_drive_access_token,
        google_drive_token_expires_at=row.google_drive_token_expires_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _google_drive_history_model_to_record(
    row: GoogleDriveLoadHistoryModel,
) -> GoogleDriveLoadHistoryRecord:
    return GoogleDriveLoadHistoryRecord(
        id=row.id,
        username=row.username,
        folder_id=row.folder_id,
        folder_name=row.folder_name,
        status=row.status,
        file_count=row.file_count or 0,
        processed_count=row.processed_count or 0,
        total_count=row.total_count or 0,
        current_file_id=row.current_file_id,
        current_file_name=row.current_file_name,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _google_drive_history_file_model_to_record(
    row: GoogleDriveLoadHistoryFileModel,
) -> GoogleDriveLoadHistoryFileRecord:
    return GoogleDriveLoadHistoryFileRecord(
        id=row.id,
        history_id=row.history_id,
        file_id=row.file_id,
        file_name=row.file_name,
        skip_reason=row.skip_reason,
    )


def _ensure_tables_created() -> None:
    global _TABLES_INITIALIZED
    if _TABLES_INITIALIZED:
        return

    _prepare_database(DATABASE_URL)
    Base.metadata.create_all(bind=engine)
    _ensure_mcp_settings_columns()
    _ensure_user_settings_columns()
    _ensure_google_drive_history_columns()
    _ensure_google_drive_history_file_columns()
    _TABLES_INITIALIZED = True


def _ensure_mcp_settings_columns() -> None:
    inspector = inspect(engine)
    if "user_mcp_settings" not in inspector.get_table_names():
        return

    existing_columns = {col["name"] for col in inspector.get_columns("user_mcp_settings")}
    alter_statements = []
    if "aws_access_key_id" not in existing_columns:
        alter_statements.append(
            "ALTER TABLE user_mcp_settings ADD COLUMN aws_access_key_id VARCHAR(255)"
        )
    if "aws_secret_access_key" not in existing_columns:
        alter_statements.append(
            "ALTER TABLE user_mcp_settings ADD COLUMN aws_secret_access_key VARCHAR(255)"
        )
    if "google_drive_folder_id" not in existing_columns:
        alter_statements.append(
            "ALTER TABLE user_mcp_settings ADD COLUMN google_drive_folder_id VARCHAR(255)"
        )
    if "bitbucket_api_token" not in existing_columns:
        alter_statements.append(
            "ALTER TABLE user_mcp_settings ADD COLUMN bitbucket_api_token VARCHAR(255)"
        )
    if "bitbucket_email" not in existing_columns:
        alter_statements.append(
            "ALTER TABLE user_mcp_settings ADD COLUMN bitbucket_email VARCHAR(255)"
        )
    if "google_drive_refresh_token" not in existing_columns:
        alter_statements.append(
            "ALTER TABLE user_mcp_settings ADD COLUMN google_drive_refresh_token TEXT"
        )
    if "google_drive_access_token" not in existing_columns:
        alter_statements.append(
            "ALTER TABLE user_mcp_settings ADD COLUMN google_drive_access_token TEXT"
        )
    if "google_drive_token_expires_at" not in existing_columns:
        alter_statements.append(
            "ALTER TABLE user_mcp_settings ADD COLUMN google_drive_token_expires_at DATETIME"
        )

    if not alter_statements:
        return

    with engine.begin() as conn:
        for statement in alter_statements:
            conn.execute(text(statement))


def _ensure_user_settings_columns() -> None:
    inspector = inspect(engine)
    if "user_settings" not in inspector.get_table_names():
        return

    existing_columns = {col["name"] for col in inspector.get_columns("user_settings")}
    alter_statements = []
    if "activity_search_visible" not in existing_columns:
        alter_statements.append(
            "ALTER TABLE user_settings ADD COLUMN activity_search_visible BOOLEAN DEFAULT 1"
        )

    if not alter_statements:
        return

    with engine.begin() as conn:
        for statement in alter_statements:
            conn.execute(text(statement))


def _ensure_google_drive_history_columns() -> None:
    inspector = inspect(engine)
    if "google_drive_load_histories" not in inspector.get_table_names():
        return

    existing_columns = {
        col["name"] for col in inspector.get_columns("google_drive_load_histories")
    }
    alter_statements = []
    if "folder_name" not in existing_columns:
        alter_statements.append(
            "ALTER TABLE google_drive_load_histories ADD COLUMN folder_name VARCHAR(512)"
        )
    if "processed_count" not in existing_columns:
        alter_statements.append(
            "ALTER TABLE google_drive_load_histories ADD COLUMN processed_count INTEGER DEFAULT 0"
        )
    if "total_count" not in existing_columns:
        alter_statements.append(
            "ALTER TABLE google_drive_load_histories ADD COLUMN total_count INTEGER DEFAULT 0"
        )
    if "current_file_id" not in existing_columns:
        alter_statements.append(
            "ALTER TABLE google_drive_load_histories ADD COLUMN current_file_id VARCHAR(255)"
        )
    if "current_file_name" not in existing_columns:
        alter_statements.append(
            "ALTER TABLE google_drive_load_histories ADD COLUMN current_file_name TEXT"
        )

    if not alter_statements:
        return

    with engine.begin() as conn:
        for statement in alter_statements:
            conn.execute(text(statement))


def _ensure_google_drive_history_file_columns() -> None:
    inspector = inspect(engine)
    if "google_drive_load_history_files" not in inspector.get_table_names():
        return

    existing_columns = {
        col["name"] for col in inspector.get_columns("google_drive_load_history_files")
    }
    if "skip_reason" in existing_columns:
        return

    with engine.begin() as conn:
        conn.execute(
            text("ALTER TABLE google_drive_load_history_files ADD COLUMN skip_reason TEXT")
        )


__all__ = [
    "AuthenticatedUser",
    "authenticate_credentials",
    "create_user",
    "list_user_guid_prompts",
    "list_user_mcp_settings",
    "list_auth_usernames",
    "list_activity_search_visible_usernames",
    "get_activity_search_visibility",
    "set_activity_search_visibility",
    "replace_user_guid_prompts",
    "replace_user_mcp_settings",
    "get_google_drive_tokens",
    "update_google_drive_tokens",
    "clear_google_drive_tokens",
    "list_google_drive_load_histories",
    "get_latest_google_drive_history",
    "has_active_google_drive_history",
    "get_google_drive_load_history",
    "list_google_drive_load_history_files",
    "create_google_drive_load_history",
    "add_google_drive_load_history_files",
    "update_google_drive_load_history",
    "UserAlreadyExistsError",
    "InvalidUserDataError",
    "InvalidGuidEntryError",
    "InvalidMcpSettingError",
    "UserGuidRecord",
    "UserGuidUpdate",
    "UserMcpSettingRecord",
    "UserMcpSettingUpdate",
    "GoogleDriveTokenRecord",
    "GoogleDriveLoadHistoryRecord",
    "GoogleDriveLoadHistoryFileRecord",
    "GoogleDriveLoadHistoryFileInput",
    "init_auth_db",
    "DATABASE_URL",
]
