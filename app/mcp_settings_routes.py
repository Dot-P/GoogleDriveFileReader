from __future__ import annotations

import asyncio
import logging
import queue
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Sequence

from fastapi import Depends, HTTPException, status
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, field_validator, model_validator

from chainlit.auth import get_current_user
from chainlit.server import app, router

from app.auth_db import (
    GoogleDriveLoadHistoryFileInput,
    InvalidMcpSettingError,
    UserMcpSettingRecord,
    UserMcpSettingUpdate,
    add_google_drive_load_history_files,
    clear_google_drive_tokens,
    create_google_drive_load_history,
    get_google_drive_load_history,
    get_google_drive_tokens,
    has_active_google_drive_history,
    list_google_drive_load_histories,
    list_google_drive_load_history_files,
    update_google_drive_tokens,
    update_google_drive_load_history,
)
from app.config import (
    DEFAULT_GOOGLE_PICKER_REDIRECT_URI,
    get_google_picker_config,
    get_job_worker_count,
)
from app.google_drive_memory import (
    delete_google_drive_entries_by_folder_id,
    finalize_google_drive_index,
    get_google_drive_entry_updated_at,
    prepare_google_drive_entries,
    upsert_documents as upsert_google_drive_documents,
)
from app.mcp.registry import registry
from app.mcp.servers import SERVER_KEYS
from app.services import mcp_settings as mcp_settings_service
from app.services.google_drive_reader import GoogleDriveReader
from app.services.google_oauth import GoogleOAuthError, exchange_auth_code, refresh_access_token


_ALLOWED_MCP_KEYS: tuple[str, ...] = mcp_settings_service.allowed_mcp_keys()
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GoogleDriveProgressState:
    status: str
    total: int
    processed: int


_GOOGLE_DRIVE_PROGRESS: dict[str, GoogleDriveProgressState] = {}
_GOOGLE_DRIVE_PROGRESS_LOCK = threading.Lock()
_GOOGLE_DRIVE_CANCELLED: dict[str, set[int]] = {}
_GOOGLE_DRIVE_CANCELLED_LOCK = threading.Lock()


class McpSettingEntryPayload(BaseModel):
    mcp_key: str = Field(description="MCPサーバーの識別子")
    enabled: bool = Field(default=False, description="使用する場合はtrue")
    aws_access_key_id: str | None = Field(default=None, description="AWS Access Key ID")
    aws_secret_access_key: str | None = Field(default=None, description="AWS Secret Access Key")
    google_drive_folder_id: str | None = Field(default=None, description="GoogleDrive Folder ID")
    google_drive_access_token: str | None = Field(default=None, description="Google Drive Access Token")
    bitbucket_api_token: str | None = Field(default=None, description="Bitbucket API Token")
    bitbucket_email: str | None = Field(default=None, description="Bitbucket Email")

    @field_validator("mcp_key")
    @classmethod
    def validate_mcp_key(cls, value: str) -> str:
        candidate = (value or "").strip()
        if candidate not in _ALLOWED_MCP_KEYS:
            raise ValueError("無効なMCPサーバーが選択されました。")
        return candidate


class McpSettingListPayload(BaseModel):
    entries: List[McpSettingEntryPayload] = Field(default_factory=list)

    @model_validator(mode="after")
    def ensure_unique_mcp_keys(self) -> "McpSettingListPayload":
        seen = set()
        for entry in self.entries:
            if entry.mcp_key in seen:
                raise ValueError("同じMCPサーバーを複数指定することはできません。")
            seen.add(entry.mcp_key)
        return self


class McpSettingEntryResponse(BaseModel):
    mcp_key: str
    enabled: bool
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    google_drive_folder_id: str | None = None
    bitbucket_api_token: str | None = None
    bitbucket_email: str | None = None
    created_at: datetime
    updated_at: datetime


class GooglePickerConfigResponse(BaseModel):
    api_key: str
    client_id: str
    origin: str | None = None
    redirect_uri: str | None = None


class McpSettingListResponse(BaseModel):
    entries: List[McpSettingEntryResponse]
    allowed_mcp_keys: Sequence[str]
    google_picker: GooglePickerConfigResponse | None = None


class GoogleDriveReadPayload(BaseModel):
    folder_id: str | None = None
    folder_name: str | None = None
    file_id: str | None = None
    file_name: str | None = None
    access_token: str | None = None


class GoogleDriveReadResponse(BaseModel):
    success: bool
    file_count: int
    history_id: int | None = None
    status: str | None = None


class GoogleDriveProgressResponse(BaseModel):
    status: str
    total: int
    processed: int


class GoogleDriveAuthCodePayload(BaseModel):
    code: str = Field(min_length=1)
    redirect_uri: str | None = DEFAULT_GOOGLE_PICKER_REDIRECT_URI


class GoogleDriveAuthCodeResponse(BaseModel):
    access_token: str
    expires_in: int | None = None


class GoogleDriveAccessTokenResponse(BaseModel):
    access_token: str
    expires_in: int | None = None


class GoogleDriveTokenResetResponse(BaseModel):
    success: bool


class GoogleDriveStopResponse(BaseModel):
    success: bool
    status: str


class GoogleDriveDeleteResponse(BaseModel):
    success: bool
    status: str
    removed_count: int = 0


class GoogleDriveHistoryEntryResponse(BaseModel):
    id: int
    folder_id: str
    folder_name: str | None = None
    status: str
    file_count: int
    processed_count: int
    total_count: int
    current_file_id: str | None = None
    current_file_name: str | None = None
    created_at: datetime


class GoogleDriveHistoryFileResponse(BaseModel):
    file_id: str | None
    file_name: str | None
    skip_reason: str | None = None


class GoogleDriveHistoryListResponse(BaseModel):
    histories: List[GoogleDriveHistoryEntryResponse]


class GoogleDriveHistoryDetailResponse(BaseModel):
    id: int
    folder_id: str
    folder_name: str | None = None
    status: str
    file_count: int
    processed_count: int
    total_count: int
    current_file_id: str | None = None
    current_file_name: str | None = None
    created_at: datetime
    files: List[GoogleDriveHistoryFileResponse]


def _run_google_drive_index_job_sync(
    *,
    username: str,
    target_id: str,
    target_name: str | None,
    access_token: str,
    refresh_token: str | None,
    file_id: str | None,
    file_name: str | None,
    history_id: int,
) -> None:
    _set_google_drive_progress(username, status="starting", total=0, processed=0)
    reader = GoogleDriveReader(target_id)
    items, name_map, skipped_items = reader.list_file_items(
        access_token,
        file_ids=[file_id] if file_id else None,
        name_map={file_id: file_name} if file_id and file_name else None,
    )
    file_inputs = []
    for item in items:
        item_id = str(item.get("id") or "").strip()
        item_name = str(item.get("name") or "").strip()
        if item_id:
            item_name = item_name or str(name_map.get(item_id) or "").strip()
        if not item_id and not item_name:
            continue
        file_inputs.append(
            GoogleDriveLoadHistoryFileInput(
                file_id=item_id,
                file_name=item_name,
            )
        )
    for skipped in skipped_items:
        skip_id = (skipped.file_id or "").strip()
        skip_name = (skipped.name or "").strip()
        if not skip_id and not skip_name:
            continue
        file_inputs.append(
            GoogleDriveLoadHistoryFileInput(
                file_id=skip_id,
                file_name=skip_name,
                skip_reason=(skipped.reason or "").strip() or None,
            )
        )

    current_file_ids = [str(item.get("id") or "").strip() for item in items]
    existing_entry_updated_at = get_google_drive_entry_updated_at(
        user_id=username,
        folder_id=target_id,
        file_ids=current_file_ids,
    )
    items_to_index = [
        item
        for item in items
        if _should_reindex_drive_item(
            item,
            existing_entry_updated_at.get(str(item.get("id") or "").strip()),
        )
    ]
    total_docs = len(items_to_index)

    update_google_drive_load_history(
        username,
        history_id,
        status="indexing",
        file_count=len(file_inputs),
        processed_count=0,
        total_count=total_docs,
        folder_name=target_name,
        current_file_id=None,
        current_file_name=None,
    )
    add_google_drive_load_history_files(username, history_id, file_inputs)
    _set_google_drive_progress(username, status="indexing", total=total_docs, processed=0)

    prepare_google_drive_entries(
        user_id=username,
        folder_id=target_id,
        file_ids=current_file_ids,
    )

    requires_llama = any(not bool(item.get("is_google")) for item in items_to_index)
    if total_docs == 0:
        finalize_google_drive_index()
        update_google_drive_load_history(
            username,
            history_id,
            status="indexed",
            processed_count=0,
            total_count=0,
            file_count=len(file_inputs),
            current_file_id=None,
            current_file_name=None,
        )
        _set_google_drive_progress(
            username,
            status="done",
            total=0,
            processed=0,
        )
        return

    worker_count = get_job_worker_count()
    item_queue: queue.Queue[dict] = queue.Queue()
    result_queue: queue.Queue[tuple[dict | None, dict[str, str] | None]] = queue.Queue()
    for item in items_to_index:
        item_queue.put(item)

    def _worker() -> None:
        try:
            local_llama_reader = None
            if requires_llama:
                try:
                    local_llama_reader = reader.build_llama_reader(
                        access_token,
                        refresh_token=refresh_token,
                    )
                except Exception:
                    local_llama_reader = None
            while True:
                if _is_google_drive_cancelled(username, history_id):
                    break
                try:
                    job = item_queue.get_nowait()
                except queue.Empty:
                    break
                document: dict[str, str] | None = None
                try:
                    document = reader.load_document_for_item(
                        access_token,
                        job,
                        name_map=name_map,
                        llama_reader=local_llama_reader,
                        refresh_token=refresh_token,
                    )
                except Exception:
                    document = None
                finally:
                    result_queue.put((job, document))
                    item_queue.task_done()
        finally:
            result_queue.put((None, None))

    workers = [
        threading.Thread(target=_worker, name=f"google-drive-worker-{idx}", daemon=True)
        for idx in range(worker_count)
    ]
    for worker in workers:
        worker.start()

    processed = 0
    done_workers = 0
    buffered_documents: list[dict[str, str]] = []
    while done_workers < len(workers):
        item, document = result_queue.get()
        if item is None:
            done_workers += 1
            continue

        current_file_id = str(item.get("id") or "").strip()
        current_file_name = str(item.get("name") or "").strip()
        if current_file_id:
            current_file_name = current_file_name or str(name_map.get(current_file_id) or "").strip()

        if document and document.get("content"):
            buffered_documents.append(document)
        processed += 1
        update_google_drive_load_history(
            username,
            history_id,
            processed_count=processed,
            total_count=total_docs,
            current_file_id=current_file_id or None,
            current_file_name=current_file_name or None,
        )
        _set_google_drive_progress(
            username,
            status="indexing",
            total=total_docs,
            processed=processed,
        )

    for worker in workers:
        worker.join(timeout=0.1)

    if buffered_documents:
        upsert_google_drive_documents(
            user_id=username,
            folder_id=target_id,
            documents=buffered_documents,
        )

    if _is_google_drive_cancelled(username, history_id):
        update_google_drive_load_history(
            username,
            history_id,
            status="stopped",
            processed_count=processed,
            total_count=total_docs,
            current_file_id=None,
            current_file_name=None,
        )
        _set_google_drive_progress(
            username,
            status="stopped",
            total=total_docs,
            processed=processed,
        )
        finalize_google_drive_index()
        return

    finalize_google_drive_index()
    update_google_drive_load_history(
        username,
        history_id,
        status="indexed",
        processed_count=total_docs,
        total_count=total_docs,
        file_count=len(file_inputs),
        current_file_id=None,
        current_file_name=None,
    )
    _set_google_drive_progress(
        username,
        status="done",
        total=total_docs,
        processed=total_docs,
    )


def _should_reindex_drive_item(item: dict, indexed_at: datetime | None) -> bool:
    if indexed_at is None:
        return True
    modified_at = _parse_google_drive_modified_time(item.get("modifiedTime"))
    if modified_at is None:
        return True
    if indexed_at.tzinfo is None:
        indexed_at = indexed_at.replace(tzinfo=timezone.utc)
    return modified_at > indexed_at


def _parse_google_drive_modified_time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


async def _run_google_drive_index_job(
    *,
    username: str,
    target_id: str,
    target_name: str | None,
    access_token: str,
    refresh_token: str | None,
    file_id: str | None,
    file_name: str | None,
    history_id: int,
) -> None:
    try:
        await asyncio.to_thread(
            _run_google_drive_index_job_sync,
            username=username,
            target_id=target_id,
            target_name=target_name,
            access_token=access_token,
            refresh_token=refresh_token,
            file_id=file_id,
            file_name=file_name,
            history_id=history_id,
        )
    except Exception:
        update_google_drive_load_history(username, history_id, status="error")
        _set_google_drive_progress(username, status="error")
    finally:
        _clear_google_drive_cancelled(username, history_id)


async def fetch_mcp_settings(current_user=Depends(get_current_user)) -> McpSettingListResponse:
    username = _require_username(current_user)
    records = mcp_settings_service.fetch_filtered_records(username)
    return _build_response(records)


async def update_mcp_settings(
    payload: McpSettingListPayload,
    current_user=Depends(get_current_user),
) -> McpSettingListResponse:
    username = _require_username(current_user)
    updates = [
        UserMcpSettingUpdate(
            mcp_key=entry.mcp_key,
            enabled=entry.enabled,
            aws_access_key_id=entry.aws_access_key_id,
            aws_secret_access_key=entry.aws_secret_access_key,
            google_drive_folder_id=entry.google_drive_folder_id,
            bitbucket_api_token=entry.bitbucket_api_token,
            bitbucket_email=entry.bitbucket_email,
        )
        for entry in payload.entries
    ]
    try:
        records = mcp_settings_service.update_filtered_records(username, updates)
    except InvalidMcpSettingError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    try:
        enabled_keys = {
            record.mcp_key
            for record in records
            if record.enabled and record.mcp_key in SERVER_KEYS
        }
        if "aws_cloudwatch_mcp" in enabled_keys:
            enabled_keys.add("aws_core_mcp")
        aws_credentials = mcp_settings_service.extract_aws_credentials(records)
        bitbucket_token, bitbucket_email = mcp_settings_service.extract_bitbucket_credentials(records)
        await registry.restart(
            enabled_keys,
            aws_credentials=aws_credentials,
            bitbucket_token=bitbucket_token,
            bitbucket_email=bitbucket_email,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="MCPの再起動に失敗しました。",
        ) from exc

    return _build_response(records)


async def exchange_google_drive_auth_code(
    payload: GoogleDriveAuthCodePayload,
    current_user=Depends(get_current_user),
) -> GoogleDriveAuthCodeResponse:
    username = _require_username(current_user)
    code = (payload.code or "").strip()
    redirect_uri = (payload.redirect_uri or "").strip() or DEFAULT_GOOGLE_PICKER_REDIRECT_URI
    if not code:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="認可コードが必要です。")

    try:
        tokens = exchange_auth_code(code, redirect_uri)
    except GoogleOAuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="GoogleDriveの認証に失敗しました。",
        ) from exc

    existing = get_google_drive_tokens(username)
    refresh_token = tokens.refresh_token or existing.refresh_token
    if not refresh_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="GoogleDriveの再認証が必要です。もう一度接続してください。",
        )

    update_google_drive_tokens(
        username,
        refresh_token=refresh_token,
        access_token=tokens.access_token,
        expires_at=tokens.expires_at(),
    )
    logger.info(
        "GoogleDrive OAuth tokens updated for user %s (refresh_token=%s, expires_at=%s)",
        username,
        "set" if refresh_token else "missing",
        tokens.expires_at(),
    )

    return GoogleDriveAuthCodeResponse(
        access_token=tokens.access_token,
        expires_in=tokens.expires_in,
    )


async def fetch_google_drive_access_token(
    current_user=Depends(get_current_user),
) -> GoogleDriveAccessTokenResponse:
    username = _require_username(current_user)
    token_record = get_google_drive_tokens(username)
    refresh_token = token_record.refresh_token
    if not refresh_token:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="GoogleDriveの認証情報が見つかりません。再接続してください。",
        )
    try:
        refreshed = refresh_access_token(refresh_token)
    except GoogleOAuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="GoogleDriveの認証情報が期限切れです。再接続してください。",
        ) from exc
    update_google_drive_tokens(
        username,
        access_token=refreshed.access_token,
        expires_at=refreshed.expires_at(),
    )
    logger.info(
        "GoogleDrive access token refreshed for user %s (expires_at=%s)",
        username,
        refreshed.expires_at(),
    )
    return GoogleDriveAccessTokenResponse(
        access_token=refreshed.access_token,
        expires_in=refreshed.expires_in,
    )


async def reset_google_drive_refresh_token(
    current_user=Depends(get_current_user),
) -> GoogleDriveTokenResetResponse:
    username = _require_username(current_user)
    clear_google_drive_tokens(username)
    logger.info("GoogleDrive refresh token cleared for user %s", username)
    return GoogleDriveTokenResetResponse(success=True)


async def read_google_drive_folder(
    payload: GoogleDriveReadPayload,
    current_user=Depends(get_current_user),
) -> GoogleDriveReadResponse:
    username = _require_username(current_user)
    folder_id = (payload.folder_id or "").strip()
    folder_name = (payload.folder_name or "").strip() or None
    file_id = (payload.file_id or "").strip()
    file_name = (payload.file_name or "").strip() or None
    access_token = (payload.access_token or "").strip()
    if not folder_id and not file_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="GoogleDriveのフォルダまたはファイルを選択してください。",
        )
    token_record = get_google_drive_tokens(username)
    refresh_token = token_record.refresh_token
    if not access_token:
        if refresh_token:
            try:
                refreshed = refresh_access_token(refresh_token)
                access_token = refreshed.access_token
                update_google_drive_tokens(
                    username,
                    access_token=refreshed.access_token,
                    expires_at=refreshed.expires_at(),
                )
                logger.info(
                    "GoogleDrive access token refreshed for user %s (expires_at=%s)",
                    username,
                    refreshed.expires_at(),
                )
            except GoogleOAuthError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="GoogleDriveの認証情報が期限切れです。再接続してください。",
                ) from exc

    if not access_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="GoogleDriveに接続してください。",
        )

    target_id = file_id or folder_id
    target_name = file_name or folder_name

    history = create_google_drive_load_history(
        username=username,
        folder_id=target_id,
        folder_name=target_name,
        status="indexing",
        files=[],
        processed_count=0,
        total_count=0,
        file_count=0,
    )

    _set_google_drive_progress(username, status="starting", total=0, processed=0)
    asyncio.create_task(
        _run_google_drive_index_job(
            username=username,
            target_id=target_id,
            target_name=target_name,
            access_token=access_token,
            refresh_token=refresh_token,
            file_id=file_id or None,
            file_name=file_name or None,
            history_id=history.id,
        )
    )

    return GoogleDriveReadResponse(
        success=True,
        file_count=0,
        history_id=history.id,
        status="started",
    )


async def fetch_google_drive_progress(
    current_user=Depends(get_current_user),
) -> GoogleDriveProgressResponse:
    username = _require_username(current_user)
    progress = _get_google_drive_progress(username)
    return GoogleDriveProgressResponse(
        status=progress.status,
        total=progress.total,
        processed=progress.processed,
    )


async def fetch_google_drive_histories(
    current_user=Depends(get_current_user),
) -> GoogleDriveHistoryListResponse:
    username = _require_username(current_user)
    histories = list_google_drive_load_histories(username)
    return GoogleDriveHistoryListResponse(
        histories=[
            GoogleDriveHistoryEntryResponse(
                id=history.id,
                folder_id=history.folder_id,
                folder_name=history.folder_name,
                status=history.status,
                file_count=history.file_count,
                processed_count=history.processed_count,
                total_count=history.total_count,
                current_file_id=history.current_file_id,
                current_file_name=history.current_file_name,
                created_at=history.created_at,
            )
            for history in histories
        ]
    )


async def fetch_google_drive_history_detail(
    history_id: int,
    current_user=Depends(get_current_user),
) -> GoogleDriveHistoryDetailResponse:
    username = _require_username(current_user)
    history = get_google_drive_load_history(username, history_id)
    if not history:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="履歴が見つかりません。")

    files = list_google_drive_load_history_files(username, history_id)
    return GoogleDriveHistoryDetailResponse(
        id=history.id,
        folder_id=history.folder_id,
        folder_name=history.folder_name,
        status=history.status,
        file_count=history.file_count,
        processed_count=history.processed_count,
        total_count=history.total_count,
        current_file_id=history.current_file_id,
        current_file_name=history.current_file_name,
        created_at=history.created_at,
        files=[
            GoogleDriveHistoryFileResponse(
                file_id=file.file_id,
                file_name=file.file_name,
                skip_reason=file.skip_reason,
            )
            for file in files
        ],
    )


async def stop_google_drive_history(
    history_id: int,
    current_user=Depends(get_current_user),
) -> GoogleDriveStopResponse:
    username = _require_username(current_user)
    history = get_google_drive_load_history(username, history_id)
    if not history:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="履歴が見つかりません。")
    if history.status not in {"indexing", "starting"}:
        return GoogleDriveStopResponse(success=False, status=history.status)
    _cancel_google_drive_history(username, history_id)
    update_google_drive_load_history(
        username,
        history_id,
        status="stopped",
        current_file_id=None,
        current_file_name=None,
    )
    _set_google_drive_progress(username, status="stopped")
    return GoogleDriveStopResponse(success=True, status="stopped")


async def delete_google_drive_history(
    history_id: int,
    current_user=Depends(get_current_user),
) -> GoogleDriveDeleteResponse:
    username = _require_username(current_user)
    history = get_google_drive_load_history(username, history_id)
    if not history:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="履歴が見つかりません。")
    if history.status in {"indexing", "starting"}:
        return GoogleDriveDeleteResponse(success=False, status=history.status, removed_count=0)
    target_id = (history.folder_id or "").strip()
    if target_id and has_active_google_drive_history(username, target_id):
        return GoogleDriveDeleteResponse(success=False, status="indexing", removed_count=0)

    removed_count = delete_google_drive_entries_by_folder_id(
        user_id=username,
        folder_id=target_id,
    )
    finalize_google_drive_index()
    deleted_history = create_google_drive_load_history(
        username=username,
        folder_id=target_id,
        folder_name=history.folder_name,
        status="deleted",
        files=[],
        processed_count=0,
        total_count=0,
        file_count=removed_count,
    )
    logger.info(
        "GoogleDrive index deleted for %s (target=%s, removed=%s, history_id=%s)",
        username,
        target_id,
        removed_count,
        deleted_history.id,
    )
    return GoogleDriveDeleteResponse(success=True, status="deleted", removed_count=removed_count)


def _require_username(user) -> str:
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="ログインが必要です。")

    identifier = getattr(user, "identifier", None) or getattr(user, "id", None)
    if not identifier:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="ユーザー情報を確認できませんでした。")
    return identifier


def _build_response(records: List[UserMcpSettingRecord]) -> McpSettingListResponse:
    google_picker = None
    config = get_google_picker_config()
    if config:
        google_picker = GooglePickerConfigResponse(
            api_key=config[0],
            client_id=config[1],
            origin=config[2],
            redirect_uri=config[3],
        )
    return McpSettingListResponse(
        entries=[_record_to_response(record) for record in records],
        allowed_mcp_keys=list(_ALLOWED_MCP_KEYS),
        google_picker=google_picker,
    )


def _get_google_drive_progress(user_id: str) -> GoogleDriveProgressState:
    with _GOOGLE_DRIVE_PROGRESS_LOCK:
        return _GOOGLE_DRIVE_PROGRESS.get(
            user_id,
            GoogleDriveProgressState(status="idle", total=0, processed=0),
        )


def _set_google_drive_progress(
    user_id: str,
    *,
    status: str | None = None,
    total: int | None = None,
    processed: int | None = None,
) -> GoogleDriveProgressState:
    with _GOOGLE_DRIVE_PROGRESS_LOCK:
        current = _GOOGLE_DRIVE_PROGRESS.get(
            user_id,
            GoogleDriveProgressState(status="idle", total=0, processed=0),
        )
        next_state = GoogleDriveProgressState(
            status=status or current.status,
            total=current.total if total is None else total,
            processed=current.processed if processed is None else processed,
        )
        _GOOGLE_DRIVE_PROGRESS[user_id] = next_state
        return next_state


def _cancel_google_drive_history(user_id: str, history_id: int) -> None:
    with _GOOGLE_DRIVE_CANCELLED_LOCK:
        cancelled = _GOOGLE_DRIVE_CANCELLED.get(user_id)
        if cancelled is None:
            cancelled = set()
            _GOOGLE_DRIVE_CANCELLED[user_id] = cancelled
        cancelled.add(history_id)


def _is_google_drive_cancelled(user_id: str, history_id: int) -> bool:
    with _GOOGLE_DRIVE_CANCELLED_LOCK:
        return history_id in _GOOGLE_DRIVE_CANCELLED.get(user_id, set())


def _clear_google_drive_cancelled(user_id: str, history_id: int) -> None:
    with _GOOGLE_DRIVE_CANCELLED_LOCK:
        cancelled = _GOOGLE_DRIVE_CANCELLED.get(user_id)
        if not cancelled:
            return
        cancelled.discard(history_id)
        if not cancelled:
            _GOOGLE_DRIVE_CANCELLED.pop(user_id, None)


def _record_to_response(record: UserMcpSettingRecord) -> McpSettingEntryResponse:
    return McpSettingEntryResponse(
        mcp_key=record.mcp_key,
        enabled=bool(record.enabled),
        aws_access_key_id=record.aws_access_key_id,
        aws_secret_access_key=record.aws_secret_access_key,
        google_drive_folder_id=record.google_drive_folder_id,
        bitbucket_api_token=record.bitbucket_api_token,
        bitbucket_email=record.bitbucket_email,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def _dedupe_google_drive_files(
    documents: Sequence[dict],
) -> list[GoogleDriveLoadHistoryFileInput]:
    seen: set[str] = set()
    results: list[GoogleDriveLoadHistoryFileInput] = []
    for doc in documents:
        file_id = str(
            doc.get("id")
            or doc.get("file_id")
            or doc.get("document_id")
            or ""
        ).strip()
        file_name = str(
            doc.get("name")
            or doc.get("file_name")
            or doc.get("title")
            or ""
        ).strip()
        if not file_name:
            metadata = doc.get("metadata")
            if isinstance(metadata, dict):
                file_name = str(
                    metadata.get("file_name")
                    or metadata.get("name")
                    or metadata.get("title")
                    or ""
                ).strip()
        if file_id:
            key = f"id:{file_id}"
        elif file_name:
            key = f"name:{file_name}"
        else:
            continue
        if key in seen:
            continue
        seen.add(key)
        results.append(GoogleDriveLoadHistoryFileInput(file_id=file_id, file_name=file_name))
    return results


def _insert_before_catchall(routes: list, new_route: APIRoute) -> None:
    for idx, existing_route in enumerate(routes):
        if getattr(existing_route, "path", None) == "/{full_path:path}":
            routes.insert(idx, new_route)
            return
    routes.append(new_route)


def _mount_routes() -> None:
    if getattr(app.state, "mcp_settings_routes_added", False):
        return

    api_get_route = APIRoute(
        path="/api/mcp-settings",
        endpoint=fetch_mcp_settings,
        methods=["GET"],
        response_model=McpSettingListResponse,
        name="mcp_settings_entries",
        tags=["mcp_settings"],
    )
    api_put_route = APIRoute(
        path="/api/mcp-settings",
        endpoint=update_mcp_settings,
        methods=["PUT"],
        response_model=McpSettingListResponse,
        name="mcp_settings_update",
        tags=["mcp_settings"],
    )
    api_drive_oauth_route = APIRoute(
        path="/api/google-drive/oauth-code",
        endpoint=exchange_google_drive_auth_code,
        methods=["POST"],
        response_model=GoogleDriveAuthCodeResponse,
        name="google_drive_oauth_code",
        tags=["google_drive"],
    )
    api_drive_access_token_route = APIRoute(
        path="/api/google-drive/access-token",
        endpoint=fetch_google_drive_access_token,
        methods=["GET"],
        response_model=GoogleDriveAccessTokenResponse,
        name="google_drive_access_token",
        tags=["google_drive"],
    )
    api_drive_refresh_token_reset_route = APIRoute(
        path="/api/google-drive/refresh-token/reset",
        endpoint=reset_google_drive_refresh_token,
        methods=["POST"],
        response_model=GoogleDriveTokenResetResponse,
        name="google_drive_refresh_token_reset",
        tags=["google_drive"],
    )
    api_drive_route = APIRoute(
        path="/api/google-drive/read",
        endpoint=read_google_drive_folder,
        methods=["POST"],
        response_model=GoogleDriveReadResponse,
        name="google_drive_read",
        tags=["google_drive"],
    )
    api_drive_progress_route = APIRoute(
        path="/api/google-drive/progress",
        endpoint=fetch_google_drive_progress,
        methods=["GET"],
        response_model=GoogleDriveProgressResponse,
        name="google_drive_progress",
        tags=["google_drive"],
    )
    api_drive_history_route = APIRoute(
        path="/api/google-drive/history",
        endpoint=fetch_google_drive_histories,
        methods=["GET"],
        response_model=GoogleDriveHistoryListResponse,
        name="google_drive_history",
        tags=["google_drive"],
    )
    api_drive_history_detail_route = APIRoute(
        path="/api/google-drive/history/{history_id}",
        endpoint=fetch_google_drive_history_detail,
        methods=["GET"],
        response_model=GoogleDriveHistoryDetailResponse,
        name="google_drive_history_detail",
        tags=["google_drive"],
    )
    api_drive_history_stop_route = APIRoute(
        path="/api/google-drive/history/{history_id}/stop",
        endpoint=stop_google_drive_history,
        methods=["POST"],
        response_model=GoogleDriveStopResponse,
        name="google_drive_history_stop",
        tags=["google_drive"],
    )
    api_drive_history_delete_route = APIRoute(
        path="/api/google-drive/history/{history_id}/delete",
        endpoint=delete_google_drive_history,
        methods=["POST"],
        response_model=GoogleDriveDeleteResponse,
        name="google_drive_history_delete",
        tags=["google_drive"],
    )

    for new_route in (
        api_get_route,
        api_put_route,
        api_drive_oauth_route,
        api_drive_access_token_route,
        api_drive_refresh_token_reset_route,
        api_drive_route,
        api_drive_progress_route,
        api_drive_history_route,
        api_drive_history_detail_route,
        api_drive_history_stop_route,
        api_drive_history_delete_route,
    ):
        _insert_before_catchall(router.routes, new_route)
        _insert_before_catchall(app.routes, new_route)

    app.state.mcp_settings_routes_added = True


_mount_routes()


__all__ = [
    "fetch_mcp_settings",
    "update_mcp_settings",
    "exchange_google_drive_auth_code",
    "fetch_google_drive_access_token",
    "reset_google_drive_refresh_token",
    "read_google_drive_folder",
    "fetch_google_drive_progress",
    "fetch_google_drive_histories",
    "fetch_google_drive_history_detail",
    "stop_google_drive_history",
    "delete_google_drive_history",
]
