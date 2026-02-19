from __future__ import annotations

import asyncio
import logging
from datetime import datetime

from app.auth_db import (
    get_google_drive_tokens,
    has_active_google_drive_history,
    list_google_drive_load_histories,
    update_google_drive_tokens,
)
from app.services.google_oauth import GoogleOAuthError, refresh_access_token

logger = logging.getLogger(__name__)


async def maybe_refresh_google_drive_on_login(username: str) -> None:
    if not username:
        return
    token_record = get_google_drive_tokens(username)
    refresh_token = token_record.refresh_token
    if not refresh_token:
        return

    try:
        refreshed = refresh_access_token(refresh_token)
    except GoogleOAuthError as exc:
        logger.warning("GoogleDrive refresh skipped for %s: %s", username, exc)
        return

    update_google_drive_tokens(
        username,
        access_token=refreshed.access_token,
        expires_at=refreshed.expires_at(),
    )

    try:
        from app.mcp_settings_routes import read_google_drive_folder, GoogleDriveReadPayload
    except Exception as exc:  # pragma: no cover - defensive import guard
        logger.warning("GoogleDrive refresh skipped for %s: %s", username, exc)
        return

    targets = _get_google_drive_targets(username)
    if not targets:
        return

    for target_id in targets.keys():
        if has_active_google_drive_history(username, target_id):
            continue
        selection = _resolve_drive_selection(refreshed.access_token, target_id)
        if not selection:
            continue

        payload = GoogleDriveReadPayload(
            folder_id=selection.get("folder_id"),
            file_id=selection.get("file_id"),
            access_token=refreshed.access_token,
        )
        try:
            # Trigger background indexing without blocking login.
            await read_google_drive_folder(payload, current_user=_FakeUser(username))
            logger.info("GoogleDrive refresh started for %s (target=%s)", username, target_id)
        except Exception as exc:
            logger.warning(
                "GoogleDrive refresh failed for %s (target=%s): %s",
                username,
                target_id,
                exc,
            )


def _get_google_drive_targets(username: str) -> dict[str, datetime | None]:
    histories = list_google_drive_load_histories(username)
    latest_by_id: dict[str, datetime | None] = {}
    latest_status_by_id: dict[str, str] = {}
    for history in histories:
        target_id = (history.folder_id or "").strip()
        if not target_id:
            continue
        last_updated = history.updated_at or history.created_at
        if target_id not in latest_by_id:
            latest_by_id[target_id] = last_updated
            latest_status_by_id[target_id] = (history.status or "").strip().lower()
            continue
        existing = latest_by_id[target_id]
        if existing is None or (last_updated and last_updated > existing):
            latest_by_id[target_id] = last_updated
            latest_status_by_id[target_id] = (history.status or "").strip().lower()
    return {
        target_id: last_updated
        for target_id, last_updated in latest_by_id.items()
        if latest_status_by_id.get(target_id) != "deleted"
    }


class _FakeUser:
    def __init__(self, identifier: str) -> None:
        self.identifier = identifier


def _resolve_drive_selection(access_token: str, target_id: str) -> dict[str, str] | None:
    if not access_token or not target_id:
        return None
    try:
        from app.services.google_drive_reader import GoogleDriveReader
    except Exception as exc:  # pragma: no cover - defensive import guard
        logger.warning("GoogleDrive selection resolve skipped (target=%s): %s", target_id, exc)
        return None
    reader = GoogleDriveReader(None)
    items, _, _ = reader.list_file_items(access_token, file_ids=[target_id])
    if not items:
        return None
    item = items[0]
    mime_type = str(item.get("mimeType") or "").strip()
    if mime_type == "application/vnd.google-apps.folder":
        return {"folder_id": target_id}
    return {"file_id": target_id}
