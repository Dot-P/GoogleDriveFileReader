from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from app.auth_db import (
    UserMcpSettingRecord,
    UserMcpSettingUpdate,
    list_user_mcp_settings,
    replace_user_mcp_settings,
)
from app.user_guid_config import MCP_SETTINGS_ALLOWED_MCP_KEYS

_ALLOWED_KEYS: tuple[str, ...] = tuple(MCP_SETTINGS_ALLOWED_MCP_KEYS)
AwsCredentials = Tuple[str | None, str | None]
BitbucketCredentials = Tuple[str | None, str | None]


@dataclass(frozen=True)
class McpSettingsSnapshot:
    enabled: Dict[str, bool]
    aws_credentials: AwsCredentials
    bitbucket_credentials: BitbucketCredentials


def allowed_mcp_keys() -> tuple[str, ...]:
    return _ALLOWED_KEYS


def fetch_filtered_records(username: str) -> List[UserMcpSettingRecord]:
    records = list_user_mcp_settings(username)
    return _ensure_default_records(username, records)


def update_filtered_records(
    username: str, updates: Sequence[UserMcpSettingUpdate]
) -> List[UserMcpSettingRecord]:
    records = replace_user_mcp_settings(username, updates)
    return _ensure_default_records(username, records)


def fetch_settings_map(username: str) -> Dict[str, bool]:
    return fetch_settings_snapshot(username).enabled


def fetch_settings_snapshot(username: str) -> McpSettingsSnapshot:
    records = fetch_filtered_records(username)
    return McpSettingsSnapshot(
        enabled=records_to_settings_map(records),
        aws_credentials=extract_aws_credentials(records),
        bitbucket_credentials=extract_bitbucket_credentials(records),
    )


def records_to_settings_map(records: Sequence[UserMcpSettingRecord]) -> Dict[str, bool]:
    settings: Dict[str, bool] = {}
    for record in records:
        settings[record.mcp_key] = bool(record.enabled)
    return settings


def extract_aws_credentials(records: Sequence[UserMcpSettingRecord]) -> AwsCredentials:
    for record in records:
        if record.mcp_key != "aws_cloudwatch_mcp":
            continue
        access_key_id = record.aws_access_key_id or None
        secret_access_key = record.aws_secret_access_key or None
        return (access_key_id, secret_access_key)
    return (None, None)


def extract_bitbucket_credentials(records: Sequence[UserMcpSettingRecord]) -> BitbucketCredentials:
    for record in records:
        if record.mcp_key != "bitbucket_mcp":
            continue
        return (record.bitbucket_api_token or None, record.bitbucket_email or None)
    return (None, None)


def _filter_records(records: Sequence[UserMcpSettingRecord]) -> List[UserMcpSettingRecord]:
    allowed = set(_ALLOWED_KEYS)
    filtered: List[UserMcpSettingRecord] = []
    for record in records:
        if record.mcp_key not in allowed:
            continue
        filtered.append(
            UserMcpSettingRecord(
                username=record.username,
                mcp_key=record.mcp_key,
                enabled=bool(record.enabled),
                aws_access_key_id=record.aws_access_key_id,
                aws_secret_access_key=record.aws_secret_access_key,
                google_drive_folder_id=record.google_drive_folder_id,
                bitbucket_api_token=record.bitbucket_api_token,
                bitbucket_email=record.bitbucket_email,
                google_drive_refresh_token=record.google_drive_refresh_token,
                google_drive_access_token=record.google_drive_access_token,
                google_drive_token_expires_at=record.google_drive_token_expires_at,
                created_at=record.created_at,
                updated_at=record.updated_at,
            )
        )
    return filtered


def _ensure_default_records(
    username: str, records: Sequence[UserMcpSettingRecord]
) -> List[UserMcpSettingRecord]:
    record_map = {record.mcp_key: record for record in records}
    missing_keys = [key for key in _ALLOWED_KEYS if key not in record_map]
    if not missing_keys and len(record_map) == len(_ALLOWED_KEYS):
        return _filter_records(records)

    updates: List[UserMcpSettingUpdate] = []
    for key in _ALLOWED_KEYS:
        current = record_map.get(key)
        aws_access_key_id = None
        aws_secret_access_key = None
        google_drive_folder_id = None
        bitbucket_api_token = None
        bitbucket_email = None
        if key == "aws_cloudwatch_mcp" and current:
            aws_access_key_id = current.aws_access_key_id
            aws_secret_access_key = current.aws_secret_access_key
        if key == "google_drive_mcp" and current:
            google_drive_folder_id = current.google_drive_folder_id
        if key == "bitbucket_mcp" and current:
            bitbucket_api_token = current.bitbucket_api_token
            bitbucket_email = current.bitbucket_email
        updates.append(
            UserMcpSettingUpdate(
                mcp_key=key,
                enabled=bool(current.enabled) if current else False,
                aws_access_key_id=aws_access_key_id,
                aws_secret_access_key=aws_secret_access_key,
                google_drive_folder_id=google_drive_folder_id,
                bitbucket_api_token=bitbucket_api_token,
                bitbucket_email=bitbucket_email,
            )
        )

    return _filter_records(replace_user_mcp_settings(username, updates))


__all__ = [
    "allowed_mcp_keys",
    "fetch_filtered_records",
    "fetch_settings_map",
    "fetch_settings_snapshot",
    "records_to_settings_map",
    "update_filtered_records",
    "extract_aws_credentials",
    "extract_bitbucket_credentials",
    "AwsCredentials",
    "BitbucketCredentials",
    "McpSettingsSnapshot",
]
