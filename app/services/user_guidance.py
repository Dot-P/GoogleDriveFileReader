from __future__ import annotations

from typing import Dict, List, Sequence

from app.auth_db import (
    UserGuidRecord,
    UserGuidUpdate,
    list_user_guid_prompts,
    replace_user_guid_prompts,
)
from app.user_guid_config import GUID_ALLOWED_MCP_KEYS

_ALLOWED_KEYS: tuple[str, ...] = tuple(GUID_ALLOWED_MCP_KEYS)


def allowed_mcp_keys() -> tuple[str, ...]:
    return _ALLOWED_KEYS


def fetch_filtered_records(username: str) -> List[UserGuidRecord]:
    records = list_user_guid_prompts(username)
    return _filter_records(records)


def update_filtered_records(
    username: str, updates: Sequence[UserGuidUpdate]
) -> List[UserGuidRecord]:
    records = replace_user_guid_prompts(username, updates)
    return _filter_records(records)


def fetch_guidance_map(username: str) -> Dict[str, str]:
    records = fetch_filtered_records(username)
    return records_to_guidance_map(records)


def records_to_guidance_map(records: Sequence[UserGuidRecord]) -> Dict[str, str]:
    guidance: Dict[str, str] = {}
    for record in records:
        prompt = (record.prompt or "").strip()
        if prompt:
            guidance[record.mcp_key] = prompt
    return guidance


def _filter_records(records: Sequence[UserGuidRecord]) -> List[UserGuidRecord]:
    allowed = set(_ALLOWED_KEYS)
    filtered: List[UserGuidRecord] = []
    for record in records:
        if record.mcp_key not in allowed:
            continue
        prompt = (record.prompt or "").strip()
        filtered.append(
            UserGuidRecord(
                username=record.username,
                mcp_key=record.mcp_key,
                prompt=prompt,
                created_at=record.created_at,
                updated_at=record.updated_at,
            )
        )
    return filtered


__all__ = [
    "allowed_mcp_keys",
    "fetch_filtered_records",
    "fetch_guidance_map",
    "records_to_guidance_map",
    "update_filtered_records",
]

