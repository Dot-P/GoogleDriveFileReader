from __future__ import annotations

from datetime import datetime
from typing import List, Sequence

from fastapi import Depends, HTTPException, status
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, field_validator, model_validator

from chainlit.auth import get_current_user
from chainlit.server import app, router

from app.auth_db import InvalidGuidEntryError, UserGuidRecord, UserGuidUpdate
from app.services import user_guidance as user_guidance_service


_ALLOWED_MCP_KEYS: tuple[str, ...] = user_guidance_service.allowed_mcp_keys()


class UserGuidEntryPayload(BaseModel):
    mcp_key: str = Field(description="MCPサーバーの識別子")
    prompt: str | None = Field(default="", description="ユーザーの指示内容")

    @field_validator("mcp_key")
    @classmethod
    def validate_mcp_key(cls, value: str) -> str:
        candidate = (value or "").strip()
        if candidate not in _ALLOWED_MCP_KEYS:
            raise ValueError("無効なMCPサーバーが選択されました。")
        return candidate

    @field_validator("prompt")
    @classmethod
    def normalize_prompt(cls, value: str | None) -> str:
        text = (value or "").strip()
        if len(text) > 4000:
            raise ValueError("指示は4000文字以内で入力してください。")
        return text


class UserGuidListPayload(BaseModel):
    entries: List[UserGuidEntryPayload] = Field(default_factory=list)

    @model_validator(mode="after")
    def ensure_unique_mcp_keys(self) -> "UserGuidListPayload":
        seen = set()
        for entry in self.entries:
            if entry.mcp_key in seen:
                raise ValueError("同じMCPサーバーに複数の指示を登録することはできません。")
            seen.add(entry.mcp_key)
        return self


class UserGuidEntryResponse(BaseModel):
    mcp_key: str
    prompt: str
    created_at: datetime
    updated_at: datetime


class UserGuidListResponse(BaseModel):
    entries: List[UserGuidEntryResponse]
    allowed_mcp_keys: Sequence[str]


async def fetch_guid_entries(current_user=Depends(get_current_user)) -> UserGuidListResponse:
    username = _require_username(current_user)
    records = user_guidance_service.fetch_filtered_records(username)
    return _build_response(records)


async def update_guid_entries(
    payload: UserGuidListPayload,
    current_user=Depends(get_current_user),
) -> UserGuidListResponse:
    username = _require_username(current_user)
    updates = [UserGuidUpdate(mcp_key=entry.mcp_key, prompt=entry.prompt or "") for entry in payload.entries]
    try:
        records = user_guidance_service.update_filtered_records(username, updates)
    except InvalidGuidEntryError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return _build_response(records)


def _require_username(user) -> str:
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="ログインが必要です。")

    identifier = getattr(user, "identifier", None) or getattr(user, "id", None)
    if not identifier:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="ユーザー情報を確認できませんでした。")
    return identifier


def _build_response(records: List[UserGuidRecord]) -> UserGuidListResponse:
    return UserGuidListResponse(
        entries=[_record_to_response(record) for record in records],
        allowed_mcp_keys=list(_ALLOWED_MCP_KEYS),
    )


def _record_to_response(record: UserGuidRecord) -> UserGuidEntryResponse:
    return UserGuidEntryResponse(
        mcp_key=record.mcp_key,
        prompt=record.prompt,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def _insert_before_catchall(routes: list, new_route: APIRoute) -> None:
    for idx, existing_route in enumerate(routes):
        if getattr(existing_route, "path", None) == "/{full_path:path}":
            routes.insert(idx, new_route)
            return
    routes.append(new_route)


def _mount_routes() -> None:
    if getattr(app.state, "user_guid_routes_added", False):
        return

    api_get_route = APIRoute(
        path="/api/user-guid",
        endpoint=fetch_guid_entries,
        methods=["GET"],
        response_model=UserGuidListResponse,
        name="user_guid_entries",
        tags=["user_guid"],
    )
    api_put_route = APIRoute(
        path="/api/user-guid",
        endpoint=update_guid_entries,
        methods=["PUT"],
        response_model=UserGuidListResponse,
        name="user_guid_update",
        tags=["user_guid"],
    )

    for new_route in (api_get_route, api_put_route):
        _insert_before_catchall(router.routes, new_route)
        _insert_before_catchall(app.routes, new_route)

    app.state.user_guid_routes_added = True


_mount_routes()


__all__ = [
    "fetch_guid_entries",
    "update_guid_entries",
]
