from __future__ import annotations

from fastapi import Depends, HTTPException, status
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field

from chainlit.auth import get_current_user
from chainlit.server import app, router

from app.auth_db import (
    get_activity_search_visibility,
    set_activity_search_visibility,
)


class UserSettingsResponse(BaseModel):
    activity_search_visible: bool = Field(description="Activity Search に表示してよいか")


class UserSettingsPayload(BaseModel):
    activity_search_visible: bool = Field(description="Activity Search に表示してよいか")


async def fetch_user_settings(current_user=Depends(get_current_user)) -> UserSettingsResponse:
    username = _require_username(current_user)
    visible = get_activity_search_visibility(username)
    return UserSettingsResponse(activity_search_visible=visible)


async def update_user_settings(
    payload: UserSettingsPayload,
    current_user=Depends(get_current_user),
) -> UserSettingsResponse:
    username = _require_username(current_user)
    updated = set_activity_search_visibility(username, payload.activity_search_visible)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="ユーザー情報が見つかりません。")
    return UserSettingsResponse(activity_search_visible=updated)


def _require_username(user) -> str:
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="ログインが必要です。")

    identifier = getattr(user, "identifier", None) or getattr(user, "id", None)
    if not identifier:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="ユーザー情報を確認できませんでした。")
    return identifier


def _insert_before_catchall(routes: list, new_route: APIRoute) -> None:
    for idx, existing_route in enumerate(routes):
        if getattr(existing_route, "path", None) == "/{full_path:path}":
            routes.insert(idx, new_route)
            return
    routes.append(new_route)


def _mount_routes() -> None:
    if getattr(app.state, "user_settings_routes_added", False):
        return

    api_get_route = APIRoute(
        path="/api/activity-search-visibility/get",
        endpoint=fetch_user_settings,
        methods=["GET"],
        name="activity_search_visibility_fetch",
        tags=["user_settings"],
    )
    api_post_route = APIRoute(
        path="/api/activity-search-visibility/set",
        endpoint=update_user_settings,
        methods=["POST"],
        name="activity_search_visibility_update",
        tags=["user_settings"],
    )

    for new_route in (api_get_route, api_post_route):
        _insert_before_catchall(router.routes, new_route)
        _insert_before_catchall(app.routes, new_route)

    app.state.user_settings_routes_added = True


_mount_routes()


__all__ = [
    "fetch_user_settings",
    "update_user_settings",
]
