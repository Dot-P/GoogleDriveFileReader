from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional
from urllib import error, parse, request


GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"


@dataclass(frozen=True)
class GoogleOAuthTokenResponse:
    access_token: str
    expires_in: Optional[int]
    refresh_token: Optional[str]
    scope: Optional[str]
    token_type: Optional[str]

    def expires_at(self) -> Optional[datetime]:
        if not self.expires_in:
            return None
        return datetime.now(timezone.utc) + timedelta(seconds=int(self.expires_in))


class GoogleOAuthError(RuntimeError):
    pass


def exchange_auth_code(code: str, redirect_uri: Optional[str]) -> GoogleOAuthTokenResponse:
    client_id, client_secret = _get_google_oauth_credentials()
    payload = {
        "code": code,
        "client_id": client_id,
        "client_secret": client_secret,
        "grant_type": "authorization_code",
    }
    if redirect_uri:
        payload["redirect_uri"] = redirect_uri
    data = _post_form(GOOGLE_TOKEN_ENDPOINT, payload)
    return _parse_token_response(data)


def refresh_access_token(refresh_token: str) -> GoogleOAuthTokenResponse:
    client_id, client_secret = _get_google_oauth_credentials()
    payload = {
        "refresh_token": refresh_token,
        "client_id": client_id,
        "client_secret": client_secret,
        "grant_type": "refresh_token",
    }
    data = _post_form(GOOGLE_TOKEN_ENDPOINT, payload)
    return _parse_token_response(data)


def _get_google_oauth_credentials() -> tuple[str, str]:
    client_id = os.getenv("GOOGLE_PICKER_CLIENT_ID", "").strip()
    client_secret = os.getenv("GOOGLE_PICKER_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        raise GoogleOAuthError("GOOGLE_PICKER_CLIENT_ID / GOOGLE_PICKER_CLIENT_SECRET が不足しています。")
    return client_id, client_secret


def _post_form(url: str, payload: dict) -> dict:
    data = parse.urlencode(payload).encode()
    req = request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    try:
        with request.urlopen(req, timeout=15) as resp:
            body = resp.read().decode("utf-8")
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise GoogleOAuthError(detail or "Google OAuth API エラーが発生しました。") from exc
    except error.URLError as exc:
        raise GoogleOAuthError("Google OAuth API に接続できませんでした。") from exc
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise GoogleOAuthError("Google OAuth API の応答解析に失敗しました。") from exc


def _parse_token_response(payload: dict) -> GoogleOAuthTokenResponse:
    access_token = str(payload.get("access_token") or "").strip()
    if not access_token:
        raise GoogleOAuthError("アクセストークンが取得できませんでした。")
    expires_in = payload.get("expires_in")
    refresh_token = payload.get("refresh_token")
    scope = payload.get("scope")
    token_type = payload.get("token_type")
    expires_value: Optional[int] = None
    if expires_in is not None:
        try:
            expires_value = int(float(expires_in))
        except (TypeError, ValueError):
            expires_value = None
    return GoogleOAuthTokenResponse(
        access_token=access_token,
        expires_in=expires_value,
        refresh_token=str(refresh_token).strip() if refresh_token else None,
        scope=str(scope).strip() if scope else None,
        token_type=str(token_type).strip() if token_type else None,
    )


__all__ = [
    "GoogleOAuthTokenResponse",
    "GoogleOAuthError",
    "exchange_auth_code",
    "refresh_access_token",
]
