from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable, Tuple
from zoneinfo import ZoneInfo

import chainlit as cl
from agents.tool import function_tool

from app.auth_db import list_activity_search_visible_usernames, list_auth_usernames
from app.memory import search_with_filters

JST = ZoneInfo("Asia/Tokyo")


@dataclass(frozen=True)
class _UserContext:
    username: str | None
    role: str | None


def _resolve_user_context() -> _UserContext:
    try:
        user = cl.user_session.get("user")
    except RuntimeError:
        return _UserContext(username=None, role=None)
    if not user:
        return _UserContext(username=None, role=None)
    metadata = getattr(user, "metadata", None) or {}
    role = metadata.get("role") if isinstance(metadata, dict) else None
    username = getattr(user, "identifier", None) or getattr(user, "id", None)
    return _UserContext(username=username, role=role)


def _list_usernames(
    exclude: Iterable[str],
    *,
    visible_only: Iterable[str] | None = None,
    current_user: str | None = None,
) -> list[str]:
    blocked = {name for name in exclude if name}
    names = [name for name in list_auth_usernames() if name]
    if visible_only is not None:
        allowed = {name for name in visible_only if name}
        if current_user:
            allowed.add(current_user)
        names = [name for name in names if name in allowed]
    return [name for name in names if name not in blocked]


def _resolve_target_user(user_name: str | None, available: list[str]) -> str | None:
    if not user_name:
        return None
    candidate = user_name.strip()
    if not candidate:
        return None
    if candidate in available:
        return candidate
    lowered = candidate.lower()
    for name in available:
        if name.lower() == lowered:
            return name
    return candidate


def _parse_date_range(text: str | None, now: datetime) -> Tuple[datetime | None, datetime | None]:
    if not text or not text.strip():
        return None, None
    raw = text.strip()

    normalized = raw.replace("〜", "~").replace("～", "~")
    normalized = normalized.replace("−", "-").replace("―", "-").replace("–", "-")
    normalized = normalized.replace("から", "~").replace("まで", "")

    range_match = re.fullmatch(r"(.+?)\s*(?:~|\s+-\s+|to)\s*(.+)", normalized, flags=re.IGNORECASE)
    if range_match:
        start = _parse_single_date(range_match.group(1).strip(), now)
        end = _parse_single_date(range_match.group(2).strip(), now)
        return _expand_range(start, end)

    single = _parse_single_date(normalized, now)
    if single is None:
        return None, None
    return _expand_range(single, single)


def _expand_range(start: datetime | None, end: datetime | None) -> Tuple[datetime | None, datetime | None]:
    if not start and not end:
        return None, None
    if start and not end:
        end = start
    if end and not start:
        start = end
    if not start or not end:
        return None, None
    start_day = start.replace(hour=0, minute=0, second=0, microsecond=0)
    end_day = end.replace(hour=23, minute=59, second=59, microsecond=999999)
    return start_day, end_day


def _parse_single_date(text: str, now: datetime) -> datetime | None:
    if not text:
        return None

    text = text.strip()
    if not text:
        return None

    relative = _parse_relative_date(text, now)
    if relative:
        return relative

    year_only = re.fullmatch(r"(\d{4})年?", text)
    if year_only:
        year = int(year_only.group(1))
        return datetime(year, 1, 1, tzinfo=JST)

    # YYYY/MM/DD or YYYY-MM-DD with optional time
    full_date = re.fullmatch(
        r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:\s+(\d{1,2}):(\d{2})(?::(\d{2}))?)?",
        text,
    )
    if full_date:
        year = int(full_date.group(1))
        month = int(full_date.group(2))
        day = int(full_date.group(3))
        hour = int(full_date.group(4) or 0)
        minute = int(full_date.group(5) or 0)
        second = int(full_date.group(6) or 0)
        return datetime(year, month, day, hour, minute, second, tzinfo=JST)

    # YYYY年M月D日
    jp_date = re.fullmatch(
        r"(\d{4})年(\d{1,2})月(\d{1,2})日(?:\s*(\d{1,2}):(\d{2}))?",
        text,
    )
    if jp_date:
        year = int(jp_date.group(1))
        month = int(jp_date.group(2))
        day = int(jp_date.group(3))
        hour = int(jp_date.group(4) or 0)
        minute = int(jp_date.group(5) or 0)
        return datetime(year, month, day, hour, minute, tzinfo=JST)

    # M/D or M月D日 (assume current year)
    md_date = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})", text)
    if md_date:
        month = int(md_date.group(1))
        day = int(md_date.group(2))
        return datetime(now.year, month, day, tzinfo=JST)

    md_jp = re.fullmatch(r"(\d{1,2})月(\d{1,2})日", text)
    if md_jp:
        month = int(md_jp.group(1))
        day = int(md_jp.group(2))
        return datetime(now.year, month, day, tzinfo=JST)

    # M月 (assume current year)
    month_only = re.fullmatch(r"(\d{1,2})月", text)
    if month_only:
        month = int(month_only.group(1))
        return datetime(now.year, month, 1, tzinfo=JST)

    if text == "今年":
        return datetime(now.year, 1, 1, tzinfo=JST)
    if text == "去年":
        return datetime(now.year - 1, 1, 1, tzinfo=JST)
    if text == "来年":
        return datetime(now.year + 1, 1, 1, tzinfo=JST)

    return None


def _parse_relative_date(text: str, now: datetime) -> datetime | None:
    if text in {"今日", "本日"}:
        return now
    if text == "昨日":
        return now - timedelta(days=1)
    if text == "一昨日":
        return now - timedelta(days=2)
    if text == "明日":
        return now + timedelta(days=1)
    if text == "明後日":
        return now + timedelta(days=2)
    return None


@function_tool(
    name_override="chat_memory_search",
    description_override=(
        "チャット履歴の意味検索ツールです。"
        "user_name と datetime を指定できます。"
        "user_name が未指定の場合はユーザー一覧を返します。"
    ),
    strict_mode=True,
)
def chat_memory_search_tool(
    query: str,
    user_name: str | None = None,
    datetime_text: str | None = None,
    top_k: int = 5,
) -> str:
    context = _resolve_user_context()
    if not context.username:
        raise ValueError("ユーザー情報が取得できません。")

    is_admin = context.role == "admin" or context.username == "admin"
    excluded: list[str] = []
    visible_users = None if is_admin else list_activity_search_visible_usernames()
    available_users = _list_usernames(
        excluded,
        visible_only=visible_users,
        current_user=context.username,
    )

    if not user_name or not user_name.strip():
        if not available_users:
            return "参照可能なユーザーが見つかりませんでした。"
        return "参照可能なユーザー一覧:\n" + "\n".join(sorted(available_users))

    target_user = _resolve_target_user(user_name, available_users)
    if not is_admin and target_user not in available_users and target_user != context.username:
        return "指定したユーザーの履歴は参照できません。"

    now = datetime.now(JST)
    start_at, end_at = _parse_date_range(datetime_text, now)

    results = search_with_filters(
        query=query,
        user_ids=[target_user] if target_user else None,
        exclude_user_ids=excluded,
        start_at=start_at,
        end_at=end_at,
        top_k=top_k,
    )
    if not results:
        return "一致する履歴が見つかりませんでした。"
    return "\n\n".join(results)


__all__ = ["chat_memory_search_tool"]
