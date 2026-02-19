from __future__ import annotations

import chainlit as cl
from agents.tool import function_tool

from app.google_drive_memory import format_document_snippet, search_documents_sync


def _resolve_user_id() -> str | None:
    try:
        user = cl.user_session.get("user")
    except RuntimeError:
        return None
    if not user:
        return None
    return getattr(user, "identifier", None) or getattr(user, "id", None)


@function_tool(
    name_override="google_drive_search",
    description_override=(
        "GoogleDriveのインデックスから文書を検索します。"
        "query を渡すと関連するファイルの内容を返します。"
    ),
    strict_mode=True,
)
def google_drive_search_tool(query: str, top_k: int = 5) -> str:
    """Search indexed GoogleDrive documents and return relevant snippets."""
    user_id = _resolve_user_id()
    if not user_id:
        raise ValueError("ユーザー情報が取得できません。")

    results = search_documents_sync(query, user_id=user_id, top_k=top_k)
    if not results:
        return "一致するドキュメントが見つかりませんでした。"

    snippets = [format_document_snippet(entry) for entry in results]
    return "\n\n".join(snippets)


__all__ = ["google_drive_search_tool"]
