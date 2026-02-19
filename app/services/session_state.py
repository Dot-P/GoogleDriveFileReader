from __future__ import annotations

import asyncio
from typing import Any, Mapping

import chainlit as cl


class SessionState:
    """Helper around Chainlit's user_session storage."""

    _CONV_ID_KEY = "conv_id"
    _LOCK_KEY = "conv_lock"
    _SERVERS_KEY = "mcp_servers"
    _AGENT_KEY = "agent"
    _GUIDANCE_KEY = "user_guidance"
    _MCP_SETTINGS_KEY = "mcp_settings"
    _MCP_AWS_CREDENTIALS_KEY = "mcp_aws_credentials"
    _MCP_BITBUCKET_CREDENTIALS_KEY = "mcp_bitbucket_credentials"

    def __init__(self, storage: Any | None = None) -> None:
        self._storage = storage or cl.user_session

    def set_conversation_id(self, conv_id: str) -> None:
        self._storage.set(self._CONV_ID_KEY, conv_id)

    def get_conversation_id(self) -> str | None:
        return self._storage.get(self._CONV_ID_KEY)

    def set_lock(self, lock: asyncio.Lock) -> None:
        self._storage.set(self._LOCK_KEY, lock)

    def ensure_lock(self) -> asyncio.Lock:
        lock = self._storage.get(self._LOCK_KEY)
        if lock is None:
            lock = asyncio.Lock()
            self._storage.set(self._LOCK_KEY, lock)
        return lock

    def set_servers(self, servers: Mapping[str, Any]) -> None:
        self._storage.set(self._SERVERS_KEY, dict(servers))
        for key, server in servers.items():
            self._storage.set(key, server)

    def get_servers(self) -> Mapping[str, Any] | None:
        return self._storage.get(self._SERVERS_KEY)

    def set_agent(self, agent: Any) -> None:
        self._storage.set(self._AGENT_KEY, agent)

    def get_agent(self) -> Any:
        return self._storage.get(self._AGENT_KEY)

    def set_user_guidance(self, guidance: Mapping[str, str]) -> None:
        self._storage.set(self._GUIDANCE_KEY, dict(guidance))

    def get_user_guidance(self) -> dict[str, str]:
        return self._storage.get(self._GUIDANCE_KEY) or {}

    def set_mcp_settings(self, settings: Mapping[str, bool]) -> None:
        self._storage.set(self._MCP_SETTINGS_KEY, dict(settings))

    def get_mcp_settings(self) -> dict[str, bool]:
        return self._storage.get(self._MCP_SETTINGS_KEY) or {}

    def set_mcp_aws_credentials(self, credentials: tuple[str | None, str | None]) -> None:
        self._storage.set(self._MCP_AWS_CREDENTIALS_KEY, tuple(credentials))

    def get_mcp_aws_credentials(self) -> tuple[str | None, str | None]:
        stored = self._storage.get(self._MCP_AWS_CREDENTIALS_KEY)
        if stored is None:
            return (None, None)
        return tuple(stored)

    def set_mcp_bitbucket_credentials(self, credentials: tuple[str | None, str | None]) -> None:
        self._storage.set(self._MCP_BITBUCKET_CREDENTIALS_KEY, tuple(credentials))

    def get_mcp_bitbucket_credentials(self) -> tuple[str | None, str | None]:
        stored = self._storage.get(self._MCP_BITBUCKET_CREDENTIALS_KEY)
        if stored is None:
            return (None, None)
        return tuple(stored)

    def get_username(self) -> str | None:
        user = self._storage.get("user")
        if not user:
            return None
        return getattr(user, "identifier", None) or getattr(user, "id", None)


__all__ = ["SessionState"]
