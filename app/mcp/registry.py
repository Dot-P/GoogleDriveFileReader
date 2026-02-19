from __future__ import annotations

import asyncio
from typing import Dict, Iterable

from agents.mcp import MCPServerStdio

from app.config import get_llama_credentials, get_slack_credentials
from app.mcp.servers import cleanup_servers, init_servers


class MCPServerRegistry:
    """Manage a shared pool of MCP server connections for the whole app."""

    def __init__(self) -> None:
        self._servers: Dict[str, MCPServerStdio] | None = None
        self._startup_lock = asyncio.Lock()
        self._ready = asyncio.Event()
        self._startup_error: BaseException | None = None
        self._enabled_keys: frozenset[str] | None = None
        self._aws_credentials: tuple[str | None, str | None] | None = None
        self._bitbucket_token: str | None = None
        self._bitbucket_email: str | None = None

    async def ensure_started(
        self,
        enabled_keys: Iterable[str] | None = None,
        aws_credentials: tuple[str | None, str | None] | None = None,
        bitbucket_token: str | None = None,
        bitbucket_email: str | None = None,
    ) -> Dict[str, MCPServerStdio]:
        """Start MCP servers for enabled keys and return the mapping."""
        requested = (
            frozenset(enabled_keys)
            if enabled_keys is not None
            else self._enabled_keys
        )
        requested_credentials = (
            aws_credentials if aws_credentials is not None else self._aws_credentials
        )
        requested_bitbucket_token = (
            bitbucket_token if bitbucket_token is not None else self._bitbucket_token
        )
        requested_bitbucket_email = (
            bitbucket_email if bitbucket_email is not None else self._bitbucket_email
        )
        if requested is None:
            return {}

        if (
            not self._ready.is_set()
            or self._enabled_keys != requested
            or self._aws_credentials != requested_credentials
            or self._bitbucket_token != requested_bitbucket_token
            or self._bitbucket_email != requested_bitbucket_email
        ):
            async with self._startup_lock:
                if (
                    not self._ready.is_set()
                    or self._enabled_keys != requested
                    or self._aws_credentials != requested_credentials
                    or self._bitbucket_token != requested_bitbucket_token
                    or self._bitbucket_email != requested_bitbucket_email
                ):
                    servers = self._servers
                    self._servers = None
                    self._startup_error = None
                    self._enabled_keys = requested
                    self._aws_credentials = requested_credentials
                    self._bitbucket_token = requested_bitbucket_token
                    self._bitbucket_email = requested_bitbucket_email
                    self._ready.clear()

                    if servers:
                        await cleanup_servers(servers.values())

                    if not requested:
                        self._servers = {}
                        self._ready.set()
                    else:
                        slack_bot = slack_team = None
                        llama_api_key = llama_project_id = None
                        llama_org_id = llama_index_name = None
                        aws_access_key_id = aws_secret_access_key = None
                        resolved_bitbucket_token = None
                        resolved_bitbucket_email = None
                        if "slack_mcp" in requested:
                            slack_bot, slack_team = get_slack_credentials()
                        if "llama_mcp" in requested:
                            (
                                llama_api_key,
                                llama_project_id,
                                llama_org_id,
                                llama_index_name,
                            ) = get_llama_credentials()
                        if "aws_cloudwatch_mcp" in requested and requested_credentials:
                            aws_access_key_id, aws_secret_access_key = requested_credentials
                        if "bitbucket_mcp" in requested:
                            resolved_bitbucket_token = requested_bitbucket_token
                            resolved_bitbucket_email = requested_bitbucket_email

                        try:
                            servers = await init_servers(
                                slack_bot,
                                slack_team,
                                llama_api_key,
                                llama_project_id,
                                llama_org_id,
                                llama_index_name,
                                aws_access_key_id,
                                aws_secret_access_key,
                                resolved_bitbucket_token,
                                resolved_bitbucket_email,
                                enabled_keys=list(requested),
                            )
                        except BaseException as exc:  # pragma: no cover - propagate startup errors
                            self._startup_error = exc
                            self._ready.set()
                            raise
                        else:
                            self._servers = servers
                            self._startup_error = None
                            self._ready.set()

        await self._ready.wait()
        if self._startup_error is not None:
            raise RuntimeError("MCP server startup failed") from self._startup_error
        # Return a shallow copy so callers cannot mutate the internal mapping
        return dict(self._servers or {})

    async def shutdown(self) -> None:
        """Stop all MCP servers when the container is shutting down."""
        async with self._startup_lock:
            servers = self._servers
            self._servers = None
            self._startup_error = None
            self._enabled_keys = None
            self._aws_credentials = None
            self._bitbucket_token = None
            self._bitbucket_email = None
            self._ready.clear()

        if servers:
            await cleanup_servers(servers.values())

    async def restart(
        self,
        enabled_keys: Iterable[str] | None = None,
        aws_credentials: tuple[str | None, str | None] | None = None,
        bitbucket_token: str | None = None,
        bitbucket_email: str | None = None,
    ) -> None:
        """Restart MCP servers for the requested keys."""
        async with self._startup_lock:
            servers = self._servers
            self._servers = None
            self._startup_error = None
            self._enabled_keys = None
            self._aws_credentials = None
            self._bitbucket_token = None
            self._bitbucket_email = None
            self._ready.clear()

            if servers:
                await cleanup_servers(servers.values())

        await self.ensure_started(
            enabled_keys,
            aws_credentials=aws_credentials,
            bitbucket_token=bitbucket_token,
            bitbucket_email=bitbucket_email,
        )


registry = MCPServerRegistry()

__all__ = ["registry", "MCPServerRegistry"]
