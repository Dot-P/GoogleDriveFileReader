from __future__ import annotations

from typing import Dict, Iterable, Sequence

import os
import time

from chainlit.logger import logger

from agents.mcp import MCPServerStdio

SERVER_KEYS = (
    "slack_mcp",
    "aws_core_mcp",
    "aws_cloudwatch_mcp",
    "llama_mcp",
    "db_mcp",
    "bitbucket_mcp",
)
CLIENT_SESSION_TIMEOUT_SECONDS = 60
OFFLINE_NPM_ENV = {
    "NPM_CONFIG_OFFLINE": "true",
    "NPM_CONFIG_PREFER_OFFLINE": "true",
    "NPM_CONFIG_YES": "true",
}
OFFLINE_UV_ENV = {
    "UV_OFFLINE": "1",
}


async def init_servers(
    slack_bot: str | None,
    slack_team: str | None,
    llama_api_key: str | None,
    llama_project_id: str | None,
    llama_org_id: str | None,
    llama_index_name: str | None,
    aws_access_key_id: str | None,
    aws_secret_access_key: str | None,
    bitbucket_api_token: str | None,
    bitbucket_email: str | None,
    enabled_keys: Sequence[str],
) -> Dict[str, MCPServerStdio]:
    """Create and connect MCP servers for the enabled keys."""
    enabled = set(enabled_keys)
    servers: Dict[str, MCPServerStdio] = {}

    if "slack_mcp" in enabled:
        slack_server = MCPServerStdio(
            name="slack-mcp",
            params={
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-slack"],
                "env": {
                    "SLACK_BOT_TOKEN": slack_bot,
                    "SLACK_TEAM_ID": slack_team,
                    **OFFLINE_NPM_ENV,
                },
            },
            cache_tools_list=False,
            client_session_timeout_seconds=CLIENT_SESSION_TIMEOUT_SECONDS,
        )
        servers["slack_mcp"] = slack_server

    if "aws_cloudwatch_mcp" in enabled:
        resolved_access_key_id = (
            aws_access_key_id if aws_access_key_id is not None else os.environ.get("AWS_ACCESS_KEY_ID", "")
        )
        resolved_secret_access_key = (
            aws_secret_access_key if aws_secret_access_key is not None else os.environ.get("AWS_SECRET_ACCESS_KEY", "")
        )
        aws_env = {
            "AWS_ACCESS_KEY_ID": resolved_access_key_id,
            "AWS_SECRET_ACCESS_KEY": resolved_secret_access_key,
            **OFFLINE_UV_ENV,
        }

        aws_core_server = MCPServerStdio(
            name="awslabs-core-mcp-server",
            params={
                "command": "uv",
                "args": [
                    "tool", "run",
                    "--from", "awslabs.core-mcp-server==1.0.14",
                    "--with", "fastmcp==2.13.0",
                    "awslabs.core-mcp-server",
                ],
                "env": dict(aws_env),
            },
            cache_tools_list=False,
            client_session_timeout_seconds=CLIENT_SESSION_TIMEOUT_SECONDS,
        )

        aws_cloudwatch_server = MCPServerStdio(
            name="awslabs-cloudwatch-mcp-server",
            params={
                "command": "uvx",
                "args": ["awslabs.cloudwatch-mcp-server@latest"],
                "env": dict(aws_env),
            },
            cache_tools_list=False,
            client_session_timeout_seconds=60,
        )

        servers["aws_core_mcp"] = aws_core_server
        servers["aws_cloudwatch_mcp"] = aws_cloudwatch_server

    if "llama_mcp" in enabled:
        llama_server = MCPServerStdio(
            name="llama-mcp",
            params={
                "command": "uvx",
                "args": [
                    "llamacloud-mcp@latest",
                    "--index",
                    f"{llama_index_name}:GoogleDriveの知識データベース、検索時のワードはできるだけ短く簡潔にすること",
                    "--project-id",
                    llama_project_id,
                    "--org-id",
                    llama_org_id,
                    "--api-key",
                    llama_api_key,
                ],
                "env": {
                    **OFFLINE_UV_ENV,
                },
            },
            cache_tools_list=True,
            client_session_timeout_seconds=CLIENT_SESSION_TIMEOUT_SECONDS,
        )
        servers["llama_mcp"] = llama_server

    if "db_mcp" in enabled:
        db_server = MCPServerStdio(
            name="db-mcp",
            params={
                "command": "bash",
                # "args": ["-lc", "cd /home/naoki/task/hoko_ai_agent && uv run server.py"],
                "args": ["-lc", "cd /app/hoko_ai_agent && .venv/bin/python server.py"],
                "env": {
                    "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", ""),
                    "MYSQL_URL": os.environ.get("MYSQL_URL", ""),
                },
            },
            cache_tools_list=False,
            client_session_timeout_seconds=CLIENT_SESSION_TIMEOUT_SECONDS,
        )
        servers["db_mcp"] = db_server

    if "bitbucket_mcp" in enabled:
        bitbucket_server = MCPServerStdio(
            name="bitbucket-mcp",
            params={
                "command": "npx",
                "args": ["-y", "@tugudush/bitbucket-mcp"],
                "env": {
                    "BITBUCKET_API_TOKEN": bitbucket_api_token or "",
                    "BITBUCKET_EMAIL": bitbucket_email or "",
                    "NPM_CONFIG_YES": "true",
                },
            },
            cache_tools_list=False,
            client_session_timeout_seconds=CLIENT_SESSION_TIMEOUT_SECONDS,
        )
        servers["bitbucket_mcp"] = bitbucket_server

    overall_start = time.perf_counter()
    for key, server in servers.items():
        start = time.perf_counter()
        logger.info("Connecting to %s (%s)...", key, server.name)
        await server.connect()
        elapsed = time.perf_counter() - start
        logger.info("Connected to %s in %.2f seconds.", key, elapsed)

    total_elapsed = time.perf_counter() - overall_start
    logger.info("All MCP servers connected in %.2f seconds.", total_elapsed)

    return servers


async def cleanup_servers(servers: Iterable[MCPServerStdio]) -> None:
    """Attempt to clean up all MCP servers."""
    for server in servers:
        try:
            await server.cleanup()
        except Exception as exc:
            print(f"Error cleaning up server ({server.name}): {exc}")


__all__ = ["SERVER_KEYS", "cleanup_servers", "init_servers"]
