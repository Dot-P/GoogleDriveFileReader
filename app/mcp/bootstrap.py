from __future__ import annotations

from chainlit.logger import logger
from chainlit.server import app

from app.mcp.registry import registry


@app.on_event("startup")
async def _start_mcp_servers() -> None:
    try:
        await registry.ensure_started()
    except Exception:
        logger.exception("Failed to start MCP servers during app startup")
        raise


@app.on_event("shutdown")
async def _stop_mcp_servers() -> None:
    await registry.shutdown()
