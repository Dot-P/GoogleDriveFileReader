from __future__ import annotations

from app.mcp.servers import SERVER_KEYS

GUID_EXCLUDED_MCP_KEYS = {"aws_core_mcp"}
GUID_ALLOWED_MCP_KEYS = tuple(
    [key for key in SERVER_KEYS if key not in GUID_EXCLUDED_MCP_KEYS]
    + ["chat_memory_mcp"]
)
MCP_SETTINGS_ALLOWED_MCP_KEYS = tuple(
    ["google_drive_mcp", *GUID_ALLOWED_MCP_KEYS]
)

__all__ = ["GUID_ALLOWED_MCP_KEYS", "GUID_EXCLUDED_MCP_KEYS", "MCP_SETTINGS_ALLOWED_MCP_KEYS"]
