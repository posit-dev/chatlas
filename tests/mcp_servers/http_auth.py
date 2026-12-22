"""An MCP server that rejects requests without `Authorization: Bearer secret`."""

import os

from mcp.server.mcpserver import MCPServer
from uvicorn import Config, Server

mcp_app = MCPServer("auth")


@mcp_app.tool(description="Add two numbers.")
def add(x: int, y: int) -> int:
    return x + y


inner = mcp_app.streamable_http_app()


async def app(scope, receive, send):
    headers = dict(scope.get("headers", []))
    if scope["type"] == "http" and headers.get(b"authorization") != b"Bearer secret":
        await send({"type": "http.response.start", "status": 401, "headers": []})
        await send({"type": "http.response.body", "body": b"Unauthorized"})
        return
    await inner(scope, receive, send)


Server(Config(app, port=int(os.getenv("MCP_PORT", "8000")))).run()
