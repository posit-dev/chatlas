"""Legacy-era (handshake-only) MCP stub server.

Speaks just enough of the 2025-11-25 protocol to exercise chatlas's legacy
fallback paths: answers `initialize`, `tools/list`, and `tools/call` with
plain JSON responses, and rejects `server/discover` with "method not found"
(which is what a pre-2026 server does). Appends the ID of each session the client
ends to `MCP_ENDED_SESSIONS_FILE`, if set.
"""

import asyncio
import itertools
import json
import os

from uvicorn import Config, Server

# Each page's tool names and next cursor, by the cursor that requests it
TOOL_PAGES = {
    "one": {None: (["echo"], None)},
    "two": {None: (["echo"], "2"), "2": (["echo2"], None)},
    "looping": {None: (["echo"], "2"), "2": (["echo2"], "2")},
    # Requesting the second page fails
    "broken": {None: (["echo"], "2")},
}[os.getenv("MCP_TOOL_PAGES", "one")]

session_ids = itertools.count(1)


async def app(scope, receive, send):
    assert scope["type"] == "http"
    body = b""
    while True:
        message = await receive()
        body += message.get("body", b"")
        if not message.get("more_body"):
            break
    request = json.loads(body or b"{}")

    async def respond(payload, status=200, headers=()):
        data = json.dumps(payload).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [(b"content-type", b"application/json"), *headers],
            }
        )
        await send({"type": "http.response.body", "body": data})

    if scope["method"] == "GET":
        # No server-initiated messages
        await respond({}, status=405)
        return
    if scope["method"] == "DELETE":
        if "MCP_ENDED_SESSIONS_FILE" in os.environ:
            session_id = dict(scope["headers"])[b"mcp-session-id"].decode()
            with open(os.environ["MCP_ENDED_SESSIONS_FILE"], "a") as f:
                f.write(f"{session_id}\n")
        await respond({})
        return

    method = request.get("method")
    if method == "initialize":
        await respond(
            {
                "jsonrpc": "2.0",
                "id": request["id"],
                "result": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "legacy_stub", "version": "0.0.0"},
                },
            },
            headers=[(b"mcp-session-id", str(next(session_ids)).encode())],
        )
    elif method == "notifications/initialized":
        await respond({}, status=202)
    elif method == "tools/list":
        cursor = (request.get("params") or {}).get("cursor")
        names, next_cursor = TOOL_PAGES[cursor]
        result = {
            "tools": [
                {
                    "name": name,
                    "description": "Echo back the input.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                    },
                }
                for name in names
            ]
        }
        if next_cursor is not None:
            result["nextCursor"] = next_cursor
        await respond({"jsonrpc": "2.0", "id": request["id"], "result": result})
    elif method == "tools/call":
        text = request["params"]["arguments"]["text"]
        await respond(
            {
                "jsonrpc": "2.0",
                "id": request["id"],
                "result": {
                    "content": [{"type": "text", "text": text}],
                    "isError": False,
                },
            }
        )
    else:
        # server/discover and anything else: pre-2026 servers don't know it
        await respond(
            {
                "jsonrpc": "2.0",
                "id": request.get("id"),
                "error": {"code": -32601, "message": "Method not found"},
            }
        )


if __name__ == "__main__":
    port = int(os.getenv("MCP_PORT", "8000"))
    asyncio.run(
        Server(Config(app, host="127.0.0.1", port=port, log_level="warning")).serve()
    )
