import os
import time

# Before the (slow) mcp import, so tests can find the process right away
if "MCP_PID_FILE" in os.environ:
    with open(os.environ["MCP_PID_FILE"], "w") as f:
        f.write(str(os.getpid()))

time.sleep(float(os.environ.get("MCP_STARTUP_DELAY", "0")))

import asyncio  # noqa: E402

from mcp.server.mcpserver import MCPServer  # noqa: E402

app = MCPServer("stateful")

state = {"value": 0}


@app.tool(description="Store a value.")
def set_value(value: int) -> int:
    state["value"] = value
    return value


@app.tool(description="Get the stored value.")
def get_value() -> int:
    return state["value"]


@app.tool(description="The server's process ID.")
def get_pid() -> int:
    return os.getpid()


@app.tool(description="Sleep for some seconds.")
async def sleep(seconds: float) -> float:
    await asyncio.sleep(seconds)
    return seconds


app.run(transport="stdio")

# Mimic a server that's slow to exit once its stdin closes
time.sleep(float(os.environ.get("MCP_EXIT_DELAY", "0")))
