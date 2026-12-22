import asyncio
import contextlib
import copy
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import httpx2
import pytest
from chatlas import ChatOpenAI
from chatlas._content import ContentToolRequest
from chatlas._mcp_manager import MCPSessionManager, STDIOSessionInfo
from chatlas._tools import Tool

try:
    import mcp  # noqa: F401
except ImportError:
    pytest.skip("MCP package not available", allow_module_level=True)

# Directory where MCP server implementations are located
MCP_SERVER_DIR = Path(__file__).parent / "mcp_servers"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def sync_http_mcp_server(server_file: str):
    """Synchronous variant of http_mcp_server for testing the sync API."""
    full_path = str(MCP_SERVER_DIR / server_file)
    port = _free_port()
    url = f"http://localhost:{port}/mcp"

    process = subprocess.Popen(
        args=[sys.executable, full_path],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        env={**os.environ, "MCP_PORT": str(port)},
    )

    try:
        timeout = 10  # seconds
        start_time = time.time()
        while True:
            if process.poll() is not None:
                raise RuntimeError(
                    f"MCP server exited early with code {process.returncode}"
                )
            try:
                urllib.request.urlopen(url, timeout=1)
                break
            except urllib.error.HTTPError as err:
                # Any HTTP response (even 404) means the server is up
                err.close()
                break
            # OSError: vcrpy's patched http.client lets connection errors
            # escape urllib's URLError wrapping
            except (urllib.error.URLError, OSError):
                pass
            if time.time() - start_time > timeout:
                raise TimeoutError("Failed to connect to MCP server")
            time.sleep(0.1)
        yield url
    finally:
        process.kill()
        process.wait()


@asynccontextmanager
async def http_mcp_server(server_file: str):
    """Run an MCP server on its own free port and yield its URL.

    A shared fixed port let a test reach a server that was still shutting down
    (or one started elsewhere), so each server gets a fresh port.
    """
    full_path = str(MCP_SERVER_DIR / server_file)
    port = _free_port()
    url = f"http://localhost:{port}/mcp"

    # MCP server implementations listen on MCP_PORT. Their output is discarded
    # so a chatty server can't block on a full pipe.
    process = subprocess.Popen(
        args=[sys.executable, full_path],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        env={**os.environ, "MCP_PORT": str(port)},
    )

    try:
        async with httpx.AsyncClient() as client:
            timeout = 10  # seconds
            start_time = asyncio.get_event_loop().time()
            while True:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"MCP server exited early with code {process.returncode}"
                    )
                try:
                    # Any response from the MCP endpoint itself (not a 404 from
                    # some other server) means the app is serving.
                    resp = await client.get(url)
                    if resp.status_code != 404:
                        break
                except httpx.TransportError:
                    pass
                if asyncio.get_event_loop().time() - start_time > timeout:
                    raise TimeoutError("Failed to connect to MCP server")
                await asyncio.sleep(0.1)

        yield url
    finally:
        process.kill()
        process.wait()


STATEFUL = [str(MCP_SERVER_DIR / "stdio_stateful.py")]


def wait_for_exit(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def thread_names() -> list[str]:
    return [t.name for t in threading.enumerate()]


@pytest.mark.asyncio
async def test_register_http_mcp_server():
    chat = ChatOpenAI()

    async with http_mcp_server("http_add.py") as url:
        await chat.register_mcp_tools_http_stream_async(
            url=url,
        )

        # Name derived from server info (the server name is "test")
        assert "test" in chat._mcp_manager._mcp_sessions
        assert len(chat._tools) == 1
        tool = chat._tools["add"]
        assert tool.name == "add"
        func = tool.schema["function"]
        assert func["name"] == "add"
        assert func.get("description") == "Add two numbers."
        assert func.get("parameters") == {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "x": {"type": "integer"},
                "y": {"type": "integer"},
            },
            "required": ["x", "y"],
        }

        await chat.unregister_mcp_tools_async()


@pytest.mark.asyncio
async def test_register_stdio_mcp_server():
    chat = ChatOpenAI()

    await chat.register_mcp_tools_stdio_async(
        command=sys.executable,
        args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
        exclude_tools=["subtract"],
    )

    # Name derived from server info (the server name is "test")
    assert "test" in chat._mcp_manager._mcp_sessions
    assert len(chat._tools) == 1
    tool = chat._tools["multiply"]
    assert tool.name == "multiply"
    func = tool.schema["function"]
    assert func["name"] == "multiply"
    assert func.get("description") == "Multiply two numbers."
    assert func.get("parameters") == {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "a": {"type": "integer"},
            "b": {"type": "integer"},
        },
        "required": ["a", "b"],
    }

    await chat.unregister_mcp_tools_async()


@pytest.mark.asyncio
async def test_mcp_negotiates_modern_protocol_http():
    chat = ChatOpenAI()

    async with http_mcp_server("http_add.py") as url:
        await chat.register_mcp_tools_http_stream_async(url=url)

        info = chat._mcp_manager._mcp_sessions["test"]
        assert info.protocol_version == "2026-07-28"

        tool = chat._tools["add"]
        assert isinstance(tool, Tool)
        res = await tool.func.call_async(x=1, y=2)
        # FastMCP wraps scalar returns as structuredContent={"result": ...},
        # which becomes the tool result's value.
        assert res.value == {"result": 3}

        await chat.unregister_mcp_tools_async()


@pytest.mark.asyncio
async def test_mcp_negotiates_modern_protocol_stdio():
    chat = ChatOpenAI()

    await chat.register_mcp_tools_stdio_async(
        command=sys.executable,
        args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
    )

    info = chat._mcp_manager._mcp_sessions["test"]
    assert info.session is not None
    assert info.session.protocol_version == "2026-07-28"

    tool = chat._tools["multiply"]
    assert isinstance(tool, Tool)
    res = await tool.func.call_async(a=2, b=3)
    assert res.value == {"result": 6}

    await chat.unregister_mcp_tools_async()


@pytest.mark.asyncio
async def test_register_multiple_mcp_servers():
    chat = ChatOpenAI()

    await chat.register_mcp_tools_stdio_async(
        name="stdio_test",
        command=sys.executable,
        args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
        include_tools=["subtract"],
    )

    async with http_mcp_server("http_add.py") as url:
        await chat.register_mcp_tools_http_stream_async(
            name="sse_test",
            url=url,
        )

        expected_tools = {
            "add": Tool(
                func=lambda x: x,
                name="add",
                description="Add two numbers.",
                parameters={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                    },
                    "required": ["x", "y"],
                },
            ),
            "subtract": Tool(
                func=lambda x: x,
                name="subtract",
                description="Subtract two numbers.",
                parameters={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "y": {"type": "integer"},
                        "z": {"type": "integer"},
                    },
                    "required": ["y", "z"],
                },
            ),
        }

        assert len(chat._tools) == len(expected_tools)
        for tool_name, expected_tool in expected_tools.items():
            tool = chat._tools[tool_name]
            assert tool.name == expected_tool.name
            func = tool.schema["function"]
            assert func["name"] == expected_tool.schema["function"]["name"]
            assert func.get("description") == expected_tool.schema["function"].get(
                "description", "N/A"
            )
            assert func.get("parameters") == expected_tool.schema["function"].get(
                "parameters", "N/A"
            )

        await chat.unregister_mcp_tools_async()


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_call_http_mcp_tool():
    chat = ChatOpenAI(
        model="gpt-5.4", system_prompt="Be very terse, not even punctuation."
    )

    async with http_mcp_server("http_current_date.py") as url:
        await chat.register_mcp_tools_http_stream_async(
            name="test",
            url=url,
        )

        response = await chat.chat_async(
            "What's the current date in YYYY-MM-DD format?", stream=True
        )
        assert "2024-01-01" in await response.get_content()

        await chat.unregister_mcp_tools_async()


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_call_stdio_mcp_tool():
    chat = ChatOpenAI(
        model="gpt-5.4", system_prompt="Be very terse, not even punctuation."
    )

    await chat.register_mcp_tools_stdio_async(
        name="stdio_test",
        command=sys.executable,
        args=[str(MCP_SERVER_DIR / "stdio_current_date.py")],
    )

    response = await chat.chat_async(
        "What's the current date in YYYY-MM-DD format?", stream=True
    )

    assert "2024-01-01" in await response.get_content()

    await chat.unregister_mcp_tools_async()


class TestMCPErrorHandling:
    """Test error handling for MCP functionality."""

    @pytest.mark.asyncio
    async def test_register_duplicate_session_name_error(self):
        """Test that registering with duplicate session name raises error."""
        chat = ChatOpenAI()

        await chat.register_mcp_tools_stdio_async(
            name="test",
            command=sys.executable,
            args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
        )

        with pytest.raises(ValueError, match="Already connected"):
            await chat.register_mcp_tools_stdio_async(
                name="test",  # Same name
                command=sys.executable,
                args=[str(MCP_SERVER_DIR / "stdio_current_date.py")],
            )

        await chat.unregister_mcp_tools_async()

    @pytest.mark.asyncio
    async def test_register_invalid_command_error(self):
        """Test error handling for invalid MCP server command."""
        chat = ChatOpenAI()

        with pytest.raises(RuntimeError, match="Failed to register tools"):
            await chat.register_mcp_tools_stdio_async(
                command="nonexistent_command",
                args=["invalid", "args"],
            )

    @pytest.mark.asyncio
    async def test_register_both_include_exclude_error(self):
        """Test error when both include_tools and exclude_tools are specified."""
        chat = ChatOpenAI()

        with pytest.raises(ValueError, match="both `include_tools` and"):
            await chat.register_mcp_tools_async(
                command="never-started",
                include_tools=["subtract"],
                exclude_tools=["multiply"],
            )

    @pytest.mark.parametrize("server", [{"command": "x"}, {"url": "http://x"}])
    def test_mcp_not_installed(self, monkeypatch, server):
        monkeypatch.setitem(sys.modules, "mcp", None)
        with pytest.raises(ImportError, match=r"pip install 'chatlas\[mcp\]'"):
            ChatOpenAI().register_mcp_tools(**server)

    @pytest.mark.asyncio
    async def test_register_overlapping_tool_names_error(self):
        """Test error when MCP tools overlap with existing tool names."""
        chat = ChatOpenAI()

        # Register a regular tool first
        def add(x: int, y: int) -> int:
            return x + y

        chat.register_tool(add)

        # Try to register MCP server with overlapping tool name
        async with http_mcp_server("http_add.py") as url:
            with pytest.raises(
                ValueError, match="following tools are already registered: {'add'}"
            ):
                await chat.register_mcp_tools_http_stream_async(
                    url=url,
                )

    @pytest.mark.asyncio
    async def test_register_overlapping_tools_with_namespace(self):
        """Test that namespace prevents tool name collisions."""
        chat = ChatOpenAI()

        # Register a regular tool first
        def add(x: int, y: int) -> int:
            return x + y

        chat.register_tool(add)

        # Register MCP server with namespace - should work
        async with http_mcp_server("http_add.py") as url:
            await chat.register_mcp_tools_http_stream_async(url=url, namespace="mcp")

            # Should have both tools with different names
            tools = chat.get_tools()
            tool_names = {tool.name for tool in tools}
            assert tool_names == {"add", "mcp_add"}

            # The namespaced tool should still call the server's own tool name
            res = await chat._tools["mcp_add"].func.call_async(x=1, y=2)
            assert res.value == {"result": 3}

            await chat.unregister_mcp_tools_async()

    @pytest.mark.asyncio
    async def test_invalid_url_error(self):
        """Test error handling for invalid MCP server URL."""
        chat = ChatOpenAI()

        with pytest.raises(RuntimeError, match="Failed to register tools"):
            await chat.register_mcp_tools_http_stream_async(
                url="http://localhost:99999/invalid",
            )


class TestMCPCleanup:
    """Test MCP cleanup functionality."""

    @pytest.mark.asyncio
    async def test_cleanup_specific_session(self):
        """Test cleaning up a specific MCP session."""
        chat = ChatOpenAI()

        # Register two sessions
        await chat.register_mcp_tools_stdio_async(
            name="session1",
            command=sys.executable,
            args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
            include_tools=["subtract"],
        )

        await chat.register_mcp_tools_stdio_async(
            name="session2",
            command=sys.executable,
            args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
            include_tools=["multiply"],
        )

        assert len(chat._mcp_manager._mcp_sessions) == 2
        assert len(chat.get_tools()) == 2

        # Clean up only session1
        await chat.unregister_mcp_tools_async("session1")

        assert len(chat._mcp_manager._mcp_sessions) == 1
        assert "session1" not in chat._mcp_manager._mcp_sessions
        assert "session2" in chat._mcp_manager._mcp_sessions

        # Only multiply tool should remain
        tools = chat.get_tools()
        assert len(tools) == 1
        assert tools[0].name == "multiply"

        await chat.unregister_mcp_tools_async("session2")

    @pytest.mark.asyncio
    async def test_cleanup_all_sessions(self):
        """Test cleaning up all MCP sessions."""
        chat = ChatOpenAI()

        # Register two sessions
        await chat.register_mcp_tools_stdio_async(
            name="session1",
            command=sys.executable,
            args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
            include_tools=["subtract"],
        )

        await chat.register_mcp_tools_stdio_async(
            name="session2",
            command=sys.executable,
            args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
            include_tools=["multiply"],
        )

        assert len(chat._mcp_manager._mcp_sessions) == 2
        assert len(chat.get_tools()) == 2

        # Clean up all sessions
        await chat.unregister_mcp_tools_async()

        assert len(chat._mcp_manager._mcp_sessions) == 0
        assert len(chat.get_tools()) == 0
        assert len(chat._mcp_manager._mcp_sessions) == 0

    @pytest.mark.asyncio
    async def test_cleanup_nonexistent_session_warning(self):
        """Test warning when cleaning up non-existent session."""
        chat = ChatOpenAI()

        with pytest.warns(
            UserWarning, match="Cannot close MCP session named 'nonexistent'"
        ):
            await chat.unregister_mcp_tools_async("nonexistent")

    # TODO: maybe support this?
    # @pytest.mark.asyncio
    # async def test_cleanup_callback_returned_by_register(self):
    #    """Test that cleanup callback returned by register methods works."""
    #    chat = ChatOpenAI()
    #
    #    cleanup = await chat.register_mcp_tools_stdio_async(
    #        name="test",
    #        command=sys.executable,
    #        args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
    #    )
    #
    #    assert len(chat._mcp_sessions) == 1
    #    assert len(chat.get_tools()) == 2
    #
    #    await cleanup()
    #
    #    assert len(chat._mcp_sessions) == 0
    #    assert len(chat.get_tools()) == 0


class TestMCPToolFiltering:
    """Test MCP tool filtering with include_tools and exclude_tools."""

    @pytest.mark.asyncio
    async def test_include_tools_filter(self):
        """Test including only specific tools."""
        chat = ChatOpenAI()

        await chat.register_mcp_tools_stdio_async(
            command=sys.executable,
            args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
            include_tools=["subtract"],
        )

        tools = chat.get_tools()
        assert len(tools) == 1
        assert tools[0].name == "subtract"

        await chat.unregister_mcp_tools_async()

    @pytest.mark.asyncio
    async def test_exclude_tools_filter(self):
        """Test excluding specific tools."""
        chat = ChatOpenAI()

        await chat.register_mcp_tools_stdio_async(
            command=sys.executable,
            args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
            exclude_tools=["subtract"],
        )

        tools = chat.get_tools()
        assert len(tools) == 1
        assert tools[0].name == "multiply"

        await chat.unregister_mcp_tools_async()

    @pytest.mark.asyncio
    async def test_include_nonexistent_tool(self):
        """Test including a tool that doesn't exist."""
        chat = ChatOpenAI()

        with pytest.warns(UserWarning, match="did not match"):
            await chat.register_mcp_tools_stdio_async(
                command=sys.executable,
                args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
                include_tools=["nonexistent"],
            )

        # Should result in no tools being registered
        tools = chat.get_tools()
        assert len(tools) == 0

        await chat.unregister_mcp_tools_async()

    @pytest.mark.asyncio
    async def test_exclude_all_tools(self):
        """Test excluding all available tools."""
        chat = ChatOpenAI()

        await chat.register_mcp_tools_stdio_async(
            command=sys.executable,
            args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
            exclude_tools=["subtract", "multiply"],
        )

        # Should result in no tools being registered
        tools = chat.get_tools()
        assert len(tools) == 0

        await chat.unregister_mcp_tools_async()


class TestMCPTransportKwargs:
    """Test MCP transport keyword arguments."""

    @pytest.mark.asyncio
    async def test_stdio_transport_kwargs(self):
        """Test passing transport_kwargs to stdio client."""
        chat = ChatOpenAI()

        # Test with env override (should still work)
        await chat.register_mcp_tools_stdio_async(
            command=sys.executable,
            args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
            transport_kwargs={"env": {"TEST_VAR": "test_value"}},
        )

        # Should successfully register tools
        tools = chat.get_tools()
        assert len(tools) == 2

        await chat.unregister_mcp_tools_async()

    @pytest.mark.asyncio
    async def test_http_transport_kwargs(self):
        """A client object can't be used, since it belongs to one event loop."""
        chat = ChatOpenAI()
        async with httpx2.AsyncClient() as client:
            with pytest.raises(ValueError, match="http_client="):
                await chat.register_mcp_tools_http_stream_async(
                    url="http://localhost:1/mcp",
                    transport_kwargs={"http_client": client},
                )
        assert not chat._mcp_manager.has_registrations


class TestStatelessRegistration:
    """Manager-level tests for stateless (per-call) MCP registrations."""

    @pytest.mark.asyncio
    async def test_stateless_http_registration(self):
        from chatlas._mcp_manager import HTTPSessionInfo, MCPSessionManager

        manager = MCPSessionManager()
        async with http_mcp_server("http_add.py") as url:
            info = HTTPSessionInfo(name="", url=url)
            await manager.register_stateless_tools(info)

            assert info.name == "test"
            assert info.protocol_version == "2026-07-28"
            assert info.discover_result is not None
            assert not manager.has_open_sessions
            assert manager.has_registrations

            res = await info.tools["add"].func.call_async(x=1, y=2)
            assert res.value == {"result": 3}

            closed = await manager.close_sessions_async()
            assert [s.name for s in closed] == ["test"]
            assert not manager.has_registrations

    @pytest.mark.asyncio
    async def test_persistent_sessions_still_work(self):
        from chatlas._mcp_manager import HTTPSessionInfo, MCPSessionManager

        manager = MCPSessionManager()
        async with http_mcp_server("http_add.py") as url:
            info = await manager.register_held_tools_async(
                HTTPSessionInfo(name="", url=url)
            )
            assert manager.has_open_sessions
            res = await info.tools["add"].func.call_async(x=2, y=2)
            assert res.value == {"result": 4}
            await manager.close_sessions_async()

    @pytest.mark.asyncio
    async def test_stateless_registration_legacy_server_raises(self):
        from chatlas._mcp_manager import (
            HTTPSessionInfo,
            LegacyMCPServerError,
            MCPSessionManager,
        )

        manager = MCPSessionManager()
        async with http_mcp_server("http_legacy_stub.py") as url:
            info = HTTPSessionInfo(name="", url=url)
            with pytest.raises(LegacyMCPServerError, match="persistent session"):
                await manager.register_stateless_tools(info)
            assert not manager.has_registrations

    @pytest.mark.asyncio
    async def test_stateless_registration_cancellation_propagates(self):
        # Stateless registration runs inline in the caller's task, so
        # cancelling it (e.g. via asyncio.wait_for) must surface as
        # CancelledError/TimeoutError, not a wrapped RuntimeError
        from chatlas._mcp_manager import HTTPSessionInfo, MCPSessionManager

        manager = MCPSessionManager()
        info = HTTPSessionInfo(name="x", url="http://localhost:1/mcp")

        started = asyncio.Event()

        async def hang(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()  # hang until cancelled

        info.register_stateless = hang  # type: ignore[method-assign]

        task = asyncio.create_task(manager.register_stateless_tools(info))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not manager.has_registrations


class TestRegisterMCPToolsAsync:
    @pytest.mark.asyncio
    async def test_http_stateless(self):
        chat = ChatOpenAI()
        async with http_mcp_server("http_add.py") as url:
            await chat.register_mcp_tools_async(url=url)

            assert not chat._mcp_manager.has_open_sessions
            assert chat._mcp_manager.has_registrations
            info = chat._mcp_manager._mcp_sessions["test"]
            assert info.protocol_version == "2026-07-28"

            res = await chat._tools["add"].func.call_async(x=1, y=2)
            assert res.value == {"result": 3}

            await chat.unregister_mcp_tools_async()
            assert "add" not in chat._tools
            assert not chat._mcp_manager.has_registrations

    @pytest.mark.asyncio
    async def test_headers(self):
        chat = ChatOpenAI()
        async with http_mcp_server("http_auth.py") as url:
            await chat.register_mcp_tools_async(
                url=url, headers={"Authorization": "Bearer secret"}
            )
            res = await chat._tools["add"].func.call_async(x=1, y=2)
            assert res.value == {"result": 3}

    @pytest.mark.asyncio
    async def test_headers_persistent_session(self):
        # The path that servers on older MCP revisions fall back to
        from chatlas._mcp_manager import HTTPSessionInfo, MCPSessionManager

        manager = MCPSessionManager()
        async with http_mcp_server("http_auth.py") as url:
            info = await manager.register_held_tools_async(
                HTTPSessionInfo(
                    name="", url=url, headers={"Authorization": "Bearer secret"}
                )
            )
            res = await info.tools["add"].func.call_async(x=1, y=2)
            assert res.value == {"result": 3}
            await manager.close_sessions_async()

    @pytest.mark.asyncio
    async def test_close_async_keeps_stateless_registrations(self):
        # Nothing is held open for them, and their tools stay registered, so
        # unregister_mcp_tools_async() must still be able to remove them afterwards
        chat = ChatOpenAI()
        async with http_mcp_server("http_add.py") as url:
            await chat.register_mcp_tools_async(url=url)
            await chat.close_async()

            res = await chat._tools["add"].func.call_async(x=1, y=2)
            assert res.value == {"result": 3}

            await chat.unregister_mcp_tools_async()
            assert "add" not in chat._tools

    @pytest.mark.asyncio
    async def test_http_legacy_falls_back_to_persistent(self):
        chat = ChatOpenAI()
        async with http_mcp_server("http_legacy_stub.py") as url:
            await chat.register_mcp_tools_async(url=url)

            assert chat._mcp_manager.has_open_sessions
            info = chat._mcp_manager._mcp_sessions["legacy_stub"]
            assert info.session.protocol_version == "2025-11-25"

            res = await chat._tools["echo"].func.call_async(text="hi")
            assert res.value == "hi"
            await chat.unregister_mcp_tools_async()

    @pytest.mark.asyncio
    async def test_stdio_persistent_by_default(self):
        chat = ChatOpenAI()
        await chat.register_mcp_tools_async(
            command=sys.executable,
            args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
        )
        assert chat._mcp_manager.has_open_sessions
        res = await chat._tools["multiply"].func.call_async(a=2, b=3)
        assert res.value == {"result": 6}
        await chat.unregister_mcp_tools_async()

    @pytest.mark.asyncio
    async def test_namespace_and_include(self):
        chat = ChatOpenAI()
        await chat.register_mcp_tools_async(
            command=sys.executable,
            args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
            namespace="ns",
            include_tools=["multiply"],
        )
        assert set(chat._tools) == {"ns_multiply"}
        res = await chat._tools["ns_multiply"].func.call_async(a=2, b=3)
        assert res.value == {"result": 6}
        await chat.unregister_mcp_tools_async()

    @pytest.mark.asyncio
    async def test_overlapping_tools_rolls_back(self):
        chat = ChatOpenAI()

        def add(x: int, y: int) -> int:
            return x + y

        chat.register_tool(add)
        async with http_mcp_server("http_add.py") as url:
            with pytest.raises(ValueError, match="already registered"):
                await chat.register_mcp_tools_async(url=url)
            assert not chat._mcp_manager.has_registrations

    @pytest.mark.asyncio
    async def test_url_and_command_mutually_exclusive(self):
        chat = ChatOpenAI()
        with pytest.raises(ValueError, match="Exactly one"):
            await chat.register_mcp_tools_async()


class TestRegisterMCPToolsSync:
    def test_http_stateless(self):
        chat = ChatOpenAI()
        with sync_http_mcp_server("http_add.py") as url:
            chat.register_mcp_tools(url=url)

            assert not chat._mcp_manager.has_open_sessions
            assert chat._mcp_manager.has_registrations

            tool = chat._tools["add"]
            assert not tool._is_async
            res = tool.func(x=1, y=2)
            assert res.value == {"result": 3}

    @pytest.mark.skipif(sys.version_info < (3, 11), reason="needs mcp 2.4")
    def test_tool_calls_do_not_relist_tools(self, monkeypatch):
        with ChatOpenAI() as chat, sync_http_mcp_server("http_add.py") as url:
            chat.register_mcp_tools(url=url)
            list_tools = AsyncMock(side_effect=AssertionError("listed tools again"))
            monkeypatch.setattr("mcp.ClientSession.list_tools", list_tools)
            tool = chat._tools["add"]
            assert isinstance(tool, Tool)
            assert tool.func(x=1, y=2).value == {"result": 3}

    def test_unreachable_server_error_names_the_url(self):
        url = f"http://localhost:{_free_port()}/mcp"
        with pytest.raises(RuntimeError, match=f"at URL '{url}'") as excinfo:
            ChatOpenAI().register_mcp_tools(url=url)
        # The cause is the connection error itself, not an exception group
        assert not hasattr(excinfo.value.__cause__, "exceptions")

    def test_tool_call_to_stopped_server_raises_the_connection_error(self):
        chat = ChatOpenAI()
        with sync_http_mcp_server("http_add.py") as url:
            chat.register_mcp_tools(url=url)
        with pytest.raises(Exception) as excinfo:
            chat._tools["add"].func(x=1, y=2)
        assert not hasattr(excinfo.value, "exceptions")
        assert "connect" in str(excinfo.value).lower()

    def test_legacy_server_falls_back_to_held_session(self):
        with ChatOpenAI() as chat, sync_http_mcp_server("http_legacy_stub.py") as url:
            chat.register_mcp_tools(url=url)
            assert chat._mcp_manager.has_open_sessions
            res = chat._tools["echo"].func(text="hi")
            assert res.value == "hi"

    @pytest.mark.asyncio
    async def test_registration_in_running_loop(self):
        # e.g. from a Jupyter notebook cell, which runs inside an event loop
        with ChatOpenAI() as chat:
            chat.register_mcp_tools(
                command=sys.executable,
                args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
            )
            res = chat._tools["multiply"].func(a=2, b=3)
            assert res.value == {"result": 6}

    @pytest.mark.asyncio
    async def test_tools_work_in_async_chat(self):
        async with ChatOpenAI() as chat:
            chat.register_mcp_tools(
                command=sys.executable,
                args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
            )
            request = ContentToolRequest(
                id="1", name="multiply", arguments={"a": 2, "b": 3}
            )
            results = [r async for r in chat._invoke_tool_async(request)]
            assert [(r.value, r.error) for r in results] == [({"result": 6}, None)]

    def test_url_and_command_mutually_exclusive(self):
        chat = ChatOpenAI()
        with pytest.raises(ValueError, match="Exactly one"):
            chat.register_mcp_tools()

    def test_headers(self):
        chat = ChatOpenAI()
        with sync_http_mcp_server("http_auth.py") as url:
            with pytest.raises(RuntimeError, match="Failed to register"):
                chat.register_mcp_tools(url=url)

            chat.register_mcp_tools(url=url, headers={"Authorization": "Bearer secret"})
            res = chat._tools["add"].func(x=1, y=2)
            assert res.value == {"result": 3}

    def test_headers_conflicts(self):
        chat = ChatOpenAI()
        # The overloads already reject this; check the runtime error too
        with pytest.raises(ValueError, match="`headers`"):
            chat.register_mcp_tools(  # type: ignore[call-overload]
                command=sys.executable, args=[], headers={"a": "b"}
            )


class TestToolPages:
    # "looping": a misbehaving server that repeats a cursor
    @pytest.mark.parametrize("pages", ["two", "looping"])
    def test_registers_tools_from_every_page(self, pages, monkeypatch):
        monkeypatch.setenv("MCP_TOOL_PAGES", pages)
        with ChatOpenAI() as chat, sync_http_mcp_server("http_legacy_stub.py") as url:
            chat.register_mcp_tools(url=url)
            assert set(chat._tools) == {"echo", "echo2"}

    def test_stops_once_every_included_tool_is_found(self, monkeypatch):
        monkeypatch.setenv("MCP_TOOL_PAGES", "broken")
        with ChatOpenAI() as chat, sync_http_mcp_server("http_legacy_stub.py") as url:
            chat.register_mcp_tools(url=url, include_tools=["echo"])
            assert set(chat._tools) == {"echo"}

    def test_included_tool_on_a_later_page(self, monkeypatch):
        monkeypatch.setenv("MCP_TOOL_PAGES", "two")
        with ChatOpenAI() as chat, sync_http_mcp_server("http_legacy_stub.py") as url:
            chat.register_mcp_tools(url=url, include_tools=["echo2"])
            assert set(chat._tools) == {"echo2"}


class TestStdioArguments:
    def test_env_reaches_the_server(self, tmp_path):
        pid_file = tmp_path / "pid"
        with ChatOpenAI() as chat:
            chat.register_mcp_tools(
                command=sys.executable,
                args=STATEFUL,
                env={"MCP_PID_FILE": str(pid_file)},
            )
            pid = chat._tools["get_pid"].func().value["result"]
            assert int(pid_file.read_text()) == pid

    @pytest.mark.asyncio
    async def test_env_reaches_the_server_async(self, tmp_path):
        pid_file = tmp_path / "pid"
        async with ChatOpenAI() as chat:
            await chat.register_mcp_tools_async(
                command=sys.executable,
                args=STATEFUL,
                env={"MCP_PID_FILE": str(pid_file)},
            )
            assert pid_file.exists()

    def test_cwd(self, tmp_path):
        # The relative pid file path resolves against the server's directory
        with ChatOpenAI() as chat:
            chat.register_mcp_tools(
                command=sys.executable,
                args=STATEFUL,
                env={"MCP_PID_FILE": "pid"},
                cwd=tmp_path,
            )
            assert (tmp_path / "pid").exists()

    @pytest.mark.asyncio
    async def test_cwd_async(self, tmp_path):
        async with ChatOpenAI() as chat:
            await chat.register_mcp_tools_async(
                command=sys.executable,
                args=STATEFUL,
                env={"MCP_PID_FILE": "pid"},
                cwd=str(tmp_path),
            )
            assert (tmp_path / "pid").exists()

    def test_args_are_optional(self, tmp_path):
        script = tmp_path / "server"
        server = MCP_SERVER_DIR / "stdio_subtract_multiply.py"
        script.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{server}"\n')
        script.chmod(0o755)
        with ChatOpenAI() as chat:
            chat.register_mcp_tools(command=str(script))
            assert "multiply" in chat._tools

    def test_conflicts(self):
        chat = ChatOpenAI()
        with pytest.raises(ValueError, match="`env`"):
            chat.register_mcp_tools(  # type: ignore[call-overload]
                url="http://localhost:1/mcp", env={"A": "1"}
            )
        with pytest.raises(ValueError, match="`cwd`"):
            chat.register_mcp_tools(  # type: ignore[call-overload]
                url="http://localhost:1/mcp", cwd="."
            )


class TestUnregister:
    def test_stops_server_and_keeps_provider_open(self, monkeypatch):
        chat = ChatOpenAI()
        closed = []
        monkeypatch.setattr(chat.provider, "close", lambda: closed.append(True))
        chat.register_mcp_tools(command=sys.executable, args=STATEFUL)
        pid = chat._tools["get_pid"].func().value["result"]

        chat.unregister_mcp_tools()

        assert wait_for_exit(pid)
        assert not chat._tools
        assert not chat._mcp_manager.has_registrations
        assert not closed

    @pytest.mark.parametrize("server", ["http_auth.py", "http_legacy_stub.py"])
    def test_http_servers(self, server):
        chat = ChatOpenAI()
        with sync_http_mcp_server(server) as url:
            chat.register_mcp_tools(url=url, headers={"Authorization": "Bearer secret"})
            assert chat._tools
            chat.unregister_mcp_tools()
        assert not chat._tools
        assert not chat._mcp_manager.has_registrations

    def test_by_name_leaves_other_tools(self):
        def mine() -> int:
            return 1

        with ChatOpenAI() as chat:
            chat.register_tool(mine)
            for name in ["a", "b"]:
                chat.register_mcp_tools(
                    command=sys.executable,
                    args=STATEFUL,
                    name=name,
                    namespace=name,
                    include_tools=["get_pid"],
                )
            chat.unregister_mcp_tools("a")
            assert set(chat._tools) == {"mine", "b_get_pid"}
            assert chat._mcp_manager.open_session_names == ["b"]

    def test_unknown_name_warns(self):
        with pytest.warns(UserWarning, match="nonexistent"):
            ChatOpenAI().unregister_mcp_tools("nonexistent")

    def test_can_replace_a_crashed_server(self):
        with ChatOpenAI() as chat:
            chat.register_mcp_tools(command=sys.executable, args=STATEFUL)
            pid = chat._tools["get_pid"].func().value["result"]
            os.kill(pid, signal.SIGKILL)
            with pytest.raises(RuntimeError, match="Lost connection"):
                chat._tools["get_pid"].func()

            chat.unregister_mcp_tools()
            chat.register_mcp_tools(command=sys.executable, args=STATEFUL)
            assert chat._tools["get_pid"].func().value["result"] != pid

    @pytest.mark.asyncio
    async def test_cancelling_still_removes_the_tools(self):
        chat = ChatOpenAI()
        # A server that's slow to exit, so cancellation lands while it's stopping
        await chat.register_mcp_tools_async(
            command=sys.executable, args=STATEFUL, env={"MCP_EXIT_DELAY": "10"}
        )
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(chat.unregister_mcp_tools_async(), 0.2)
        assert not chat._tools
        assert not chat._mcp_manager.has_registrations

    @pytest.mark.asyncio
    async def test_cancelling_still_stops_the_server_when_threads_are_busy(self):
        chat = ChatOpenAI()
        await chat.register_mcp_tools_async(command=sys.executable, args=STATEFUL)
        pid = (await chat._tools["get_pid"].func.call_async()).value["result"]

        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        busy = asyncio.create_task(asyncio.to_thread(time.sleep, 0.5))
        await asyncio.sleep(0.1)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(chat.unregister_mcp_tools_async(), 0.1)
        await busy

        assert await asyncio.to_thread(wait_for_exit, pid)

    def test_duplicate_server_error_suggests_name(self):
        with ChatOpenAI() as chat:
            chat.register_mcp_tools(
                command=sys.executable, args=STATEFUL, namespace="one"
            )
            with pytest.raises(ValueError, match="`name=`"):
                chat.register_mcp_tools(
                    command=sys.executable, args=STATEFUL, namespace="two"
                )
            chat.register_mcp_tools(
                command=sys.executable, args=STATEFUL, namespace="two", name="two"
            )
            assert "two_get_pid" in chat._tools


class HTTPClients:
    """An `http_client` function that remembers the clients it made."""

    def __init__(self, token: str = "secret"):
        self.token = token
        self.made: list[httpx2.AsyncClient] = []

    def __call__(self) -> httpx2.AsyncClient:
        client = httpx2.AsyncClient(headers={"Authorization": f"Bearer {self.token}"})
        self.made.append(client)
        return client


class TestHTTPClient:
    def test_sync_modern_server(self):
        chat = ChatOpenAI()
        clients = HTTPClients()
        with sync_http_mcp_server("http_auth.py") as url:
            chat.register_mcp_tools(url=url, http_client=clients)
            n_register = len(clients.made)
            for _ in range(2):
                res = chat._tools["add"].func(x=1, y=2)
                assert res.value == {"result": 3}
        assert len(clients.made) == n_register + 2
        assert all(client.is_closed for client in clients.made)

    @pytest.mark.asyncio
    async def test_async_modern_server(self):
        chat = ChatOpenAI()
        clients = HTTPClients()
        async with http_mcp_server("http_auth.py") as url:
            await chat.register_mcp_tools_async(url=url, http_client=clients)
            res = await chat._tools["add"].func.call_async(x=1, y=2)
            assert res.value == {"result": 3}
        assert all(client.is_closed for client in clients.made)

    def test_sync_legacy_server(self):
        clients = HTTPClients()
        with sync_http_mcp_server("http_legacy_stub.py") as url:
            with ChatOpenAI() as chat:
                chat.register_mcp_tools(url=url, http_client=clients)
                assert chat._mcp_manager.has_open_sessions
                assert chat._tools["echo"].func(text="hi").value == "hi"
                assert not clients.made[-1].is_closed
            assert all(client.is_closed for client in clients.made)

    @pytest.mark.asyncio
    async def test_async_legacy_server(self):
        clients = HTTPClients()
        async with http_mcp_server("http_legacy_stub.py") as url:
            async with ChatOpenAI() as chat:
                await chat.register_mcp_tools_async(url=url, http_client=clients)
                res = await chat._tools["echo"].func.call_async(text="hi")
                assert res.value == "hi"
            assert all(client.is_closed for client in clients.made)

    def test_client_object_is_rejected(self):
        with pytest.raises(TypeError, match="http_client=lambda"):
            ChatOpenAI().register_mcp_tools(
                url="http://localhost:1/mcp",
                http_client=httpx2.AsyncClient(),  # type: ignore[arg-type]
            )

    def test_conflicts(self):
        chat = ChatOpenAI()
        with pytest.raises(ValueError, match="not both"):
            chat.register_mcp_tools(
                url="http://localhost:1/mcp",
                headers={"a": "b"},
                http_client=httpx2.AsyncClient,
            )
        with pytest.raises(ValueError, match="`http_client`"):
            chat.register_mcp_tools(  # type: ignore[call-overload]
                command=sys.executable, http_client=httpx2.AsyncClient
            )


class TestMCPDeprecations:
    @pytest.mark.asyncio
    async def test_http_stream_async_deprecated(self):
        chat = ChatOpenAI()
        async with http_mcp_server("http_add.py") as url:
            with pytest.warns(DeprecationWarning, match="deprecated"):
                await chat.register_mcp_tools_http_stream_async(url=url)
            assert chat._mcp_manager.has_registrations
            res = await chat._tools["add"].func.call_async(x=1, y=1)
            assert res.value == {"result": 2}
            await chat.unregister_mcp_tools_async()

    @pytest.mark.asyncio
    async def test_stdio_async_deprecated(self):
        chat = ChatOpenAI()
        with pytest.warns(DeprecationWarning, match="deprecated"):
            await chat.register_mcp_tools_stdio_async(
                command=sys.executable,
                args=[str(MCP_SERVER_DIR / "stdio_subtract_multiply.py")],
            )
        await chat.unregister_mcp_tools_async()

    @pytest.mark.asyncio
    async def test_cleanup_mcp_tools_deprecated(self):
        chat = ChatOpenAI()
        await chat.register_mcp_tools_async(command=sys.executable, args=STATEFUL)
        with pytest.warns(DeprecationWarning, match="unregister_mcp_tools"):
            await chat.cleanup_mcp_tools()
        assert not chat._tools
        assert not chat._mcp_manager.has_open_sessions

    @pytest.mark.asyncio
    async def test_close_no_warning_for_stateless_registrations(self):
        chat = ChatOpenAI()
        async with http_mcp_server("http_add.py") as url:
            await chat.register_mcp_tools_async(url=url)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                chat.close()


@pytest.mark.vcr
def test_chat_sync_with_mcp_tools():
    chat = ChatOpenAI(
        model="gpt-5.4", system_prompt="Be very terse, not even punctuation."
    )
    with sync_http_mcp_server("http_current_date.py") as url:
        chat.register_mcp_tools(url=url, name="test")
        response = chat.chat("What's the current date in YYYY-MM-DD format?")
        assert "2024-01-01" in response.get_content()


class TestHeldSessions:
    """A held stdio session keeps one server process, on its own loop thread."""

    def stateful_info(self, name: str = "", **env: str) -> STDIOSessionInfo:
        return STDIOSessionInfo(
            name=name,
            command=sys.executable,
            args=STATEFUL,
            transport_kwargs={"env": {**os.environ, **env}} if env else {},
        )

    def test_held_session_keeps_state(self):
        manager = MCPSessionManager()
        info = manager.register_held_tools(self.stateful_info())
        try:
            info.tools["set_value"].func(value=41)
            assert info.tools["get_value"].func().value == {"result": 41}
        finally:
            manager.close_sessions(info.name)

    def test_close_held_session_stops_process_and_thread(self):
        manager = MCPSessionManager()
        info = manager.register_held_tools(self.stateful_info())
        pid = info.tools["get_pid"].func().value["result"]
        assert info.loop_thread is not None
        thread_name = info.loop_thread.name
        assert thread_name in thread_names()

        manager.close_sessions(info.name)

        assert wait_for_exit(pid)
        assert thread_name not in thread_names()
        assert not manager.has_open_sessions

    def test_held_bad_command_leaves_no_thread(self):
        manager = MCPSessionManager()
        info = STDIOSessionInfo(name="", command="definitely-not-a-command-xyz")
        with pytest.raises(
            RuntimeError, match="with command 'definitely-not-a-command-xyz'"
        ):
            manager.register_held_tools(info)
        assert not any("definitely-not-a-command-xyz" in n for n in thread_names())
        assert not manager.has_open_sessions

    def test_held_duplicate_name_closes_second_process(self, tmp_path):
        manager = MCPSessionManager()
        manager.register_held_tools(self.stateful_info("s"))
        try:
            pid_file = tmp_path / "pid"
            with pytest.raises(ValueError, match="Already connected"):
                manager.register_held_tools(
                    self.stateful_info("s", MCP_PID_FILE=str(pid_file))
                )
            assert wait_for_exit(int(pid_file.read_text()))
            assert manager.open_session_names == ["s"]
        finally:
            manager.close_sessions("s")

    @pytest.mark.asyncio
    async def test_cancelled_registration_leaves_no_process(self, tmp_path):
        manager = MCPSessionManager()
        pid_file = tmp_path / "pid"
        info = self.stateful_info(MCP_PID_FILE=str(pid_file), MCP_STARTUP_DELAY="3")
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(manager.register_held_tools_async(info), 1.0)
        assert wait_for_exit(int(pid_file.read_text()))
        assert not manager.has_open_sessions

    @pytest.mark.asyncio
    async def test_cancelled_rollback_leaves_no_process_when_threads_are_busy(
        self, tmp_path, monkeypatch
    ):
        manager = MCPSessionManager()
        rejected = asyncio.Event()

        def reject(info):
            rejected.set()
            raise ValueError("Already connected")

        monkeypatch.setattr(manager, "add_session", reject)
        pid_file = tmp_path / "pid"
        info = self.stateful_info(MCP_PID_FILE=str(pid_file))

        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        unblock = threading.Event()
        busy = asyncio.create_task(asyncio.to_thread(unblock.wait, 20))
        try:
            task = asyncio.create_task(manager.register_held_tools_async(info))
            await asyncio.wait_for(rejected.wait(), 15)
            await asyncio.sleep(0.1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            unblock.set()
            await busy

        assert await asyncio.to_thread(wait_for_exit, int(pid_file.read_text()))

    def test_interrupted_registration_leaves_no_process(self, tmp_path):
        manager = MCPSessionManager()
        pid_file = tmp_path / "pid"
        info = self.stateful_info(MCP_PID_FILE=str(pid_file), MCP_STARTUP_DELAY="3")
        threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGINT)).start()
        with pytest.raises(KeyboardInterrupt):
            manager.register_held_tools(info)
        assert wait_for_exit(int(pid_file.read_text()))
        assert not manager.has_open_sessions


class TestHeldSessionsInChat:
    """Chat-level behavior of held stdio sessions (the default for `command`)."""

    @staticmethod
    async def invoke(chat: ChatOpenAI, name: str, **arguments):
        request = ContentToolRequest(id="1", name=name, arguments=arguments)
        results = [r async for r in chat._invoke_tool_async(request)]
        assert [r.error for r in results] == [None]
        return results[0].value

    def test_sync_stdio_keeps_state_by_default(self):
        with ChatOpenAI() as chat:
            chat.register_mcp_tools(command=sys.executable, args=STATEFUL)
            chat._tools["set_value"].func(value=41)
            assert chat._tools["get_value"].func().value == {"result": 41}

    @pytest.mark.asyncio
    async def test_sync_registered_state_visible_in_async_chat(self):
        async with ChatOpenAI() as chat:
            chat.register_mcp_tools(command=sys.executable, args=STATEFUL)
            chat._tools["set_value"].func(value=41)
            assert await self.invoke(chat, "get_value") == {"result": 41}

    @pytest.mark.asyncio
    async def test_async_registered_held_tools_work_in_sync_chat(self):
        async with ChatOpenAI() as chat:
            await chat.register_mcp_tools_async(command=sys.executable, args=STATEFUL)
            tool = chat._tools["set_value"]
            assert not tool._is_async
            tool.func(value=7)
            assert chat._tools["get_value"].func().value == {"result": 7}

    @pytest.mark.asyncio
    async def test_async_stateless_tools_work_in_sync_chat(self):
        chat = ChatOpenAI()
        async with http_mcp_server("http_add.py") as url:
            await chat.register_mcp_tools_async(url=url)
            tool = chat._tools["add"]
            assert not tool._is_async
            res = await asyncio.to_thread(tool.func, x=1, y=2)
            assert res.value == {"result": 3}

    @pytest.mark.asyncio
    async def test_held_tool_does_not_block_event_loop(self):
        async with ChatOpenAI() as chat:
            await chat.register_mcp_tools_async(command=sys.executable, args=STATEFUL)
            ticks = 0

            async def heartbeat():
                nonlocal ticks
                while True:
                    await asyncio.sleep(0.05)
                    ticks += 1

            hb = asyncio.create_task(heartbeat())
            try:
                assert await self.invoke(chat, "sleep", seconds=0.5) == {"result": 0.5}
            finally:
                hb.cancel()
            assert ticks >= 5

    @pytest.mark.asyncio
    async def test_cancelling_async_tool_call_keeps_session_usable(self):
        async with ChatOpenAI() as chat:
            await chat.register_mcp_tools_async(command=sys.executable, args=STATEFUL)
            task = asyncio.create_task(chat._tools["sleep"].func.call_async(seconds=10))
            await asyncio.sleep(0.2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            res = await asyncio.wait_for(chat._tools["get_value"].func.call_async(), 2)
            assert res.value == {"result": 0}

    @pytest.mark.asyncio
    async def test_sync_call_inside_running_loop(self):
        # e.g. `chat.chat()` from a Jupyter notebook cell
        with ChatOpenAI() as chat:
            chat.register_mcp_tools(command=sys.executable, args=STATEFUL)
            chat._tools["set_value"].func(value=3)
            assert chat._tools["get_value"].func().value == {"result": 3}

    def test_close_stops_held_servers_without_warning(self):
        chat = ChatOpenAI()
        chat.register_mcp_tools(command=sys.executable, args=STATEFUL)
        pid = chat._tools["get_pid"].func().value["result"]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            chat.close()
        assert wait_for_exit(pid)
        assert not chat._mcp_manager.has_open_sessions
        chat.close()

    def test_close_ends_legacy_http_session(self, tmp_path, monkeypatch):
        ended = tmp_path / "ended"
        monkeypatch.setenv("MCP_ENDED_SESSIONS_FILE", str(ended))
        with sync_http_mcp_server("http_legacy_stub.py") as url:
            with ChatOpenAI() as chat:
                chat.register_mcp_tools(url=url)
                # Session 1 only discovered that the server needs a held session
                assert ended.read_text().split() == ["1"]
            assert ended.read_text().split() == ["1", "2"]

    def test_close_during_in_flight_call(self):
        chat = ChatOpenAI()
        chat.register_mcp_tools(command=sys.executable, args=STATEFUL)
        errors: list[BaseException] = []

        def worker():
            try:
                chat._tools["sleep"].func(seconds=10)
            except BaseException as e:
                errors.append(e)

        t = threading.Thread(target=worker)
        t.start()
        time.sleep(0.5)
        chat.close()
        t.join(3)
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)
        assert "is closed" in str(errors[0])
        assert "stdio_stateful.py" in str(errors[0])

    def test_deepcopy_shares_held_session(self):
        with ChatOpenAI() as chat:
            chat.register_mcp_tools(command=sys.executable, args=STATEFUL)
            chat._tools["set_value"].func(value=5)
            chat_copy = copy.deepcopy(chat)
            assert chat_copy._mcp_manager is chat._mcp_manager
            assert chat_copy._tools["get_value"].func().value == {"result": 5}

    def test_interpreter_exit_stops_server_slow_to_exit(self, tmp_path):
        pid_file = tmp_path / "pid"
        env = {**os.environ, "MCP_EXIT_DELAY": "1000", "MCP_PID_FILE": str(pid_file)}
        script = (
            "import sys\n"
            "from chatlas import ChatOpenAI\n"
            "chat = ChatOpenAI(api_key='x')\n"
            "chat.register_mcp_tools(command=sys.executable, "
            f"args={STATEFUL!r}, env={env!r})\n"
        )
        # Not captured: an orphaned server would hold the pipes open
        proc = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            timeout=20,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        assert proc.returncode == 0
        pid = int(pid_file.read_text())
        try:
            assert wait_for_exit(pid, timeout=2)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)

    def test_interpreter_exit_closes_held_session(self):
        script = (
            "import sys\n"
            "from chatlas import ChatOpenAI\n"
            "chat = ChatOpenAI(api_key='x')\n"
            f"chat.register_mcp_tools(command=sys.executable, args={STATEFUL!r})\n"
            "print(chat._tools['get_pid'].func().value['result'])\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            timeout=20,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        assert wait_for_exit(int(proc.stdout.strip()))
