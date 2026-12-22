from __future__ import annotations

import asyncio
import sys
import warnings
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Callable,
    Iterator,
    Optional,
    Sequence,
)

import httpx2

from ._tools import Tool, ToolBuiltIn
from ._utils import LoopThread, lone_exception

if TYPE_CHECKING:
    from mcp import Client, ClientSession
    from mcp import Tool as MCPTool
    from mcp.types import DiscoverResult

    from ._tools import MCPClientFactory


class LegacyMCPServerError(RuntimeError):
    """Raised when an MCP server only speaks a handshake-era (<=2025-11-25)
    protocol revision, which requires a persistent session."""


@dataclass
class SessionInfo(ABC):
    # Input parameters
    name: str
    include_tools: Sequence[str] = field(default_factory=list)
    exclude_tools: Sequence[str] = field(default_factory=list)
    namespace: str | None = None
    # Shown instead of the URL or command, which may have secrets filled in from
    # the environment
    config_location: str | None = None

    # Primary derived attributes
    client: Client | None = None
    session: ClientSession | None = None
    tools: dict[str, Tool | ToolBuiltIn] = field(default_factory=dict)

    # Stateless registration state (modern, per-request protocol revisions)
    protocol_version: str | None = None
    discover_result: DiscoverResult | None = None

    # The loop a held session lives on, or None if nothing is held open
    loop_thread: LoopThread | None = None

    @abstractmethod
    def make_transport(self) -> Any:
        """Create a fresh (un-entered) transport for a new client connection."""
        ...

    @property
    @abstractmethod
    def location(self) -> str:
        """Where the server is, for error messages (e.g. "at URL '...'")."""
        ...

    @asynccontextmanager
    async def held_session(self) -> AsyncIterator[None]:
        async with self.connect() as client:
            self.client = client
            self.session = client.session
            await self.request_tools()
            yield

    async def register_stateless(self) -> None:
        """Negotiate era and list tools with a short-lived client.

        Nothing is held open on return. Tools call the server through
        ephemeral per-call clients. Raises `LegacyMCPServerError` if the
        server only speaks a handshake-era protocol revision.
        """
        async with self.connect() as client:
            self.protocol_version = client.session.protocol_version
            self.discover_result = client.session.discover_result
            if self.discover_result is not None:
                await self.request_tools(client, client_factory=self.client_factory())
        if self.discover_result is None:
            raise LegacyMCPServerError(
                f"MCP server '{self.name}' only speaks the legacy MCP protocol "
                f"(revision {self.protocol_version}), which requires a "
                "persistent session."
            )

    def client_factory(self) -> "MCPClientFactory":
        """A factory of fresh clients pinned to the negotiated modern revision."""

        def factory() -> "Client":
            mcp = try_import_mcp()
            if self.protocol_version is None or self.discover_result is None:
                raise RuntimeError(
                    "MCP server registration is incomplete; cannot create a client."
                )
            client = mcp.Client(
                self.make_transport(),
                mode=self.protocol_version,
                prior_discover=self.discover_result,
            )
            # Validating needs the output schema, which a fresh client would
            # have to list the server's tools again to get, on every call.
            # The option needs mcp 2.4, which needs Python 3.11.
            if sys.version_info >= (3, 11):
                client.validate_tool_results = False
            return client

        return factory

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[Client]:
        mcp = try_import_mcp()
        # mode="auto" probes `server/discover` to negotiate a 2026-07-28+
        # (stateless) protocol revision, falling back to the legacy
        # `initialize` handshake for older servers.
        async with mcp.Client(self.make_transport(), mode="auto") as client:
            if not self.name:
                server_info = client.server_info
                self.name = (server_info.name if server_info else None) or "mcp"
            yield client

    async def request_tools(
        self,
        client: "Client | None" = None,
        *,
        client_factory: "MCPClientFactory | None" = None,
    ) -> None:
        client = client or self.client
        if client is None:
            raise ValueError("Session must be opened before requesting tools.")

        # Request the MCP tools available
        tools = await list_tools(client, self.include_tools)
        tool_names = set(x.name for x in tools)

        # Warn if tools are mis-specified
        include = set(self.include_tools or [])
        missing_include = include.difference(tool_names)
        if missing_include:
            warnings.warn(
                f"Specified include_tools {missing_include} did not match any tools from the MCP server. "
                f"The tools available are: {tool_names}",
                stacklevel=2,
            )
        exclude = set(self.exclude_tools or [])
        missing_exclude = exclude.difference(tool_names)
        if missing_exclude:
            warnings.warn(
                f"Specified exclude_tools {missing_exclude} did not match any tools from the MCP server. "
                f"The tools available are: {tool_names}",
                stacklevel=2,
            )

        # Filter the tool names
        if include:
            tool_names = include.intersection(tool_names)
        if exclude:
            tool_names = tool_names.difference(exclude)

        # Apply namespace and convert to chatlas.Tool instances
        self_tools: dict[str, Tool | ToolBuiltIn] = {}
        for tool in tools:
            if tool.name not in tool_names:
                continue
            # Only the chatlas-side name is namespaced: the server must still be
            # called with its own tool name, so don't mutate the MCP tool object
            name = f"{self.namespace}_{tool.name}" if self.namespace else tool.name
            self_tools[name] = Tool._from_mcp(
                tool,
                session=client if client_factory is None else None,
                client_factory=client_factory,
                loop=self.loop_thread if client_factory is None else None,
                location=self.location,
                name=name,
            )

        # Store the tools
        self.tools = self_tools


@dataclass
class HTTPSessionInfo(SessionInfo):
    url: str = ""
    transport_kwargs: dict[str, Any] = field(default_factory=dict)
    headers: dict[str, str] | None = None
    http_client: Callable[[], httpx2.AsyncClient] | None = None

    def make_transport(self):
        try_import_mcp()
        from mcp.client.streamable_http import streamable_http_client

        if self.http_client is None and self.headers is None:
            return streamable_http_client(self.url, **self.transport_kwargs)
        return self.transport_with_client()

    @asynccontextmanager
    async def transport_with_client(self) -> AsyncIterator[Any]:
        # A fresh HTTP client per connection, since one is bound to the event
        # loop that created it. streamable_http_client() doesn't close a client
        # it's given, so close it here.
        from mcp.client.streamable_http import streamable_http_client

        async with self.make_http_client() as http_client:
            async with streamable_http_client(
                self.url, http_client=http_client, **self.transport_kwargs
            ) as streams:
                yield streams

    def make_http_client(self) -> httpx2.AsyncClient:
        if self.http_client is not None:
            return self.http_client()
        # Matches the client that streamable_http_client() would otherwise create
        timeout = httpx2.Timeout(30.0, read=300.0)
        return httpx2.AsyncClient(headers=self.headers, timeout=timeout)

    @property
    def location(self) -> str:
        return self.config_location or f"at URL '{self.url}'"


@dataclass
class STDIOSessionInfo(SessionInfo):
    command: str = ""
    args: list[str] = field(default_factory=list)
    transport_kwargs: dict[str, Any] = field(default_factory=dict)

    def make_transport(self):
        mcp = try_import_mcp()
        from mcp.client.stdio import stdio_client

        server_params = mcp.StdioServerParameters(
            command=self.command,
            args=self.args,
            **self.transport_kwargs,
        )
        return stdio_client(server_params)

    @property
    def location(self) -> str:
        return (
            self.config_location
            or f"with command '{' '.join([self.command, *self.args])}'"
        )


class MCPSessionManager:
    """Manages MCP (Model Context Protocol) server connections and tools."""

    def __init__(self):
        self._mcp_sessions: dict[str, SessionInfo] = {}

    @property
    def has_open_sessions(self) -> bool:
        """Whether any MCP server sessions with held resources exist."""
        return bool(self.open_session_names)

    @property
    def open_session_names(self) -> list[str]:
        """Names of the MCP server sessions with held resources."""
        return [
            name
            for name, session in self._mcp_sessions.items()
            if session.loop_thread is not None
        ]

    @property
    def has_registrations(self) -> bool:
        """Whether any MCP servers (persistent or stateless) are registered."""
        return bool(self._mcp_sessions)

    async def register_stateless_tools(
        self, session_info: "SessionInfo"
    ) -> "SessionInfo":
        with registration_errors(session_info):
            await session_info.register_stateless()
        self.add_session(session_info)
        return session_info

    def register_held_tools(self, session_info: SessionInfo) -> SessionInfo:
        loop_thread = LoopThread(f"MCP server {session_info.location}")
        session_info.loop_thread = loop_thread
        try:
            with registration_errors(session_info):
                loop_thread.hold(session_info.held_session()).result()
            self.add_session(session_info)
        except BaseException:
            loop_thread.close()
            raise
        return session_info

    async def register_held_tools_async(self, session_info: SessionInfo) -> SessionInfo:
        loop_thread = LoopThread(f"MCP server {session_info.location}")
        session_info.loop_thread = loop_thread
        try:
            with registration_errors(session_info):
                await asyncio.wrap_future(loop_thread.hold(session_info.held_session()))
            self.add_session(session_info)
        except BaseException:
            await stop_sessions_async([session_info])
            raise
        return session_info

    def close_sessions(self, names: Optional[Sequence[str]] = None):
        sessions = self.remove_sessions(names)
        stop_sessions(sessions)
        return sessions

    async def close_sessions_async(self, names: Optional[Sequence[str]] = None):
        sessions = self.remove_sessions(names)
        await stop_sessions_async(sessions)
        return sessions

    def remove_sessions(
        self, names: Optional[Sequence[str]] = None
    ) -> list[SessionInfo]:
        """Forget sessions without stopping them; see `stop_sessions()`."""
        if names is None:
            names = list(self._mcp_sessions)

        if isinstance(names, str):
            names = [names]

        removed: list[SessionInfo] = []
        for x in names:
            session = self.remove_session(x)
            if session is not None:
                removed.append(session)

        return removed

    def add_session(self, session_info: SessionInfo) -> None:
        name = session_info.name
        if name in self._mcp_sessions:
            raise ValueError(
                f"Already connected to an MCP server named: '{name}'. "
                "Provide a different `name=` (or rename it in your config file), or "
                f"first remove the other one with `.unregister_mcp_tools('{name}')`."
            )
        self._mcp_sessions[name] = session_info

    def remove_session(self, name: str) -> SessionInfo | None:
        if name not in self._mcp_sessions:
            warnings.warn(
                f"Cannot close MCP session named '{name}' since it was not found.",
                stacklevel=2,
            )
            return None
        session = self._mcp_sessions[name]
        del self._mcp_sessions[name]
        return session


async def list_tools(client: Client, include: Sequence[str] = ()) -> list[MCPTool]:
    """List every page of tools, or just enough of them to find all of `include`."""
    tools: list[MCPTool] = []
    missing = set(include)
    cursor: str | None = None
    seen: set[str] = set()
    while True:
        response = await client.list_tools(cursor=cursor)
        tools.extend(response.tools)
        missing.difference_update(x.name for x in response.tools)
        if include and not missing:
            return tools
        cursor = response.next_cursor
        # A repeated cursor would otherwise loop forever
        if cursor is None or cursor in seen:
            return tools
        seen.add(cursor)


@contextmanager
def registration_errors(session_info: SessionInfo) -> Iterator[None]:
    try:
        yield
    except LegacyMCPServerError:
        raise
    # Not CancelledError, which must propagate (e.g. for asyncio.wait_for())
    except Exception as err:
        name = f" '{session_info.name}'" if session_info.name else ""
        raise RuntimeError(
            f"Failed to register tools from MCP server{name} {session_info.location}"
        ) from lone_exception(err)


def stop_sessions(sessions: Sequence[SessionInfo]) -> None:
    for session in sessions:
        if session.loop_thread is not None:
            session.loop_thread.close()


async def stop_sessions_async(sessions: Sequence[SessionInfo]) -> None:
    # Stopping a held session blocks until its server exits. Shielded since a
    # cancelled caller has no other way to stop it.
    await asyncio.shield(asyncio.to_thread(stop_sessions, sessions))


def try_import_mcp():
    try:
        import mcp

        return mcp
    except ImportError:
        raise ImportError(
            "The `mcp` package is required to connect to MCP servers. "
            "Install it with `pip install 'chatlas[mcp]'`."
        )
