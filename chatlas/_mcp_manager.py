from __future__ import annotations

import asyncio
import warnings
from abc import ABC, abstractmethod
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Optional, Sequence

import httpx2

from ._tools import Tool, ToolBuiltIn
from ._utils import LoopThread, lone_exception

if TYPE_CHECKING:
    from mcp import Client, ClientSession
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

    # Primary derived attributes
    client: Client | None = None
    session: ClientSession | None = None
    tools: dict[str, Tool | ToolBuiltIn] = field(default_factory=dict)

    # Stateless registration state (modern, per-request protocol revisions)
    protocol_version: str | None = None
    discover_result: DiscoverResult | None = None

    # Held session management. The session opens, serves and closes on
    # `loop_thread`, in `task`.
    loop_thread: LoopThread | None = None
    ready_event: asyncio.Event = field(default_factory=asyncio.Event)
    exit_stack: AsyncExitStack = field(default_factory=AsyncExitStack)
    task: asyncio.Task | None = None
    error: asyncio.CancelledError | Exception | None = None

    @abstractmethod
    def make_transport(self) -> Any:
        """Create a fresh (un-entered) transport for a new client connection."""
        ...

    @property
    @abstractmethod
    def location(self) -> str:
        """Where the server is, for error messages (e.g. "at URL '...'")."""
        ...

    async def open_session(self) -> None:
        await self._connect(self.make_transport())

    async def register_stateless(self) -> None:
        """Negotiate era and list tools with a short-lived client.

        Nothing is held open on return. Tools call the server through
        ephemeral per-call clients. Raises `LegacyMCPServerError` if the
        server only speaks a handshake-era protocol revision.
        """
        mcp = try_import_mcp()
        async with AsyncExitStack() as stack:
            client = await stack.enter_async_context(
                mcp.Client(self.make_transport(), mode="auto")
            )
            if not self.name:
                server_info = client.server_info
                self.name = (server_info.name if server_info else None) or "mcp"
            self.protocol_version = client.session.protocol_version
            self.discover_result = client.session.discover_result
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
            return mcp.Client(
                self.make_transport(),
                mode=self.protocol_version,
                prior_discover=self.discover_result,
            )

        return factory

    async def close_session(self) -> None:
        await self.exit_stack.aclose()

    async def _connect(self, transport: Any) -> None:
        mcp = try_import_mcp()
        # mode="auto" probes `server/discover` to negotiate a 2026-07-28+
        # (stateless) protocol revision, falling back to the legacy
        # `initialize` handshake for older servers.
        client = await self.exit_stack.enter_async_context(
            mcp.Client(transport, mode="auto")
        )
        self.client = client
        self.session = client.session
        if not self.name:
            server_info = client.server_info
            self.name = (server_info.name if server_info else None) or "mcp"

    async def request_tools(
        self,
        client: "Client | None" = None,
        *,
        client_factory: "MCPClientFactory | None" = None,
    ) -> None:
        client = client or self.client
        if client is None:
            raise ValueError("Session must be opened before requesting tools.")

        if self.include_tools and self.exclude_tools:
            raise ValueError("Cannot specify both include_tools and exclude_tools.")

        # Request the MCP tools available
        response = await client.list_tools()
        tool_names = set(x.name for x in response.tools)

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
        for tool in response.tools:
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
        return f"at URL '{self.url}'"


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
        return f"with command '{' '.join([self.command, *self.args])}'"


class MCPSessionManager:
    """Manages MCP (Model Context Protocol) server connections and tools."""

    def __init__(self):
        # Held (persistent) sessions: legacy servers and persistent stdio
        self._mcp_sessions: dict[str, SessionInfo] = {}
        # Stateless registrations: nothing held open; tools call per-request
        self._registrations: dict[str, SessionInfo] = {}

    @property
    def has_open_sessions(self) -> bool:
        """Whether any MCP server sessions with held resources exist."""
        return bool(self._mcp_sessions)

    @property
    def open_session_names(self) -> list[str]:
        """Names of the MCP server sessions with held resources."""
        return list(self._mcp_sessions)

    @property
    def has_registrations(self) -> bool:
        """Whether any MCP servers (persistent or stateless) are registered."""
        return bool(self._mcp_sessions or self._registrations)

    async def register_stateless_tools(
        self, session_info: "SessionInfo"
    ) -> "SessionInfo":
        try:
            await session_info.register_stateless()
        except LegacyMCPServerError:
            raise
        # Only Exception is wrapped: unlike the background-task session path,
        # this runs inline in the caller's task, so CancelledError must
        # propagate (e.g. for asyncio.wait_for() timeouts to work).
        except Exception as err:
            name = f" '{session_info.name}'" if session_info.name else ""
            raise RuntimeError(
                f"Failed to register tools from MCP server{name} "
                f"{session_info.location}"
            ) from lone_exception(err)
        self.add_registration(session_info)
        return session_info

    def add_registration(self, session_info: "SessionInfo") -> None:
        name = session_info.name
        self.check_name(name)
        self._registrations[name] = session_info

    def remove_registration(self, name: str) -> "SessionInfo | None":
        if name not in self._registrations:
            warnings.warn(
                f"Cannot remove MCP registration named '{name}' since it was not found.",
                stacklevel=2,
            )
            return None
        return self._registrations.pop(name)

    def register_held_tools(self, session_info: SessionInfo) -> SessionInfo:
        loop_thread = LoopThread(f"MCP server {session_info.location}")
        session_info.loop_thread = loop_thread
        try:
            loop_thread.run(self.start_session(session_info))
            self.add_session(session_info)
        except BaseException:
            loop_thread.close()
            raise
        return session_info

    async def register_held_tools_async(self, session_info: SessionInfo) -> SessionInfo:
        loop_thread = LoopThread(f"MCP server {session_info.location}")
        session_info.loop_thread = loop_thread
        try:
            await loop_thread.run_async(self.start_session(session_info))
            self.add_session(session_info)
        except BaseException:
            await asyncio.to_thread(loop_thread.close)
            raise
        return session_info

    async def start_session(self, session_info: SessionInfo) -> None:
        # The session must be opened and closed in the same task, so it lives
        # in a task of its own on the session's loop
        assert session_info.loop_thread is not None
        session_info.task = session_info.loop_thread.create_task(
            self.open_session(session_info)
        )
        await session_info.ready_event.wait()
        err = session_info.error
        if err is not None:
            name = f" '{session_info.name}'" if session_info.name else ""
            raise RuntimeError(
                f"Failed to register tools from MCP server{name} "
                f"{session_info.location}"
            ) from (lone_exception(err) if isinstance(err, Exception) else err)

    async def open_session(self, session_info: SessionInfo) -> None:
        try:
            await session_info.open_session()
            await session_info.request_tools()
        except (asyncio.CancelledError, Exception) as err:
            session_info.error = err
            try:
                await session_info.close_session()
            except Exception:
                pass
            return
        finally:
            session_info.ready_event.set()

        # Serve until cancelled, by LoopThread.close()
        try:
            await asyncio.Event().wait()
        finally:
            await session_info.close_session()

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
            names = [*self._mcp_sessions.keys(), *self._registrations.keys()]

        if isinstance(names, str):
            names = [names]

        removed: list[SessionInfo] = []
        for x in names:
            if x in self._registrations:
                session = self.remove_registration(x)
            else:
                session = self.remove_session(x)
            if session is not None:
                removed.append(session)

        return removed

    def add_session(self, session_info: SessionInfo) -> None:
        name = session_info.name
        self.check_name(name)
        self._mcp_sessions[name] = session_info

    def check_name(self, name: str) -> None:
        if name in self._mcp_sessions or name in self._registrations:
            raise ValueError(
                f"Already connected to an MCP server named: '{name}'. "
                "Provide a different `name=` to register another one."
            )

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
            "Install it with `pip install mcp`."
        )
