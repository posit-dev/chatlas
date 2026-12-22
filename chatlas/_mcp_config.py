from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Optional, Sequence

from pydantic import BaseModel, ConfigDict, ValidationError


class MCPServerConfig(BaseModel):
    # Values may be secrets
    model_config = ConfigDict(hide_input_in_errors=True)

    type: Optional[str] = None
    command: Optional[str] = None
    args: Optional[list[str]] = None
    env: Optional[dict[str, str]] = None
    cwd: Optional[str] = None
    url: Optional[str] = None
    headers: Optional[dict[str, str]] = None


class MCPConfig(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    # Validated later, so a problem with one server doesn't affect the others
    mcpServers: dict[str, Any]


def read_mcp_config(
    path: str | Path, servers: Optional[str | Sequence[str]] = None
) -> dict[str, MCPServerConfig]:
    path = Path(path).expanduser()
    try:
        available = MCPConfig.model_validate_json(path.read_bytes()).mcpServers
    except ValidationError as err:
        raise ValueError(f"Invalid MCP config file '{path}': {err}") from None

    if servers is None:
        servers = list(available)
    elif isinstance(servers, str):
        servers = [servers]

    unknown = [name for name in servers if name not in available]
    if unknown:
        raise ValueError(
            f"No servers named {unknown} in MCP config file '{path}'. "
            f"The servers available are: {list(available)}"
        )

    res: dict[str, MCPServerConfig] = {}
    for name in servers:
        try:
            res[name] = resolve_server(MCPServerConfig.model_validate(available[name]))
        except ValueError as err:
            raise ValueError(
                f"Invalid server '{name}' in MCP config file '{path}': {err}"
            ) from None
    return res


def resolve_server(server: MCPServerConfig) -> MCPServerConfig:
    if server.type == "sse":
        raise ValueError(
            "the SSE transport isn't supported. If the server also supports "
            "streamable HTTP, use that instead."
        )
    if (server.command is None) == (server.url is None):
        raise ValueError("provide exactly one of `command` or `url`.")
    if server.command is None and any(
        x is not None for x in (server.args, server.env, server.cwd)
    ):
        raise ValueError("`args`, `env`, and `cwd` only apply with `command`.")
    if server.url is None and server.headers is not None:
        raise ValueError("`headers` only applies with `url`.")
    return MCPServerConfig(
        type=server.type,
        command=expand_optional(server.command),
        args=None if server.args is None else [expand_vars(x) for x in server.args],
        env=expand_values(server.env),
        cwd=expand_optional(server.cwd),
        url=expand_optional(server.url),
        headers=expand_values(server.headers),
    )


def expand_optional(value: Optional[str]) -> Optional[str]:
    return None if value is None else expand_vars(value)


def expand_values(values: Optional[dict[str, str]]) -> Optional[dict[str, str]]:
    return None if values is None else {k: expand_vars(v) for k, v in values.items()}


def expand_vars(value: str) -> str:
    """Expand `${VAR}` and `${VAR:-default}`, as other MCP clients do."""

    def replace(match: re.Match[str]) -> str:
        name, default = match.groups()
        value = os.environ.get(name)
        if not value and default is not None:
            return default
        if value is None:
            raise ValueError(f"environment variable '{name}' is not set.")
        return value

    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}", replace, value)
