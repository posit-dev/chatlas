import json
import sys
import traceback
from pathlib import Path

import pytest
from chatlas import ChatOpenAI
from chatlas._mcp_config import read_mcp_config

try:
    import mcp  # noqa: F401
except ImportError:
    pytest.skip("MCP package not available", allow_module_level=True)

MCP_SERVER_DIR = Path(__file__).parent / "mcp_servers"


def stdio_server(file: str, **kwargs: object) -> dict[str, object]:
    return {"command": sys.executable, "args": [str(MCP_SERVER_DIR / file)], **kwargs}


MATH = stdio_server("stdio_subtract_multiply.py")
DATE = stdio_server("stdio_current_date.py")
BROKEN = {"command": sys.executable, "args": ["-c", "raise SystemExit(1)"]}


@pytest.fixture
def write_config(tmp_path: Path):
    def write(**servers: object) -> Path:
        path = tmp_path / "mcp.json"
        path.write_text(json.dumps({"mcpServers": servers}))
        return path

    return write


class TestReadMCPConfig:
    def test_expands_env_vars(self, write_config, monkeypatch):
        monkeypatch.setenv("MY_TOKEN", "abc")
        monkeypatch.delenv("MY_HOST", raising=False)
        path = write_config(
            local={
                "command": "${MY_TOKEN}",
                "args": ["--token=${MY_TOKEN}"],
                "env": {"TOKEN": "${MY_TOKEN}"},
                "cwd": "/${MY_TOKEN}",
            },
            remote={
                "url": "https://${MY_HOST:-example.com}/mcp",
                "headers": {"Authorization": "Bearer ${MY_TOKEN}"},
            },
        )
        servers = read_mcp_config(path)
        assert servers["local"].command == "abc"
        assert servers["local"].args == ["--token=abc"]
        assert servers["local"].env == {"TOKEN": "abc"}
        assert servers["local"].cwd == "/abc"
        assert servers["remote"].url == "https://example.com/mcp"
        assert servers["remote"].headers == {"Authorization": "Bearer abc"}

    def test_unset_env_var(self, write_config, monkeypatch):
        monkeypatch.delenv("MY_TOKEN", raising=False)
        path = write_config(a=MATH, b={"command": "x", "env": {"T": "${MY_TOKEN}"}})
        with pytest.raises(ValueError, match="'b'.*MY_TOKEN"):
            read_mcp_config(path)
        # Only matters for the servers in use
        assert list(read_mcp_config(path, servers="a")) == ["a"]

    def test_empty_env_var(self, write_config, monkeypatch):
        monkeypatch.setenv("EMPTY", "")
        path = write_config(
            a={"command": "x", "args": ["${EMPTY:-default}", "${EMPTY}"]}
        )
        assert read_mcp_config(path)["a"].args == ["default", ""]

    def test_only_validates_selected_servers(self, write_config):
        path = write_config(a=MATH, b={"command": "x", "env": {"PORT": 8080}})
        assert list(read_mcp_config(path, servers="a")) == ["a"]
        with pytest.raises(ValueError, match="'b'.*mcp.json"):
            read_mcp_config(path)

    def test_unknown_server(self, write_config):
        with pytest.raises(ValueError, match=r"\['nope'\].*\['math'\]"):
            read_mcp_config(write_config(math=MATH), servers=["math", "nope"])

    @pytest.mark.parametrize(
        "text", ["{", "[]", '{"servers": {}}', '{"mcpServers": {"a": {"args": 1}}}']
    )
    def test_invalid_file(self, tmp_path, text):
        path = tmp_path / "mcp.json"
        path.write_text(text)
        with pytest.raises(ValueError, match="mcp.json"):
            read_mcp_config(path)

    def test_errors_do_not_reveal_secrets(self, write_config):
        path = write_config(a={"command": "x", "env": {"TOKEN": ["hunter2"]}})
        with pytest.raises(ValueError) as excinfo:
            read_mcp_config(path)
        assert "hunter2" not in str(excinfo.value)

    @pytest.mark.parametrize("server", [{}, {"command": "x", "url": "http://x"}])
    def test_needs_url_or_command(self, write_config, server):
        with pytest.raises(ValueError, match="'a'.*`command` or `url`"):
            read_mcp_config(write_config(a=server))

    @pytest.mark.parametrize(
        "server",
        [{"url": "http://x", "args": []}, {"command": "x", "headers": {"A": "b"}}],
    )
    def test_mismatched_options(self, write_config, server):
        with pytest.raises(ValueError, match="'a'.*mcp.json.*only appl"):
            read_mcp_config(write_config(a=server))

    def test_sse_is_unsupported(self, write_config):
        path = write_config(a={"type": "sse", "url": "http://localhost/sse"})
        with pytest.raises(ValueError, match="'a'.*SSE"):
            read_mcp_config(path)


class TestRegisterFromConfig:
    def test_registers_every_server(self, write_config):
        with ChatOpenAI() as chat:
            chat.register_mcp_tools(config=write_config(math=MATH, date=DATE))
            assert set(chat._tools) == {"subtract", "multiply", "get_current_date"}
            assert chat._tools["multiply"].func(a=2, b=3).value == {"result": 6}

            # Servers go by their name in the file
            chat.unregister_mcp_tools("math")
            assert set(chat._tools) == {"get_current_date"}

    @pytest.mark.asyncio
    async def test_registers_every_server_async(self, write_config):
        async with ChatOpenAI() as chat:
            await chat.register_mcp_tools_async(
                config=str(write_config(math=MATH, date=DATE))
            )
            assert set(chat._tools) == {"subtract", "multiply", "get_current_date"}

    def test_one_server_with_options(self, write_config):
        with ChatOpenAI() as chat:
            chat.register_mcp_tools(
                config=write_config(math=MATH, broken=BROKEN),
                servers=["math"],
                namespace="m",
                include_tools=["multiply"],
            )
            assert set(chat._tools) == {"m_multiply"}

    def test_failure_undoes_the_whole_call(self, write_config):
        with ChatOpenAI() as chat:
            chat.register_mcp_tools(
                config=write_config(date=DATE, math=MATH, broken=BROKEN),
                servers="date",
            )
            with pytest.raises(RuntimeError, match="'broken'"):
                chat.register_mcp_tools(
                    config=write_config(math=MATH, broken=BROKEN),
                )
            # Servers from earlier calls are untouched
            assert set(chat._tools) == {"get_current_date"}
            assert chat._mcp_manager.open_session_names == ["date"]

    @pytest.mark.asyncio
    async def test_failure_undoes_the_whole_call_async(self, write_config):
        async with ChatOpenAI() as chat:
            with pytest.raises(RuntimeError, match="'broken'"):
                await chat.register_mcp_tools_async(
                    config=write_config(math=MATH, broken=BROKEN)
                )
            assert not chat._tools
            assert not chat._mcp_manager.has_registrations

    @pytest.mark.parametrize(
        "server",
        [
            {"command": sys.executable, "args": ["-c", "exit(1)", "${MY_TOKEN}"]},
            {"url": "http://127.0.0.1:1/mcp?key=${MY_TOKEN}"},
        ],
    )
    def test_failure_does_not_reveal_secrets(self, write_config, monkeypatch, server):
        monkeypatch.setenv("MY_TOKEN", "hunter2")
        with pytest.raises(RuntimeError, match="'a' in config file") as excinfo:
            ChatOpenAI().register_mcp_tools(config=write_config(a=server))
        assert "hunter2" not in "".join(traceback.format_exception(excinfo.value))

    @pytest.mark.skipif(sys.platform == "win32", reason="Uses SIGKILL")
    def test_lost_connection_does_not_reveal_secrets(self, write_config, monkeypatch):
        monkeypatch.setenv("MY_TOKEN", "hunter2")
        code = (
            "import os\n"
            "from mcp.server.mcpserver import MCPServer\n"
            "app = MCPServer('dies')\n"
            "@app.tool()\n"
            "def die() -> None: os._exit(1)\n"
            "app.run('stdio')"
        )
        server = {"command": sys.executable, "args": ["-c", code, "${MY_TOKEN}"]}
        with ChatOpenAI() as chat:
            chat.register_mcp_tools(config=write_config(a=server))
            with pytest.raises(RuntimeError, match="Lost connection") as excinfo:
                chat._tools["die"].func()
        assert "hunter2" not in str(excinfo.value)

    def test_server_already_registered(self, write_config):
        path = write_config(math=MATH)
        with ChatOpenAI() as chat:
            chat.register_mcp_tools(config=path)
            with pytest.raises(ValueError, match=r"unregister_mcp_tools\('math'\)"):
                chat.register_mcp_tools(config=path)
            assert set(chat._tools) == {"subtract", "multiply"}

    def test_tool_name_collision(self, write_config):
        with ChatOpenAI() as chat:
            with pytest.raises(ValueError, match="already registered"):
                chat.register_mcp_tools(config=write_config(a=MATH, b=MATH))
            assert not chat._tools
            assert not chat._mcp_manager.has_registrations

    @pytest.mark.parametrize(
        "options",
        [{"namespace": "x"}, {"include_tools": ["x"]}, {"exclude_tools": ["x"]}],
    )
    def test_per_server_options_need_one_server(self, write_config, options):
        with pytest.raises(ValueError, match="`servers`"):
            ChatOpenAI().register_mcp_tools(
                config=write_config(math=MATH, date=DATE), **options
            )

    def test_conflicts(self, write_config):
        chat = ChatOpenAI()
        path = write_config(math=MATH)
        with pytest.raises(ValueError, match="Exactly one"):
            chat.register_mcp_tools(  # type: ignore[call-overload]
                config=path, command="x"
            )
        with pytest.raises(ValueError, match="`name`"):
            chat.register_mcp_tools(  # type: ignore[call-overload]
                config=path, name="x"
            )
        with pytest.raises(ValueError, match="`servers`"):
            chat.register_mcp_tools(  # type: ignore[call-overload]
                command="x", servers=["math"]
            )
