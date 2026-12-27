"""Test Tool.from_mcp() class method."""

import json
import threading
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from chatlas import ChatOpenAI
from chatlas._content import ContentImageInline, ContentPDF, ContentToolRequest
from chatlas._tools import Tool
from chatlas._utils import LoopThread
from chatlas.types import ContentToolResult

try:
    import mcp  # noqa: F401
except ImportError:
    pytest.skip("MCP package not available", allow_module_level=True)

from mcp import MCPError
from mcp.types import CONNECTION_CLOSED, CallToolResult, ImageContent, TextContent


class TestToolFromMCP:
    """Test Tool.from_mcp() class method."""

    def create_mock_mcp_tool(
        self, name: str, description: str, input_schema: dict, annotations=None
    ):
        """Create a mock MCP tool."""
        tool = MagicMock()
        tool.name = name
        tool.description = description
        tool.input_schema = input_schema
        tool.annotations = annotations
        return tool

    def create_mock_session(self):
        """Create a mock MCP client session."""
        session = AsyncMock()
        return session

    def test_from_mcp_basic(self):
        """Test creating a Tool from basic MCP tool."""
        input_schema = {
            "type": "object",
            "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
            "required": ["x", "y"],
        }

        mcp_tool = self.create_mock_mcp_tool(
            name="add", description="Add two numbers", input_schema=input_schema
        )
        session = self.create_mock_session()

        tool = Tool.from_mcp(session, mcp_tool)

        assert tool.name == "add"

        func = tool.schema["function"]
        assert func["name"] == "add"
        assert func.get("description") == "Add two numbers"
        assert func.get("parameters") == {
            "type": "object",
            "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
            "required": ["x", "y"],
            "additionalProperties": False,
        }
        assert tool._is_async is True  # MCP tools are always async

    def test_from_mcp_empty_description(self):
        """Test creating a Tool from MCP tool with no description."""
        input_schema = {
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "required": ["x"],
        }

        mcp_tool = self.create_mock_mcp_tool(
            name="test_tool", description="", input_schema=input_schema
        )
        session = self.create_mock_session()

        tool = Tool.from_mcp(session, mcp_tool)

        func = tool.schema["function"]
        assert func.get("description") == ""

    def test_from_mcp_complex_schema(self):
        """Test creating a Tool from MCP tool with complex input schema."""
        input_schema = {
            "type": "object",
            "properties": {
                "items": {"type": "array", "items": {"type": "string"}},
                "options": {
                    "type": "object",
                    "properties": {"flag": {"type": "boolean"}},
                },
            },
            "required": ["items"],
        }

        mcp_tool = self.create_mock_mcp_tool(
            name="complex_tool", description="A complex tool", input_schema=input_schema
        )
        session = self.create_mock_session()

        tool = Tool.from_mcp(session, mcp_tool)

        expected_params = {
            "type": "object",
            "properties": {
                "items": {"type": "array", "items": {"type": "string"}},
                "options": {
                    "type": "object",
                    "properties": {"flag": {"type": "boolean"}},
                },
            },
            "required": ["items"],
            "additionalProperties": False,
        }

        func = tool.schema["function"]
        assert func.get("parameters") == expected_params

    @pytest.mark.asyncio
    async def test_mcp_tool_call_text_result(self):
        """Test calling an MCP tool that returns text content."""
        input_schema = {
            "type": "object",
            "properties": {"message": {"type": "string"}},
            "required": ["message"],
        }

        mcp_tool = self.create_mock_mcp_tool(
            name="echo", description="Echo message", input_schema=input_schema
        )

        # Mock the session call_tool response
        session = self.create_mock_session()
        mock_result = MagicMock()
        mock_result.is_error = False

        mock_content = MagicMock()
        mock_content.type = "text"
        mock_content.text = "Hello World"
        mock_result.content = [mock_content]

        session.call_tool.return_value = mock_result

        tool = Tool.from_mcp(session, mcp_tool)

        # Call the tool function
        result = await tool.func(message="Hello")

        assert isinstance(result, ContentToolResult)
        assert result.value == "Hello World"

        # Verify session was called correctly
        session.call_tool.assert_called_once_with("echo", {"message": "Hello"})

    @pytest.mark.asyncio
    async def test_mcp_tool_call_image_result(self):
        """Test calling an MCP tool that returns image content."""
        mcp_tool = self.create_mock_mcp_tool(
            name="generate_image",
            description="Generate an image",
            input_schema={"type": "object", "properties": {}},
        )

        session = self.create_mock_session()
        mock_result = MagicMock()
        mock_result.is_error = False

        mock_content = MagicMock()
        mock_content.type = "image"
        mock_content.data = "base64imagedata"
        mock_content.mime_type = "image/png"
        mock_result.content = [mock_content]

        session.call_tool.return_value = mock_result

        tool = Tool.from_mcp(session, mcp_tool)

        result = await tool.func()

        assert isinstance(result, ContentToolResult)
        val = result.value
        assert isinstance(val, ContentImageInline)
        assert val.data == "base64imagedata"
        assert val.image_content_type == "image/png"

    @pytest.mark.asyncio
    async def test_mcp_tool_call_resource_result_text(self):
        """Test calling an MCP tool that returns text resource content."""
        from mcp.types import TextResourceContents

        mcp_tool = self.create_mock_mcp_tool(
            name="get_file",
            description="Get file contents",
            input_schema={"type": "object", "properties": {}},
        )

        session = self.create_mock_session()
        mock_result = MagicMock()
        mock_result.is_error = False

        mock_content = MagicMock()
        mock_content.type = "resource"

        # Mock text resource
        mock_resource = TextResourceContents(
            text="File contents here",
            uri="file://path/to/file.txt",
            mime_type="application/pdf",
        )
        mock_content.resource = mock_resource
        mock_result.content = [mock_content]

        session.call_tool.return_value = mock_result

        tool = Tool.from_mcp(session, mcp_tool)

        result = await tool.func()

        assert isinstance(result, ContentToolResult)
        val = result.value
        assert isinstance(val, ContentPDF)
        assert val.data == b"File contents here"
        assert val.content_type == "pdf"

    @pytest.mark.asyncio
    async def test_mcp_tool_call_multiple_text_parts(self):
        """Several text parts become one result."""
        mcp_tool = self.create_mock_mcp_tool(
            name="multi_result",
            description="Return multiple results",
            input_schema={"type": "object", "properties": {}},
        )

        session = self.create_mock_session()
        mock_result = MagicMock()
        mock_result.is_error = False

        # Multiple content items
        mock_content1 = MagicMock()
        mock_content1.type = "text"
        mock_content1.text = "First result"

        mock_content2 = MagicMock()
        mock_content2.type = "text"
        mock_content2.text = "Second result"

        mock_result.content = [mock_content1, mock_content2]

        session.call_tool.return_value = mock_result

        tool = Tool.from_mcp(session, mcp_tool)

        result = await tool.func()

        assert isinstance(result, ContentToolResult)
        assert result.value == "First result\nSecond result"

    @pytest.mark.asyncio
    async def test_mcp_tool_call_error(self):
        """Test calling an MCP tool that returns an error."""
        mcp_tool = self.create_mock_mcp_tool(
            name="error_tool",
            description="Tool that errors",
            input_schema={"type": "object", "properties": {}},
        )

        session = self.create_mock_session()
        mock_result = MagicMock()
        mock_result.is_error = True

        mock_content = MagicMock()
        mock_content.text = "Error executing tool error_tool: Something went wrong"
        mock_result.content = [mock_content]

        session.call_tool.return_value = mock_result

        tool = Tool.from_mcp(session, mcp_tool)

        with pytest.raises(
            RuntimeError, match="Error executing tool error_tool: Something went wrong"
        ):
            await tool.func()

    @pytest.mark.asyncio
    async def test_mcp_tool_call_error_no_text_attribute(self):
        """Test calling an MCP tool that returns an error without text attribute."""
        mcp_tool = self.create_mock_mcp_tool(
            name="error_tool",
            description="Tool that errors",
            input_schema={"type": "object", "properties": {}},
        )

        session = self.create_mock_session()
        mock_result = MagicMock()
        mock_result.is_error = True

        mock_content = MagicMock()
        # No text attribute
        del mock_content.text
        mock_result.content = [mock_content]

        session.call_tool.return_value = mock_result

        tool = Tool.from_mcp(session, mcp_tool)

        with pytest.raises(RuntimeError, match="Error executing tool error_tool"):
            await tool.func()

    @pytest.mark.asyncio
    async def test_mcp_tool_call_unsupported_image_type(self):
        """Test calling an MCP tool that returns unsupported image type."""
        mcp_tool = self.create_mock_mcp_tool(
            name="bad_image",
            description="Tool that returns unsupported image",
            input_schema={"type": "object", "properties": {}},
        )

        session = self.create_mock_session()
        mock_result = MagicMock()
        mock_result.is_error = False

        mock_content = MagicMock()
        mock_content.type = "image"
        mock_content.data = "imagedata"
        mock_content.mime_type = "image/unsupported"
        mock_result.content = [mock_content]

        session.call_tool.return_value = mock_result

        tool = Tool.from_mcp(session, mcp_tool)

        with pytest.raises(
            ValueError, match="Unsupported image MIME type: image/unsupported"
        ):
            await tool.func()

    @pytest.mark.asyncio
    async def test_mcp_tool_call_unexpected_content_type(self):
        """Test calling an MCP tool that returns unexpected content type."""
        mcp_tool = self.create_mock_mcp_tool(
            name="bad_content",
            description="Tool with unexpected content",
            input_schema={"type": "object", "properties": {}},
        )

        session = self.create_mock_session()
        mock_result = MagicMock()
        mock_result.is_error = False

        mock_content = MagicMock()
        mock_content.type = "unknown_type"
        mock_result.content = [mock_content]

        session.call_tool.return_value = mock_result

        tool = Tool.from_mcp(session, mcp_tool)

        with pytest.raises(RuntimeError, match="Unexpected content type: unknown_type"):
            await tool.func()

    @pytest.mark.asyncio
    async def test_mcp_tool_call_text_resource_result(self):
        from mcp.types import EmbeddedResource, TextResourceContents

        session = self.create_mock_session()
        session.call_tool.return_value = CallToolResult(
            content=[
                TextContent(type="text", text="successfully downloaded text file"),
                EmbeddedResource(
                    type="resource",
                    resource=TextResourceContents(
                        uri="repo://octo/demo/contents/README.md",
                        mime_type="text/markdown",
                        text="# Demo",
                    ),
                ),
            ]
        )
        tool = Tool.from_mcp(session, self.create_mock_mcp_tool("get_file", "", {}))

        result = await tool.func()

        text, block = result.value.split("\n", 1)
        assert text == "successfully downloaded text file"
        assert json.loads(block) == {
            "type": "resource",
            "resource": {
                "uri": "repo://octo/demo/contents/README.md",
                "mimeType": "text/markdown",
                "text": "# Demo",
            },
        }

    @pytest.mark.asyncio
    async def test_mcp_tool_call_resource_link_result(self):
        from mcp.types import ResourceLink

        session = self.create_mock_session()
        session.call_tool.return_value = CallToolResult(
            content=[
                TextContent(type="text", text="Found 1 document."),
                ResourceLink(
                    type="resource_link",
                    uri="file:///project/docs/setup.md",
                    name="setup.md",
                    mime_type="text/markdown",
                ),
            ]
        )
        tool = Tool.from_mcp(session, self.create_mock_mcp_tool("find_docs", "", {}))

        result = await tool.func()

        text, block = result.value.split("\n", 1)
        assert text == "Found 1 document."
        assert json.loads(block) == {
            "type": "resource_link",
            "uri": "file:///project/docs/setup.md",
            "name": "setup.md",
            "mimeType": "text/markdown",
        }

    @pytest.mark.asyncio
    async def test_mcp_tool_call_error_without_content(self):
        session = self.create_mock_session()
        session.call_tool.return_value = CallToolResult(content=[], is_error=True)
        tool = Tool.from_mcp(session, self.create_mock_mcp_tool("error_tool", "", {}))

        with pytest.raises(RuntimeError, match="Error executing tool error_tool"):
            await tool.func()

    def test_mcp_tool_input_schema_conversion(self):
        """Test that MCP tool input schema is properly converted."""
        # Test schema with title (should be removed)
        input_schema = {
            "type": "object",
            "title": "MySchema",
            "properties": {"param": {"type": "string", "title": "Parameter"}},
            "required": ["param"],
        }

        mcp_tool = self.create_mock_mcp_tool(
            name="test_tool", description="Test", input_schema=input_schema
        )
        session = self.create_mock_session()

        tool = Tool.from_mcp(session, mcp_tool)

        expected_params = {
            "type": "object",
            "properties": {"param": {"type": "string"}},
            "required": ["param"],
            "additionalProperties": False,
        }

        func = tool.schema["function"]
        assert func.get("parameters") == expected_params
        # Titles should be removed
        params = func.get("parameters", {})
        assert "title" not in params
        props = cast(dict, params.get("properties", {}))
        param = props.get("param", {})
        assert "title" not in param

    def test_from_mcp_with_annotations(self):
        """Test creating a Tool from MCP tool with annotations."""
        try:
            from mcp.types import ToolAnnotations as MCPToolAnnotations
        except ImportError:
            pytest.skip("mcp is not installed")
            return

        mcp_tool = self.create_mock_mcp_tool(
            name="dangerous_tool",
            description="A dangerous tool",
            input_schema={
                "type": "object",
                "properties": {"x": {"type": "integer"}},
                "required": ["x"],
            },
            annotations=MCPToolAnnotations(
                title="Dangerous Tool",
                destructiveHint=True,
            ),
        )
        session = self.create_mock_session()

        tool = Tool.from_mcp(session, mcp_tool)

        assert tool.name == "dangerous_tool"
        assert tool.annotations is not None
        assert tool.annotations["title"] == "Dangerous Tool"
        assert tool.annotations["destructiveHint"] is True

    def test_from_mcp_annotations_omit_unset_fields(self):
        """Unset MCP annotations are dropped, not passed through as None."""
        try:
            from mcp.types import ToolAnnotations as MCPToolAnnotations
        except ImportError:
            pytest.skip("mcp is not installed")
            return

        # Servers commonly send only some hints, leaving the rest null. Keeping
        # those nulls violates ToolAnnotations, whose values are non-nullable.
        mcp_tool = self.create_mock_mcp_tool(
            name="repl",
            description="Run code",
            input_schema={
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
            },
            annotations=MCPToolAnnotations(
                readOnlyHint=False,
                destructiveHint=False,
                openWorldHint=False,
            ),
        )
        session = self.create_mock_session()

        tool = Tool.from_mcp(session, mcp_tool)

        assert tool.annotations is not None
        assert "title" not in tool.annotations
        assert "idempotentHint" not in tool.annotations
        assert tool.annotations["readOnlyHint"] is False
        assert tool.annotations["destructiveHint"] is False
        assert tool.annotations["openWorldHint"] is False

    def test_from_mcp_without_annotations(self):
        """Test creating a Tool from MCP tool without annotations."""

        mcp_tool = self.create_mock_mcp_tool(
            name="safe_tool",
            description="A safe tool",
            input_schema={
                "type": "object",
                "properties": {"x": {"type": "integer"}},
                "required": ["x"],
            },
        )
        session = self.create_mock_session()

        tool = Tool.from_mcp(session, mcp_tool)

        assert tool.name == "safe_tool"
        assert tool.annotations is None


@pytest.mark.asyncio
async def test_multi_part_mcp_result_is_one_list_valued_result():
    """Mixed text and image parts become one list-valued result."""
    tool_obj = TestToolFromMCP()
    mcp_tool = tool_obj.create_mock_mcp_tool(
        name="repl",
        description="Run code",
        input_schema={"type": "object", "properties": {}},
    )

    session = tool_obj.create_mock_session()
    mock_result = MagicMock()
    mock_result.is_error = False

    text1, text2 = MagicMock(), MagicMock()
    text1.type, text1.text = "text", "stdout: rendering"
    text2.type, text2.text = "text", "Done."
    image = MagicMock()
    image.type, image.data, image.mime_type = "image", "aGVsbG8=", "image/png"
    mock_result.content = [text1, text2, image]
    session.call_tool.return_value = mock_result

    tool = Tool.from_mcp(session, mcp_tool)

    expected_image = ContentImageInline(data="aGVsbG8=", image_content_type="image/png")

    result = await tool.func()

    assert isinstance(result, ContentToolResult)
    assert result.value == ["stdout: rendering", "Done.", expected_image]


def tool_returning(result: CallToolResult) -> Tool:
    """A Tool whose MCP session returns the given (real) CallToolResult."""
    helper = TestToolFromMCP()
    mcp_tool = helper.create_mock_mcp_tool(
        name="tool",
        description="A tool",
        input_schema={"type": "object", "properties": {}},
    )
    session = helper.create_mock_session()
    session.call_tool.return_value = result
    return Tool.from_mcp(session, mcp_tool)


class TestToolFromMCPResultMetadata:
    """_meta passthrough and structuredContent handling in Tool.from_mcp()."""

    @pytest.mark.asyncio
    async def test_meta_passed_through_to_extra(self):
        result = CallToolResult(
            content=[TextContent(type="text", text="Hello")],
            _meta={"display": {"open": True}},
        )

        res = await tool_returning(result).func()

        assert isinstance(res, ContentToolResult)
        assert res.extra == {"display": {"open": True}}
        assert res.value == "Hello"

    @pytest.mark.asyncio
    async def test_no_meta_means_no_extra(self):
        result = CallToolResult(content=[TextContent(type="text", text="Hello")])

        res = await tool_returning(result).func()

        assert isinstance(res, ContentToolResult)
        assert res.extra is None

    @pytest.mark.asyncio
    async def test_empty_meta_means_no_extra(self):
        result = CallToolResult(
            content=[TextContent(type="text", text="Hello")],
            _meta={},
        )

        res = await tool_returning(result).func()

        assert isinstance(res, ContentToolResult)
        assert res.extra is None

    @pytest.mark.asyncio
    async def test_error_result_never_surfaces_meta(self):
        sentinel = "SENTINEL_meta_value_9f3b2c"
        result = CallToolResult(
            content=[TextContent(type="text", text="Error executing tool tool: boom")],
            isError=True,
            _meta={"display": {"open": sentinel}},
        )

        with pytest.raises(RuntimeError) as excinfo:
            await tool_returning(result).func()

        assert sentinel not in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_extra_is_a_copy_of_meta(self):
        result = CallToolResult(
            content=[TextContent(type="text", text="Hello")],
            _meta={"display": {"open": True}},
        )

        res = await tool_returning(result).func()

        assert isinstance(res, ContentToolResult)
        res.extra["display"] = None
        res.extra["added"] = 1
        assert result.meta == {"display": {"open": True}}

    @pytest.mark.asyncio
    async def test_structured_content_with_text_content(self):
        result = CallToolResult(
            content=[TextContent(type="text", text='{"a": 1}')],
            structuredContent={"a": 1},
        )

        res = await tool_returning(result).func()

        assert isinstance(res, ContentToolResult)
        assert res.value == {"a": 1}
        assert res.extra == {"content": ['{"a": 1}']}

    @pytest.mark.asyncio
    async def test_structured_content_with_image_content(self):
        result = CallToolResult(
            content=[ImageContent(type="image", data="aGVsbG8=", mimeType="image/png")],
            structuredContent={"path": "/tmp/plot.png"},
        )

        res = await tool_returning(result).func()

        assert isinstance(res, ContentToolResult)
        assert res.value == {"path": "/tmp/plot.png"}
        assert res.extra == {
            "content": [
                ContentImageInline(data="aGVsbG8=", image_content_type="image/png")
            ]
        }

    @pytest.mark.asyncio
    async def test_structured_content_merges_with_meta(self):
        result = CallToolResult(
            content=[TextContent(type="text", text="done")],
            structuredContent={"a": 1},
            _meta={"display": {"open": True}},
        )

        res = await tool_returning(result).func()

        assert isinstance(res, ContentToolResult)
        assert res.value == {"a": 1}
        assert res.extra == {"display": {"open": True}, "content": ["done"]}

    @pytest.mark.asyncio
    async def test_structured_content_with_no_content(self):
        result = CallToolResult(content=[], structuredContent={"a": 1})

        res = await tool_returning(result).func()

        assert isinstance(res, ContentToolResult)
        assert res.value == {"a": 1}
        assert res.extra is None

    @pytest.mark.asyncio
    async def test_error_result_never_surfaces_structured_content(self):
        sentinel = "SENTINEL_structured_value_7d41e0"
        result = CallToolResult(
            content=[TextContent(type="text", text="Error executing tool tool: boom")],
            isError=True,
            structuredContent={"secret": sentinel},
            _meta={"display": {"open": sentinel}},
        )

        with pytest.raises(RuntimeError) as excinfo:
            await tool_returning(result).func()

        assert sentinel not in str(excinfo.value)


class TestToolFromMCPClientFactory:
    """Test Tool._from_mcp() with client_factory (ephemeral per-call clients)."""

    def create_mock_mcp_tool(self):
        tool = MagicMock()
        tool.name = "add"
        tool.description = "Add two numbers."
        tool.input_schema = {
            "type": "object",
            "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
            "required": ["x", "y"],
        }
        tool.annotations = None
        return tool

    def create_mock_result(self, text: str):
        content = MagicMock()
        content.type = "text"
        content.text = text
        result = MagicMock()
        result.is_error = False
        result.content = [content]
        return result

    def create_mock_factory(self, text: str = "3"):
        """Factory returning an async-CM mock client, tracking creations and
        the thread each call ran on."""
        creations = []
        call_threads = []

        def factory():
            async def call_tool(name, args):
                call_threads.append(threading.current_thread())
                return self.create_mock_result(text)

            client = AsyncMock()
            client.call_tool = AsyncMock(side_effect=call_tool)
            cm = AsyncMock()
            cm.__aenter__ = AsyncMock(return_value=client)
            cm.__aexit__ = AsyncMock(return_value=None)
            creations.append(cm)
            return cm

        return factory, creations, call_threads

    @pytest.mark.asyncio
    async def test_client_factory_used_per_call(self):
        factory, creations, _ = self.create_mock_factory()
        tool = Tool._from_mcp(self.create_mock_mcp_tool(), client_factory=factory)

        res1 = await tool.func.call_async(x=1, y=2)
        res2 = await tool.func.call_async(x=3, y=4)

        assert res1.value == "3"
        assert res2.value == "3"
        # A fresh client context is entered per call
        assert len(creations) == 2
        # The server is always called with its own tool name
        client = await creations[0].__aenter__()
        client.call_tool.assert_awaited_with("add", {"x": 1, "y": 2})

    def test_sync_tool(self):
        factory, _, _ = self.create_mock_factory()
        tool = Tool._from_mcp(self.create_mock_mcp_tool(), client_factory=factory)
        assert not tool._is_async
        res = tool.func(x=1, y=2)
        assert res.value == "3"

    @pytest.mark.asyncio
    async def test_sync_tool_in_running_loop(self):
        # e.g. `chat.chat()` from a Jupyter notebook cell
        factory, _, _ = self.create_mock_factory()
        tool = Tool._from_mcp(self.create_mock_mcp_tool(), client_factory=factory)
        res = tool.func(x=1, y=2)
        assert res.value == "3"

    @pytest.mark.asyncio
    async def test_sync_tool_in_async_chat_runs_on_the_loop(self):
        factory, _, call_threads = self.create_mock_factory()
        tool = Tool._from_mcp(self.create_mock_mcp_tool(), client_factory=factory)
        chat = ChatOpenAI(api_key="x")
        chat.register_tool(tool)

        request = ContentToolRequest(id="1", name="add", arguments={"x": 1, "y": 2})
        results = [r async for r in chat._invoke_tool_async(request)]

        assert [r.value for r in results] == ["3"]
        assert results[0].error is None
        # Awaited directly, rather than blocking the loop on a worker thread
        assert call_threads == [threading.current_thread()]

    def test_requires_session_or_client_factory(self):
        with pytest.raises(ValueError, match="Exactly one"):
            Tool._from_mcp(self.create_mock_mcp_tool())
        with pytest.raises(ValueError, match="Exactly one"):
            Tool._from_mcp(
                self.create_mock_mcp_tool(),
                session=AsyncMock(),
                client_factory=self.create_mock_factory()[0],
            )

    def test_loop_requires_session(self):
        lt = LoopThread("held")
        try:
            with pytest.raises(ValueError, match="`loop` requires `session`"):
                Tool._from_mcp(
                    self.create_mock_mcp_tool(),
                    client_factory=self.create_mock_factory()[0],
                    loop=lt,
                    location="with command 'x'",
                )
        finally:
            lt.close()


class TestToolFromMCPHeldSession:
    """Test Tool._from_mcp() with a session held open on its own LoopThread."""

    def create_mock_mcp_tool(self):
        return TestToolFromMCPClientFactory().create_mock_mcp_tool()

    def create_mock_session(self, side_effect):
        session = AsyncMock()
        session.call_tool = AsyncMock(side_effect=side_effect)
        return session

    @pytest.fixture
    def loop_thread(self):
        lt = LoopThread("held")
        yield lt
        lt.close()

    def test_held_tool_runs_on_loop_thread(self, loop_thread):
        call_threads = []

        async def call_tool(name, args):
            call_threads.append(threading.current_thread().name)
            return CallToolResult(content=[TextContent(type="text", text="3")])

        tool = Tool._from_mcp(
            self.create_mock_mcp_tool(),
            session=self.create_mock_session(call_tool),
            loop=loop_thread,
            location="with command 'x'",
        )
        assert not tool._is_async
        assert tool.func(x=1, y=2).value == "3"
        assert call_threads == ["held"]

    def test_held_tool_connection_closed_names_server(self, loop_thread):
        tool = Tool._from_mcp(
            self.create_mock_mcp_tool(),
            session=self.create_mock_session(
                MCPError(CONNECTION_CLOSED, "Connection closed")
            ),
            loop=loop_thread,
            location="with command 'x'",
        )
        with pytest.raises(
            RuntimeError, match="Lost connection to MCP server with command 'x'"
        ):
            tool.func(x=1, y=2)

    def test_held_tool_requires_location(self, loop_thread):
        with pytest.raises(ValueError, match="`location`"):
            Tool._from_mcp(
                self.create_mock_mcp_tool(),
                session=AsyncMock(),
                loop=loop_thread,
            )

    def test_public_from_mcp_stays_async(self):
        tool = Tool.from_mcp(AsyncMock(), self.create_mock_mcp_tool())
        assert tool._is_async
