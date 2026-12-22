"""Tests for `tool_mcp_connector()`, where the provider runs a server's tools."""

import json
import warnings
from typing import Any, Sequence, cast

import pytest
from anthropic.types import (
    Message,
    RawContentBlockDeltaEvent,
    RawContentBlockStartEvent,
    RawContentBlockStopEvent,
)
from chatlas import (
    AssistantTurn,
    Chat,
    ChatAnthropic,
    ChatBedrockAnthropic,
    ChatGoogle,
    ChatOpenAI,
    ChatOpenAICompletions,
    Round,
    Turn,
    UserTurn,
    parallel_chat,
    tool_mcp_connector,
    tool_web_search,
)
from chatlas._batch_job import BatchJob, batch_tool_config
from chatlas._content import (
    Content,
    ContentText,
    ContentToolRequest,
    create_content,
    is_local_tool_request,
)
from chatlas._model import Model
from chatlas._otel import otel_tool_definitions
from chatlas._provider_anthropic import AnthropicProvider
from chatlas._provider_bedrock import BedrockMessagesProvider, BedrockResponsesProvider
from chatlas._provider_openai import OpenAIProvider, openai_mcp_contents
from chatlas._provider_openai_azure import OpenAIAzureProvider
from chatlas._provider_posit import PositAnthropicProvider
from chatlas._tools_builtin import ToolMCPConnector
from chatlas._turn import (
    complete_dangling_tool_requests,
    normalize_turns_for_provider,
)
from chatlas.types import (
    ContentMCPListTools,
    ContentMCPToolRequest,
    ContentMCPToolResult,
    ContentUploaded,
)
from openai.types.responses import Response
from openai.types.responses.response_output_item import McpCall

from .test_echo_display import EchoProvider

URL = "https://mcp.deepwiki.com/mcp"
MODEL = Model("a-model")


def connector(**kwargs: Any) -> ToolMCPConnector:
    return tool_mcp_connector(url=URL, name="deepwiki", **kwargs)


def mcp_contents(name: str = "add") -> list[Content]:
    request = ContentMCPToolRequest(
        id="mcp_1", name=name, arguments={"x": 1}, server_name="deepwiki"
    )
    return [
        ContentMCPListTools(server_name="deepwiki", tools=[name]),
        request,
        ContentMCPToolResult(value="2", request=request),
    ]


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------


def test_openai_definition():
    base = {
        "type": "mcp",
        "server_label": "deepwiki",
        "server_url": URL,
        "require_approval": "never",
    }
    assert connector().get_definition("openai") == base
    tool = connector(credentials=lambda: "tok", include_tools=["a"])
    assert tool.get_definition("openai") == {
        **base,
        "authorization": "tok",
        "allowed_tools": ["a"],
    }


def test_anthropic_definition():
    base = {"type": "mcp_toolset", "mcp_server_name": "deepwiki"}
    server = {"type": "url", "url": URL, "name": "deepwiki"}
    assert connector().get_definition("anthropic") == base
    assert connector().anthropic_server() == server

    tool = connector(credentials=lambda: "tok", include_tools=["a"])
    assert tool.get_definition("anthropic") == {
        **base,
        "default_config": {"enabled": False},
        "configs": {"a": {"enabled": True}},
    }
    assert tool.anthropic_server() == {**server, "authorization_token": "tok"}


def test_credentials_called_per_request():
    tokens = iter(["one", "two"])
    tool = connector(credentials=lambda: next(tokens))
    assert tool.get_definition("openai").get("authorization") == "one"
    assert tool.get_definition("openai").get("authorization") == "two"


def test_token_not_stored():
    tool = connector(credentials=lambda: "secret-token")
    tool.get_definition("openai")
    tool.anthropic_server()
    assert "secret-token" not in str(vars(tool))

    definitions = otel_tool_definitions(ChatOpenAI().provider, MODEL, {"x": tool})
    assert "secret-token" not in str(definitions)


@pytest.mark.parametrize(
    "chat_fun",
    [
        ChatGoogle,
        ChatOpenAICompletions,
        lambda: ChatBedrockAnthropic(aws_region="us-east-1"),
    ],
    ids=["ChatGoogle", "ChatOpenAICompletions", "ChatBedrockAnthropic"],
)
def test_unsupported_chats(chat_fun):
    with pytest.raises(ValueError, match="not supported"):
        chat_fun().register_tool(connector())


@pytest.mark.parametrize(
    "provider",
    [
        OpenAIAzureProvider,
        PositAnthropicProvider,
        BedrockResponsesProvider,
        BedrockMessagesProvider,
    ],
)
def test_unverified_subclasses_opt_out(provider):
    assert ToolMCPConnector not in provider.supported_builtin_tools


# ---------------------------------------------------------------------------
# Content and the tool loop
# ---------------------------------------------------------------------------


def test_content_round_trip():
    request = ContentMCPToolRequest(
        id="1", name="f", arguments={}, server_name="s", extra={"type": "mcp_call"}
    )
    contents = [
        request,
        ContentMCPToolResult(value="x", request=request),
        ContentMCPToolResult(value=None, error=Exception("no"), request=request),
        ContentMCPListTools(server_name="s", tools=["f"]),
    ]
    for x in contents:
        data = x.model_dump(mode="json")
        restored = create_content(data)
        assert type(restored) is type(x)
        assert restored.model_dump(mode="json") == data

    turn = AssistantTurn(contents)
    restored_turn = Turn.model_validate_json(turn.model_dump_json())
    assert [type(x) for x in restored_turn.contents] == [type(x) for x in contents]
    result = restored_turn.contents[1]
    assert isinstance(result, ContentMCPToolResult)
    assert result.request == request


class CountingProvider(EchoProvider):
    n_requests = 0

    def _next_response(self) -> list[Content]:
        self.n_requests += 1
        return super()._next_response()


def scripted_chat(contents: Sequence[Content]) -> tuple[Chat, CountingProvider]:
    provider = CountingProvider([contents])
    return Chat(provider=provider, model=MODEL), provider


def register_add(chat: Chat) -> list[str]:
    called: list[str] = []

    def add(x: int) -> int:
        """Add"""
        called.append("add")
        return x

    chat.register_tool(add)
    chat.on_tool_request(lambda x: called.append("callback"))
    return called


@pytest.mark.parametrize("stream", [True, False])
def test_local_tool_with_same_name_not_run(stream):
    chat, provider = scripted_chat([*mcp_contents(), ContentText(text="done")])
    called = register_add(chat)
    chat.chat("hi", echo="none", stream=stream)
    assert called == []
    assert provider.n_requests == 1


@pytest.mark.asyncio
async def test_local_tool_with_same_name_not_run_async():
    chat, provider = scripted_chat([*mcp_contents(), ContentText(text="done")])
    called = register_add(chat)
    await (await chat.chat_async("hi", echo="none")).get_content()
    assert called == []
    assert provider.n_requests == 1


@pytest.mark.asyncio
async def test_local_tool_with_same_name_not_run_parallel():
    chat, _ = scripted_chat([*mcp_contents(), ContentText(text="done")])
    called = register_add(chat)
    (res,) = await parallel_chat(chat, ["hi"])
    assert isinstance(res, Chat)
    assert called == []
    assert len(res.get_turns()) == 2


def test_not_dangling():
    turns = [UserTurn("hi"), AssistantTurn(mcp_contents())]
    assert complete_dangling_tool_requests(turns) == []
    assert Round(input=[turns[0]], response=[turns[1]]).complete
    assert is_local_tool_request(ContentToolRequest(id="1", name="f", arguments={}))


def test_dropped_for_unsupported_provider():
    turns = [
        UserTurn("hi"),
        AssistantTurn([*mcp_contents(), ContentText(text="done")]),
        UserTurn("hi"),
        AssistantTurn(mcp_contents()),
    ]
    res = normalize_turns_for_provider(turns, ChatOpenAICompletions().provider)
    assert res[1].contents == [ContentText(text="done")]
    assert len(res[3].contents) == 1
    assert isinstance(res[3].contents[0], ContentText)
    assert [len(x.contents) for x in turns] == [1, 4, 1, 3]


@pytest.mark.parametrize("chat_fun", [ChatOpenAI, ChatAnthropic])
def test_kept_for_supported_provider(chat_fun):
    turns = [UserTurn("hi"), AssistantTurn(mcp_contents())]
    res = normalize_turns_for_provider(turns, chat_fun().provider)
    assert res[1].contents == turns[1].contents


def test_streamed_once():
    # The provider doesn't stream the list of tools
    chat, _ = scripted_chat([*mcp_contents()[1:], ContentText(text="done")])
    chunks = list(chat.stream("hi", content="all"))
    assert [type(x) for x in chunks] == [
        ContentMCPToolRequest,
        ContentMCPToolResult,
        str,
    ]


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("echo,n", [("text", 0), ("output", 1), ("all", 1)])
def test_echo(monkeypatch, stream, echo, n):
    contents = mcp_contents()[1:] if stream else mcp_contents()
    chat, _ = scripted_chat([*contents, ContentText(text="done")])
    shown: list[object] = []
    monkeypatch.setattr(chat, "_echo_content", shown.append)
    chat.chat("hi", echo=echo, stream=stream)
    counts = [
        sum(isinstance(x, cls) for x in shown)
        for cls in (ContentMCPToolRequest, ContentMCPToolResult, ContentMCPListTools)
    ]
    assert counts == [n, n, 0]


def test_inspect_export():
    pytest.importorskip("inspect_ai")
    from inspect_ai.model import ChatMessageAssistant

    turn = AssistantTurn([*mcp_contents(), ContentText(text="done")])
    (msg,) = turn.to_inspect_messages()
    assert isinstance(msg, ChatMessageAssistant)
    assert not msg.tool_calls
    assert "add(x=1)" in msg.text and "done" in msg.text


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------


def openai_call(**kwargs: Any) -> dict[str, Any]:
    return {
        "id": "mcp_1",
        "type": "mcp_call",
        "name": "ask",
        "arguments": '{"q": "hi"}',
        "server_label": "deepwiki",
        "output": "answer",
        "error": None,
        "status": "completed",
        **kwargs,
    }


OPENAI_LIST = {
    "id": "mcpl_1",
    "type": "mcp_list_tools",
    "server_label": "deepwiki",
    "tools": [{"name": "ask", "input_schema": {}}],
}


def openai_turn(*output: dict[str, Any]) -> AssistantTurn:
    completion = Response.construct(status="completed", output=list(output))
    return OpenAIProvider._response_as_turn(completion, has_data_model=False)


def test_openai_mcp_call():
    request, result = openai_mcp_contents(McpCall.construct(**openai_call()))
    assert request.arguments == {"q": "hi"}
    assert request.server_name == "deepwiki"
    assert result.id == request.id == "mcp_1"
    assert result.value == "answer"
    assert result.error is None


@pytest.mark.parametrize(
    "error,message",
    [
        ("boom", "boom"),
        ({"type": "mcp_protocol_error", "code": 1, "message": "boom"}, "boom"),
        (
            {
                "type": "mcp_tool_execution_error",
                "content": [{"type": "text", "text": "boom"}],
            },
            "boom",
        ),
    ],
)
def test_openai_tool_error(error, message):
    item = McpCall.construct(**openai_call(output=None, error=error))
    _, result = openai_mcp_contents(item)
    assert str(result.error) == message


def test_openai_replay():
    provider = ChatOpenAI().provider
    assert isinstance(provider, OpenAIProvider)
    turn = openai_turn(OPENAI_LIST, openai_call())
    inputs = cast(list[dict[str, Any]], provider._turns_as_inputs([turn]))
    assert [x["type"] for x in inputs] == ["mcp_list_tools", "mcp_call"]
    assert inputs[1]["output"] == "answer"

    assert provider._turns_as_inputs([anthropic_turn(*ANTHROPIC_BLOCKS)]) == []


def test_openai_approval_request():
    with pytest.raises(ValueError, match="approval"):
        openai_turn(
            {
                "id": "1",
                "type": "mcp_approval_request",
                "name": "ask",
                "arguments": "{}",
                "server_label": "deepwiki",
            }
        )


def test_openai_finish_reason():
    assert openai_turn(OPENAI_LIST, openai_call()).finish_reason == "success"


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------

ANTHROPIC_BLOCKS: tuple[dict[str, Any], ...] = (
    {
        "type": "mcp_tool_use",
        "id": "mcptoolu_1",
        "name": "ask",
        "server_name": "deepwiki",
        "input": {"q": "hi"},
    },
    {
        "type": "mcp_tool_result",
        "tool_use_id": "mcptoolu_1",
        "is_error": False,
        "content": [{"type": "text", "text": "answer"}],
    },
)
MCP_BETA = "mcp-client-2025-11-20"
FILES_BETA = "files-api-2025-04-14"


def anthropic_provider(**kwargs: Any) -> AnthropicProvider:
    provider = ChatAnthropic(**kwargs).provider
    assert isinstance(provider, AnthropicProvider)
    return provider


def anthropic_message(*blocks: dict[str, Any]) -> Message:
    return Message.construct(
        id="msg_1",
        role="assistant",
        type="message",
        model="claude",
        stop_reason="end_turn",
        stop_sequence=None,
        usage={"input_tokens": 1, "output_tokens": 1},
        content=list(blocks),
    )


def anthropic_turn(*blocks: dict[str, Any]) -> AssistantTurn:
    return anthropic_provider()._as_turn(anthropic_message(*blocks))


def anthropic_args(
    turns: list[Turn], *tools: ToolMCPConnector, provider=None, **kwargs: Any
) -> dict[str, Any]:
    args = (provider or anthropic_provider())._chat_perform_args(
        stream=False,
        turns=turns,
        tools={x.name: x for x in tools},
        kwargs=cast(Any, kwargs),
        model=MODEL,
    )
    return cast(dict[str, Any], args)


def betas(args: dict[str, Any]) -> list[str]:
    return args["extra_headers"]["anthropic-beta"].split(",")


UPLOADED = ContentUploaded(id="file_1", mime_type="image/png", provider="anthropic")


def test_anthropic_request_args():
    args = anthropic_args(
        [UserTurn(["hi", UPLOADED])],
        connector(credentials=lambda: "tok"),
        extra_body={"top_k": 1},
    )
    assert args["extra_body"] == {
        "top_k": 1,
        "mcp_servers": [
            {
                "type": "url",
                "url": URL,
                "name": "deepwiki",
                "authorization_token": "tok",
            }
        ],
    }
    assert betas(args) == [FILES_BETA, MCP_BETA]


def test_anthropic_keeps_other_betas():
    # `tool_web_fetch()` tells users to set this on the client
    provider = anthropic_provider(
        kwargs={"default_headers": {"Anthropic-Beta": "web-fetch-2025-09-10"}}
    )
    args = anthropic_args(
        [UserTurn("hi")],
        connector(),
        provider=provider,
        extra_headers={"anthropic-beta": f"other,{MCP_BETA}"},
    )
    assert betas(args) == ["web-fetch-2025-09-10", "other", MCP_BETA]


def test_anthropic_header_for_history_only():
    args = anthropic_args(
        [UserTurn("hi"), anthropic_turn(*ANTHROPIC_BLOCKS), UserTurn("hi")]
    )
    assert betas(args) == [MCP_BETA]
    assert "extra_body" not in args
    assert "extra_headers" not in anthropic_args([UserTurn("hi")])


def test_anthropic_streamed_input_parsed():
    provider = anthropic_provider()
    completion = anthropic_message()
    contents: list[Content] = []

    def send(chunk: Any):
        provider.stream_merge_chunks(completion, chunk)
        contents.extend(provider.stream_content(chunk, completion))

    use, result = ANTHROPIC_BLOCKS
    for i, block in enumerate([{**use, "input": {}}, result]):
        send(
            RawContentBlockStartEvent.construct(
                type="content_block_start", index=i, content_block=block
            )
        )
        if i == 0:
            for part in ('{"q":', ' "hi"}'):
                send(
                    RawContentBlockDeltaEvent.construct(
                        type="content_block_delta",
                        index=i,
                        delta={"type": "input_json_delta", "partial_json": part},
                    )
                )
        send(RawContentBlockStopEvent.construct(type="content_block_stop", index=i))

    request, res = contents
    assert isinstance(request, ContentMCPToolRequest)
    assert request.arguments == {"q": "hi"}
    assert isinstance(res, ContentMCPToolResult)
    assert res.value == "answer"
    assert res.arguments == {"q": "hi"}
    assert provider.stream_turn(completion, False).contents == contents


def test_anthropic_replay():
    provider = anthropic_provider()
    turn = anthropic_turn(*ANTHROPIC_BLOCKS)
    restored = Turn.model_validate_json(turn.model_dump_json())
    for x in (turn, restored):
        (message,) = provider._as_message_params([x])
        content = cast(list[dict[str, Any]], message["content"])
        content[-1].pop("cache_control")
        assert content == list(ANTHROPIC_BLOCKS)

    (message,) = provider._as_message_params([openai_turn(OPENAI_LIST, openai_call())])
    assert cast(Any, message)["content"][0]["type"] == "text"


ANTHROPIC_IMAGE_BLOCKS: tuple[dict[str, Any], ...] = (
    {
        "type": "mcp_tool_use",
        "id": "mcptoolu_2",
        "name": "screenshot",
        "server_name": "deepwiki",
        "input": {},
    },
    {
        "type": "mcp_tool_result",
        "tool_use_id": "mcptoolu_2",
        "is_error": False,
        "content": [
            {"type": "text", "text": "a chart"},
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": "aGVsbG8=",
                },
            },
        ],
    },
)


def test_anthropic_replay_non_text_result():
    # A result mixing text with an image (or document) block is kept as-is
    # (see `mcp_result_value()`), not collapsed to its text like an all-text
    # result. Confirm that payload survives a JSON round trip and replay.
    provider = anthropic_provider()
    turn = anthropic_turn(*ANTHROPIC_IMAGE_BLOCKS)
    result = turn.contents[-1]
    assert isinstance(result, ContentMCPToolResult)
    assert result.value == ANTHROPIC_IMAGE_BLOCKS[1]["content"]

    restored = Turn.model_validate_json(turn.model_dump_json())
    for x in (turn, restored):
        (message,) = provider._as_message_params([x])
        content = cast(list[dict[str, Any]], message["content"])
        content[-1].pop("cache_control")
        assert content == list(ANTHROPIC_IMAGE_BLOCKS)


def test_anthropic_unpaired_request_dropped():
    turn = AssistantTurn(
        [
            *anthropic_turn(ANTHROPIC_BLOCKS[0]).contents,
            ContentText(text="Let me"),
        ]
    )
    args = anthropic_args([UserTurn("hi"), turn, UserTurn("hi")])
    assert args["messages"][1]["content"] == [{"type": "text", "text": "Let me"}]
    assert "extra_headers" not in args


def test_anthropic_tool_error():
    use, result = ANTHROPIC_BLOCKS
    content = anthropic_turn(use, {**result, "is_error": True}).contents[1]
    assert isinstance(content, ContentMCPToolResult)
    assert str(content.error) == "answer"


def test_anthropic_batch(monkeypatch):
    provider = anthropic_provider()
    sent: dict[str, Any] = {}

    class FakeBatch:
        def model_dump(self):
            return {}

    def create(**kwargs: Any):
        sent.update(kwargs)
        return FakeBatch()

    monkeypatch.setattr(provider._client.messages.batches, "create", create)
    provider.batch_submit(
        [[UserTurn(["hi", UPLOADED])], [UserTurn("hi")]],
        tools={"deepwiki": connector()},
        model=MODEL,
    )
    for request in sent["requests"]:
        assert request["params"]["mcp_servers"] == [connector().anthropic_server()]
    assert betas(sent) == [FILES_BETA, MCP_BETA]

    # Results are saved as JSON, then read back
    message = anthropic_message(*ANTHROPIC_BLOCKS, {"type": "text", "text": "done"})
    saved = json.loads(
        json.dumps(
            {
                "custom_id": "request-0",
                "result": {
                    "type": "succeeded",
                    "message": message.model_dump(warnings=False),
                },
            }
        )
    )
    turn = provider.batch_result_turn(saved)
    assert turn is not None
    assert [type(x) for x in turn.contents] == [
        ContentMCPToolRequest,
        ContentMCPToolResult,
        ContentText,
    ]


def test_batch_hash_ignores_credentials():
    def tools_hash(tool: Any) -> str:
        return BatchJob._hash([batch_tool_config(tool)])

    base = tools_hash(connector(credentials=lambda: "a"))
    assert base == tools_hash(connector(credentials=lambda: "b"))
    assert base != tools_hash(connector(include_tools=["a"]))
    assert base != tools_hash(tool_mcp_connector(url="https://x.y", name="deepwiki"))

    # So that existing state files still resume
    web = tool_web_search()
    assert batch_tool_config(web) == {"type": "ToolWebSearch", **vars(web)}


def test_anthropic_token_count():
    provider = anthropic_provider()
    with pytest.warns(UserWarning, match="MCP connector"):
        args = provider._token_count_args(
            [UserTurn("hi")], model=MODEL, tools={"x": connector()}, data_model=None
        )
    assert args["tools"] == []
    assert "mcp_servers" not in str(args)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        provider._token_count_args(
            [UserTurn("hi")], model=MODEL, tools={}, data_model=None
        )


# ---------------------------------------------------------------------------
# Real responses
# ---------------------------------------------------------------------------

QUESTION = (
    "Use your tools to answer in one sentence: what is the posit-dev/chatlas repo?"
)


@pytest.mark.vcr
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("chat_fun", [ChatOpenAI, ChatAnthropic])
def test_two_turns(chat_fun, stream):
    chat = chat_fun()
    chat.register_tool(connector(include_tools=["ask_wiki_question"]))
    chat.chat(QUESTION, echo="none", stream=stream)
    assert_mcp_turn(chat)

    chat.chat("Thanks! Reply with just 'ok'.", echo="none", stream=stream)
    turn = chat.get_last_turn()
    assert turn is not None
    assert "ok" in turn.text.lower()
    # The server's tools aren't listed again
    assert not any(isinstance(x, ContentMCPListTools) for x in turn.contents)


@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.parametrize("chat_fun", [ChatOpenAI, ChatAnthropic])
async def test_two_turns_async(chat_fun):
    chat = chat_fun()
    chat.register_tool(connector(include_tools=["ask_wiki_question"]))
    stream = await chat.stream_async(QUESTION, content="all")
    chunks = [x async for x in stream]
    assert any(isinstance(x, ContentMCPToolRequest) for x in chunks)
    assert any(isinstance(x, ContentMCPToolResult) for x in chunks)
    assert_mcp_turn(chat)

    res = await chat.chat_async("Thanks! Reply with just 'ok'.", echo="none")
    assert "ok" in (await res.get_content()).lower()


def assert_mcp_turn(chat: Chat) -> None:
    turn = chat.get_last_turn()
    assert turn is not None
    requests = [x for x in turn.contents if isinstance(x, ContentMCPToolRequest)]
    results = [x for x in turn.contents if isinstance(x, ContentMCPToolResult)]
    assert requests
    assert [x.id for x in requests] == [x.id for x in results]
    assert requests[0].name == "ask_wiki_question"
    assert requests[0].server_name == "deepwiki"
    assert all(x.error is None and x.value for x in results)
    assert "chatlas" in turn.text.lower()
