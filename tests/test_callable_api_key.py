from collections.abc import Iterator
from typing import Callable

import httpx2
import pytest
from chatlas import (
    Chat,
    ChatAnthropic,
    ChatAzureOpenAI,
    ChatAzureOpenAICompletions,
    ChatGoogle,
    ChatOpenAI,
    ChatOpenAICompletions,
    ChatPortkey,
)
from chatlas.types.anthropic import ChatClientArgs as ChatAnthropicClientArgs
from chatlas.types.openai import ChatAzureClientArgs, ChatClientArgs

AZURE_ARGS = {
    "endpoint": "https://example.openai.azure.com",
    "deployment_id": "test",
    "api_version": "2025-03-01-preview",
}


def chat_openai(api_key: Callable[[], str], client: ChatClientArgs) -> Chat:
    return ChatOpenAI(model="test", api_key=api_key, kwargs=client)


def chat_completions(api_key: Callable[[], str], client: ChatClientArgs) -> Chat:
    return ChatOpenAICompletions(model="test", api_key=api_key, kwargs=client)


def chat_azure(api_key: Callable[[], str], client: ChatAzureClientArgs) -> Chat:
    return ChatAzureOpenAI(**AZURE_ARGS, api_key=api_key, kwargs=client)


def chat_azure_completions(
    api_key: Callable[[], str], client: ChatAzureClientArgs
) -> Chat:
    return ChatAzureOpenAICompletions(**AZURE_ARGS, api_key=api_key, kwargs=client)


def chat_anthropic(api_key: Callable[[], str], client: ChatAnthropicClientArgs) -> Chat:
    return ChatAnthropic(model="test", api_key=api_key, kwargs=client)


def chat_portkey(api_key: Callable[[], str], client: ChatClientArgs) -> Chat:
    return ChatPortkey(model="test", api_key=api_key, kwargs=client)


CASES = [
    pytest.param(chat_openai, "authorization", "Bearer ", id="openai"),
    pytest.param(chat_completions, "authorization", "Bearer ", id="completions"),
    pytest.param(chat_azure, "api-key", "", id="azure"),
    pytest.param(chat_azure_completions, "api-key", "", id="azure-completions"),
    pytest.param(chat_anthropic, "authorization", "Bearer ", id="anthropic"),
    pytest.param(chat_portkey, "x-portkey-api-key", "", id="portkey"),
    pytest.param(chat_portkey, "authorization", "Bearer ", id="portkey-bearer"),
]


@pytest.fixture
def api_key() -> Callable[[], str]:
    tokens: Iterator[str] = (f"token-{i}" for i in range(1, 100))
    return lambda: next(tokens)


@pytest.mark.parametrize(("make_chat", "header", "prefix"), CASES)
def test_callable_api_key_is_refreshed_for_each_request(
    make_chat, header, prefix, api_key
):
    sent: list[str] = []
    transport = httpx2.MockTransport(lambda r: respond(r, sent, header))
    chat = make_chat(api_key, {"http_client": httpx2.Client(transport=transport)})

    chat.chat("a", stream=False, echo="none")
    chat.chat("b", stream=False, echo="none")

    assert sent == [f"{prefix}token-1", f"{prefix}token-2"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("make_chat", "header", "prefix"), CASES)
async def test_callable_api_key_is_refreshed_for_each_async_request(
    make_chat, header, prefix, api_key
):
    sent: list[str] = []
    transport = httpx2.MockTransport(lambda r: respond(r, sent, header))
    chat = make_chat(api_key, {"http_client": httpx2.AsyncClient(transport=transport)})

    await (await chat.chat_async("a", stream=False, echo="none")).get_content()
    await (await chat.chat_async("b", stream=False, echo="none")).get_content()

    assert sent == [f"{prefix}token-1", f"{prefix}token-2"]


def test_google_rejects_callable_api_key(api_key):
    with pytest.raises(TypeError, match="must be a string"):
        ChatGoogle(api_key=api_key)


def respond(request: httpx2.Request, sent: list[str], header: str) -> httpx2.Response:
    sent.append(request.headers[header])
    if request.url.path.endswith("/responses"):
        body = {
            "id": "resp",
            "object": "response",
            "created_at": 0,
            "status": "completed",
            "model": "test",
            "output": [
                {
                    "id": "msg",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": "hi", "annotations": []}
                    ],
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
    elif request.url.path.endswith("/messages"):
        body = {
            "id": "msg",
            "type": "message",
            "role": "assistant",
            "model": "test",
            "content": [{"type": "text", "text": "hi"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    else:
        body = {
            "id": "chatcmpl",
            "object": "chat.completion",
            "created": 0,
            "model": "test",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "hi"},
                }
            ],
        }
    return httpx2.Response(200, json=body, request=request)
