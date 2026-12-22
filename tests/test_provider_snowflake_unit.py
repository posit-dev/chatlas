"""ChatSnowflake() behavior that doesn't need live credentials."""

import copy
from unittest.mock import MagicMock

import httpx2
import pytest
from chatlas import ChatSnowflake, content_image_url, tool_web_search
from chatlas._provider_snowflake import (
    SnowflakeAnthropicProvider,
    SnowflakeOpenAIProvider,
)
from chatlas.types import Model


def make_chat(model: str = "claude-sonnet-5-5", **kwargs):
    return ChatSnowflake(
        model=model, account="acct", credentials=lambda: "tok", **kwargs
    )


def test_dispatches_on_model_name():
    claude = make_chat("claude-sonnet-5-5").provider
    assert isinstance(claude, SnowflakeAnthropicProvider)
    assert claude.base_url == "https://acct.snowflakecomputing.com/api/v2/cortex"

    other = make_chat("llama3.1-70b").provider
    assert isinstance(other, SnowflakeOpenAIProvider)
    assert other.base_url == "https://acct.snowflakecomputing.com/api/v2/cortex/v1"


def test_request_headers(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SF_PARTNER", raising=False)
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(400, json={"message": "stop here"})

    for model, path in [
        ("claude-sonnet-5-5", "/api/v2/cortex/v1/messages"),
        ("llama3.1-70b", "/api/v2/cortex/v1/chat/completions"),
    ]:
        chat = make_chat(model, kwargs={"role": "ANALYST"})
        chat.provider._client._client._transport = httpx2.MockTransport(handler)
        chat.provider._client._client._mounts = {}
        with pytest.raises(Exception, match="stop here"):
            chat.chat("hi", echo="none")
        request = requests[-1]
        assert request.url.path == path
        assert request.headers["Authorization"] == "Bearer tok"
        assert request.headers["X-Snowflake-Role"] == "ANALYST"
        assert request.headers["User-Agent"] == "py_chatlas"
        assert "x-api-key" not in request.headers


def test_switching_models_keeps_settings_and_session(monkeypatch: pytest.MonkeyPatch):
    session = MagicMock()
    session.connection.host = "acct.snowflakecomputing.com"
    monkeypatch.setattr(
        "chatlas._snowflake_auth.create_session", lambda configs: session
    )
    chat = ChatSnowflake(
        model="claude-sonnet-5-5", account="a", user="u", password="p", cache="1h"
    )
    chat.model = "llama3.1-70b"
    assert isinstance(chat.provider, SnowflakeOpenAIProvider)
    chat.model = "claude-sonnet-5"
    assert isinstance(chat.provider, SnowflakeAnthropicProvider)
    assert chat.provider._cache == "1h"
    session.close.assert_not_called()
    chat.close()
    session.close.assert_called_once()


@pytest.mark.parametrize(
    "model, other",
    [("claude-sonnet-5-5", "llama3.1-70b"), ("llama3.1-70b", "claude-sonnet-5-5")],
)
def test_switching_a_forks_model_leaves_the_original_usable(model: str, other: str):
    chat = make_chat(model)
    fork = copy.deepcopy(chat)
    fork.model = other
    assert fork.provider is not chat.provider
    assert not chat.provider._client.is_closed()


def test_max_tokens_is_renamed_for_openai_flavor():
    provider = make_chat("llama3.1-70b").provider
    assert provider.translate_model_params({"max_tokens": 10}) == {
        "max_completion_tokens": 10
    }


def test_strict_mode_only_for_openai_models():
    provider = make_chat("openai-gpt-5").provider
    assert isinstance(provider, SnowflakeOpenAIProvider)
    assert provider._strict_flag(Model("openai-gpt-5")) is True
    assert provider._strict_flag(Model("llama3.1-70b")) is None


@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "llama3.1-70b"])
def test_unsupported_features(model: str):
    chat = make_chat(model)
    assert not chat.provider.has_batch_support()
    with pytest.raises(NotImplementedError):
        chat.list_models()
    with pytest.raises(NotImplementedError):
        chat.token_count("hi")
    with pytest.raises(NotImplementedError):
        chat.provider.file_list()
    with pytest.raises(ValueError, match="not supported by Snowflake"):
        chat.register_tool(tool_web_search())


def test_remote_images_fail_clearly_for_claude():
    with pytest.raises(ValueError, match="content_image_file"):
        make_chat().chat(content_image_url("https://x.test/a.png"), echo="none")
