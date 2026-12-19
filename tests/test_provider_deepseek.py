import pytest
from chatlas import ChatDeepSeek
from openai.types import Model

from .conftest import (
    assert_tools_async,
    assert_tools_simple,
    assert_turns_existing,
    assert_turns_system,
)


@pytest.mark.vcr
def test_deepseek_simple_request():
    chat = ChatDeepSeek(
        system_prompt="Be as terse as possible; no punctuation",
    )
    chat.chat("What is 1 + 1?")
    turn = chat.get_last_turn()
    assert turn is not None
    assert turn.tokens is not None
    assert len(turn.tokens) == 3
    assert turn.tokens[0] >= 10  # More lenient assertion for DeepSeek
    assert turn.finish_reason == "success"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_deepseek_simple_streaming_request():
    chat = ChatDeepSeek(
        system_prompt="Be as terse as possible; no punctuation",
    )
    res = []
    async for x in await chat.stream_async("What is 1 + 1?"):
        res.append(x)
    assert "2" in "".join(res)
    turn = chat.get_last_turn()
    assert turn is not None
    assert turn.finish_reason == "success"


@pytest.mark.vcr
def test_deepseek_respects_turns_interface():
    chat_fun = ChatDeepSeek
    assert_turns_system(chat_fun)
    assert_turns_existing(chat_fun)


@pytest.mark.vcr
def test_deepseek_tool_variations():
    chat_fun = ChatDeepSeek
    assert_tools_simple(chat_fun)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_deepseek_tool_variations_async():
    chat_fun = ChatDeepSeek
    await assert_tools_async(chat_fun)


# Doesn't seem to support data extraction or images


@pytest.mark.vcr
def test_deepseek_list_models():
    models = ChatDeepSeek().list_models()
    assert models is not None
    assert len(models) > 0
    assert "id" in models[0]
    assert all(isinstance(m.get("max_context_length"), int) for m in models)


def test_deepseek_list_models_reports_context_window(monkeypatch: pytest.MonkeyPatch):
    """DeepSeek reports a model's context length as `context_window` (#1089)."""
    chat = ChatDeepSeek(api_key="fake_key")
    monkeypatch.setattr(
        chat.provider._client.models,
        "list",
        lambda: [
            Model(
                id="deepseek-v4-flash",
                created=1700000000,
                object="model",
                owned_by="deepseek",
                context_window=65536,
            )
        ],
    )

    models = chat.list_models()

    assert models[0]["max_context_length"] == 65536
