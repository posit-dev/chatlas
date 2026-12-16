import pytest
from chatlas import ChatDeepSeek
from chatlas._content import ContentImageRemote
from chatlas._provider_openai_completions import OpenAICompletionsProvider
from chatlas._turn import UserTurn

from .conftest import (
    assert_data_extraction,
    assert_images_inline,
    assert_images_remote,
    assert_list_models,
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


@pytest.mark.vcr
def test_deepseek_data_extraction():
    assert_data_extraction(ChatDeepSeek)


@pytest.mark.vcr
def test_deepseek_images():
    assert_images_inline(ChatDeepSeek)
    assert_images_remote(ChatDeepSeek)


@pytest.mark.vcr
def test_deepseek_list_models():
    assert_list_models(ChatDeepSeek)


def test_deepseek_turns_as_inputs_keeps_image_content():
    """Image content parts must survive serialization, not get flattened away."""
    provider = OpenAICompletionsProvider(model="deepseek-flash")
    turn = UserTurn(
        [ContentImageRemote(url="https://example.com/test.png")],
    )

    inputs = provider._turns_as_inputs([turn])

    assert len(inputs) == 1
    content = inputs[0]["content"]
    assert isinstance(content, list)
    assert any(part.get("type") == "image_url" for part in content)


def test_deepseek_reasoning_effort():
    """reasoning_effort is passed through as a request body field."""
    chat = ChatDeepSeek(api_key="fake-key", reasoning_effort="low")
    assert chat.kwargs_chat == {"reasoning_effort": "low"}


def test_deepseek_no_reasoning_effort_by_default():
    chat = ChatDeepSeek(api_key="fake-key")
    assert chat.kwargs_chat == {}
