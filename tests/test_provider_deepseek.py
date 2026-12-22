import pytest
from chatlas import ChatDeepSeek
from chatlas._content import ContentImageRemote
from chatlas._turn import UserTurn
from openai.types import Model

from .conftest import (
    assert_data_extraction,
    assert_images_inline,
    assert_images_remote,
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


# DeepSeek sometimes returns the schema itself instead of data, so re-recording
# this cassette may take more than one try.
@pytest.mark.vcr
def test_deepseek_data_extraction():
    assert_data_extraction(ChatDeepSeek)


@pytest.mark.vcr
def test_deepseek_images():
    assert_images_inline(ChatDeepSeek)
    assert_images_remote(ChatDeepSeek)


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


def test_deepseek_turns_as_inputs_keeps_image_content():
    """Image content parts must survive serialization, not get flattened away."""
    provider = ChatDeepSeek(api_key="fake-key").provider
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


def test_deepseek_drops_unsupported_penalties():
    """frequency_penalty/presence_penalty have no effect on DeepSeek, so they're dropped."""
    chat = ChatDeepSeek(api_key="fake-key")
    supported = chat.provider.supported_model_params()
    assert "frequency_penalty" not in supported
    assert "presence_penalty" not in supported

    with pytest.warns(UserWarning, match="not supported by the provider"):
        chat.set_model_params(
            frequency_penalty=0.5, presence_penalty=0.5, temperature=0.5
        )

    params = chat.get_model_object().params
    assert "frequency_penalty" not in params
    assert "presence_penalty" not in params
    assert params["temperature"] == 0.5


def test_deepseek_translate_model_params_drops_penalties():
    """Even set directly on a Model, the penalties never reach the request body."""
    provider = ChatDeepSeek(api_key="fake-key").provider

    result = provider.translate_model_params(
        {"frequency_penalty": 0.5, "presence_penalty": 0.5, "temperature": 0.5}
    )

    assert "frequency_penalty" not in result
    assert "presence_penalty" not in result
    assert result["temperature"] == 0.5
