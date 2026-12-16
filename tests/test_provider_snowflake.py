import pytest
from chatlas import ChatSnowflake
from chatlas._content import ContentThinking

from .conftest import (
    assert_data_extraction,
    assert_tools_async,
    assert_tools_sequential,
    assert_tools_simple,
    assert_tools_simple_stream_content,
    assert_turns_existing,
    assert_turns_system,
)


def chat_fun(**kwargs):
    return ChatSnowflake(
        connection_name="posit",
        model="claude-sonnet-5",
        **kwargs,
    )


try:
    chat = chat_fun()
    chat.chat("What is 1 + 1?")
except Exception:
    pytest.skip("Snowflake credentials aren't configured", allow_module_level=True)


@pytest.mark.filterwarnings("ignore")
def test_openai_simple_request():
    chat = chat_fun(
        system_prompt="Be as terse as possible; no punctuation",
    )
    chat.chat("What is 1 + 1?")
    turn = chat.get_last_turn()
    assert turn is not None
    assert chat.provider.name == "Snowflake"

    # No token / finish_reason info available?
    # assert turn.tokens is not None
    # assert len(turn.tokens) == 2
    # assert turn.tokens[0] == 27
    # # Not testing turn.tokens[1] because it's not deterministic. Typically 1 or 2.
    # assert turn.finish_reason == "stop"


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore")
async def test_openai_simple_streaming_request():
    chat = chat_fun(
        system_prompt="Be as terse as possible; no punctuation",
    )
    res = []
    async for x in await chat.stream_async("What is 1 + 1?"):
        res.append(x)
    assert "2" in "".join(res)
    turn = chat.get_last_turn()
    assert turn is not None

    # No token / finish_reason info available
    # assert turn.finish_reason == "stop"


@pytest.mark.filterwarnings("ignore")
def test_respects_turns_interface():
    assert_turns_system(chat_fun)
    assert_turns_existing(chat_fun)


@pytest.mark.filterwarnings("ignore")
def test_tool_variations():
    assert_tools_simple(chat_fun)
    assert_tools_simple_stream_content(chat_fun)
    # Seems parallel tools are not supported by Snowflake?
    # It does get it right with sequential calls, though.
    # assert_tools_parallel(chat_fun)
    assert_tools_sequential(chat_fun, total_calls=6)


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore")
async def test_tool_variations_async():
    await assert_tools_async(chat_fun)


@pytest.mark.filterwarnings("ignore")
def test_data_extraction():
    assert_data_extraction(chat_fun)


# claude-sonnet-5 streams extended thinking blocks as a delta type ("anthropic")
# that claude-sonnet-4-6 never sends, so it needs its own coverage.
def chat_fun_thinking(**kwargs):
    return ChatSnowflake(
        connection_name="posit",
        model="claude-sonnet-5",
        **kwargs,
    )


@pytest.mark.filterwarnings("ignore")
def test_extended_thinking_request():
    chat = chat_fun_thinking()
    chat.chat("Say hi in 3 words", echo="none", stream=False)
    turn = chat.get_last_turn()
    assert turn is not None
    assert any(isinstance(c, ContentThinking) for c in turn.contents)

    # The prior turn's thinking block (and its signature) must round-trip
    # into the next request, or Snowflake rejects the follow-up.
    chat.chat("Now say bye in 3 words", echo="none", stream=False)
    turn = chat.get_last_turn()
    assert turn is not None


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore")
async def test_extended_thinking_streaming_request():
    chat = chat_fun_thinking()
    async for _ in await chat.stream_async("Say hi in 3 words"):
        pass
    turn = chat.get_last_turn()
    assert turn is not None
    assert any(isinstance(c, ContentThinking) for c in turn.contents)


# def test_images():
#     assert_images_inline(chat_fun)
#     assert_images_remote(chat_fun)
#
#
# def test_pdf():
#     assert_pdf_local(chat_fun)
