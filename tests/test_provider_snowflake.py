import pytest
from chatlas import ChatSnowflake
from chatlas._content import ContentThinking
from pydantic import BaseModel

from .conftest import (
    assert_data_extraction,
    assert_images_inline,
    assert_pdf_local,
    assert_tools_async,
    assert_tools_parallel,
    assert_tools_sequential,
    assert_tools_simple,
    assert_tools_simple_stream_content,
    assert_turns_existing,
    assert_turns_system,
)


def chat_claude(**kwargs):
    return ChatSnowflake(
        connection_name="posit",
        model="claude-sonnet-5-5",
        **kwargs,
    )


def chat_openai(**kwargs):
    return ChatSnowflake(
        connection_name="posit",
        model="openai-gpt-5.4",
        **kwargs,
    )


# Claude models and all others go through different APIs
both_apis = pytest.mark.parametrize("chat_fun", [chat_claude, chat_openai])

try:
    chat = chat_claude()
    chat.chat("What is 1 + 1?")
except Exception:
    pytest.skip("Snowflake credentials aren't configured", allow_module_level=True)


@both_apis
def test_simple_request(chat_fun):
    chat = chat_fun(system_prompt="Be as terse as possible; no punctuation")
    chat.chat("What is 1 + 1?", stream=False)
    turn = chat.get_last_turn()
    assert turn is not None
    assert "2" in turn.text
    assert turn.tokens is not None
    assert turn.tokens[0] > 0
    assert turn.tokens[1] > 0
    assert turn.finish_reason is not None
    assert chat.provider.name == "Snowflake"


@both_apis
@pytest.mark.asyncio
async def test_simple_streaming_request(chat_fun):
    chat = chat_fun(system_prompt="Be as terse as possible; no punctuation")
    res = []
    async for x in await chat.stream_async("What is 1 + 1?"):
        res.append(x)
    assert "2" in "".join(res)
    turn = chat.get_last_turn()
    assert turn is not None
    assert turn.tokens is not None
    assert turn.tokens[1] > 0
    assert turn.finish_reason is not None


@both_apis
def test_respects_turns_interface(chat_fun):
    assert_turns_system(chat_fun)
    assert_turns_existing(chat_fun)


@both_apis
def test_tool_variations(chat_fun):
    assert_tools_parallel(chat_fun)
    assert_tools_sequential(chat_fun, total_calls=6)


# Claude only, since GPT models know the actual date and may answer with it
# instead of the (fake) one the tool returns.
def test_date_tool():
    assert_tools_simple(chat_claude)
    assert_tools_simple_stream_content(chat_claude)


@pytest.mark.asyncio
async def test_date_tool_async():
    await assert_tools_async(chat_claude)


@both_apis
def test_data_extraction(chat_fun):
    assert_data_extraction(chat_fun)


@both_apis
def test_data_extraction_optional_field(chat_fun):
    class Person(BaseModel):
        name: str
        age: int | None = None

    res = chat_fun().chat_structured("Ann is a doctor", data_model=Person)
    assert res == Person(name="Ann", age=None)


@both_apis
def test_images(chat_fun):
    assert_images_inline(chat_fun)


@both_apis
def test_pdf(chat_fun):
    assert_pdf_local(chat_fun)


@pytest.mark.asyncio
async def test_thinking_round_trips():
    kwargs = {
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": "high"},
    }
    chat = chat_claude()
    async for _ in await chat.stream_async(
        "How many primes are there between 400 and 450? "
        "Verify each candidate carefully.",
        kwargs=kwargs,
    ):
        pass
    turn = chat.get_last_turn()
    assert turn is not None
    assert any(isinstance(c, ContentThinking) for c in turn.contents)

    # Snowflake must accept the prior turn's thinking block when it's replayed.
    chat.chat("What's the largest one?", echo="none", stream=False, kwargs=kwargs)


def test_claude_prompt_caching():
    chat = chat_claude(system_prompt="Be terse. " + "All work and no play. " * 1000)
    chat.chat("hi", echo="none")
    chat.chat("hi again", echo="none")
    turn = chat.get_last_turn()
    assert turn is not None
    assert turn.tokens is not None
    assert turn.tokens[2] > 0


def test_max_tokens():
    chat = ChatSnowflake(connection_name="posit", model="llama3.1-70b")
    chat.set_model_params(max_tokens=5)
    chat.chat("Tell me a long story", echo="none")
    turn = chat.get_last_turn()
    assert turn is not None
    assert turn.tokens is not None
    assert turn.tokens[1] <= 5


def test_switch_models():
    chat = chat_claude()
    chat.chat("Remember the number 42", echo="none")
    chat.model = "openai-gpt-5.4"
    assert "42" in str(chat.chat("What was the number?", echo="none"))


def test_snowpark_session():
    snowpark = pytest.importorskip("snowflake.snowpark")
    session = snowpark.Session.builder.configs({"connection_name": "posit"}).create()
    try:
        chat = ChatSnowflake(session=session, model="claude-sonnet-5-5")
        assert "2" in str(chat.chat("What is 1 + 1?", echo="none"))
    finally:
        session.close()

    # Snowflake reports this as an HTTP 200
    with pytest.raises(Exception):
        chat.chat("What is 1 + 1?", echo="none")
