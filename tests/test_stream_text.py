"""The text a response yields is exactly the text the model wrote.

Spacing between rounds of a tool loop is the display's job (see `echo`), so the
text stream must not gain separators the assistant turns don't contain.
"""

from typing import Sequence

import pytest
from chatlas import Chat
from chatlas._content import Content

from .test_echo_display import get_temperature, make_chat, text, tool_request

TEXT_TOOL_TEXT = [[text("Checking."), tool_request()], [text("Done.")]]
TOOL_THEN_TEXT = [[tool_request()], [text("Done.")]]


def assistant_text(chat: Chat) -> str:
    return "".join(turn.text for turn in chat.get_turns() if turn.role == "assistant")


def tool_chat(responses: Sequence[Sequence[Content]]) -> Chat:
    chat = make_chat(responses)
    chat.register_tool(get_temperature)
    return chat


@pytest.mark.parametrize("responses", [TEXT_TOOL_TEXT, TOOL_THEN_TEXT])
def test_stream_text_is_the_assistant_text(responses):
    chat = tool_chat(responses)
    out = "".join(chat.stream("temp in Duluth?"))
    assert out == assistant_text(chat)


@pytest.mark.parametrize("responses", [TEXT_TOOL_TEXT, TOOL_THEN_TEXT])
@pytest.mark.asyncio
async def test_stream_async_text_is_the_assistant_text(responses):
    chat = tool_chat(responses)
    out = "".join([x async for x in await chat.stream_async("temp in Duluth?")])
    assert out == assistant_text(chat)


@pytest.mark.asyncio
async def test_chat_async_text_is_the_assistant_text():
    chat = tool_chat(TEXT_TOOL_TEXT)
    res = await chat.chat_async("temp in Duluth?", echo="none")
    assert await res.get_content() == "Checking.Done."
