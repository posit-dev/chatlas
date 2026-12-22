"""Tests for running registered tools during structured data extraction."""

from collections.abc import AsyncIterable
from typing import Literal, cast, overload

import pytest
from chatlas import Chat, parallel_chat_structured
from chatlas._content import (
    ContentJson,
    ContentText,
    ContentToolRequest,
    ContentToolResult,
)
from chatlas._provider import Provider
from chatlas._turn import AssistantTurn
from chatlas.types import Model, StructuredChatResult
from pydantic import BaseModel


class Weather(BaseModel):
    city: str
    temp: int


class ScriptedProvider(Provider):
    """Optionally request a tool before returning the structured answer."""

    def __init__(self, *, unsolicited_tool_call: bool = False):
        super().__init__(name="fake")
        self.unsolicited_tool_call = unsolicited_tool_call
        self.calls: list[dict] = []

    def _next_turn(self, turns, tools, data_model):
        self.calls.append(
            {
                "tools": sorted(tools),
                "data_model": getattr(data_model, "__name__", None),
            }
        )
        is_tool_result_round = any(
            isinstance(c, ContentToolResult) for c in turns[-1].contents
        )
        if (tools or self.unsolicited_tool_call) and not is_tool_result_round:
            return AssistantTurn(
                [
                    ContentToolRequest(
                        id="call_1", name="get_temp", arguments={"city": "Paris"}
                    )
                ]
            )
        if data_model is not None:
            return AssistantTurn([ContentJson(value={"city": "Paris", "temp": 21})])
        return AssistantTurn([ContentText(text="It is 21 in Paris")])

    def list_models(self):
        return []

    def chat_perform(self, *, model, stream, turns, tools, data_model, kwargs):
        turn = self._next_turn(turns, tools, data_model)
        return iter([turn]) if stream else turn

    @overload
    async def chat_perform_async(
        self, *, model, stream: Literal[False], turns, tools, data_model, kwargs
    ) -> AssistantTurn: ...

    @overload
    async def chat_perform_async(
        self, *, model, stream: Literal[True], turns, tools, data_model, kwargs
    ) -> AsyncIterable[AssistantTurn]: ...

    async def chat_perform_async(
        self, *, model, stream: bool, turns, tools, data_model, kwargs
    ) -> AsyncIterable[AssistantTurn] | AssistantTurn:
        turn = self._next_turn(turns, tools, data_model)

        async def chunks():
            yield turn

        return chunks() if stream else turn

    def value_turn(self, completion, has_data_model, turns=()):
        return completion

    def stream_content(self, chunk, completion, turns=()):
        return [c for c in chunk.contents if isinstance(c, ContentText)]

    def stream_merge_chunks(self, completion, chunk):
        return chunk

    def stream_turn(self, completion, has_data_model, turns=()):
        return completion

    def value_tokens(self, completion):
        return None

    def value_cost(self, completion, tokens=None, *, model):
        return None

    def token_count(self, *args, **kwargs):
        return 0

    async def token_count_async(self, *args, **kwargs):
        return 0

    def translate_model_params(self, *args, **kwargs):
        return {}

    def supported_model_params(self):
        return set()


def make_chat(provider: Provider) -> tuple[Chat, list[str]]:
    log: list[str] = []

    def get_temp(city: str) -> int:
        """Get the temperature for a city."""
        log.append(city)
        return 21

    chat = Chat(provider=provider, model=Model(name="fake-model"))
    chat.register_tool(get_temp)
    return chat, log


def test_chat_structured_runs_tool_loop():
    p = ScriptedProvider()
    chat, log = make_chat(p)
    res = chat.chat_structured("Temp in Paris?", data_model=Weather)
    assert res == Weather(city="Paris", temp=21)
    assert log == ["Paris"]
    assert [c["data_model"] for c in p.calls] == ["Weather", "Weather"]
    assert [t.role for t in chat.get_turns()] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


@pytest.mark.asyncio
async def test_chat_structured_async_runs_tool_loop():
    p = ScriptedProvider()
    chat, log = make_chat(p)
    res = await chat.chat_structured_async("Temp in Paris?", data_model=Weather)
    assert res == Weather(city="Paris", temp=21)
    assert log == ["Paris"]
    assert [c["data_model"] for c in p.calls] == ["Weather", "Weather"]
    assert [t.role for t in chat.get_turns()] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_chat_structured_stream_runs_tool_loop():
    p = ScriptedProvider()
    chat, log = make_chat(p)
    res = chat.chat_structured("Temp in Paris?", data_model=Weather, stream=True)
    assert res == Weather(city="Paris", temp=21)
    assert log == ["Paris"]


def test_chat_structured_without_tools_makes_one_request():
    p = ScriptedProvider()
    chat = Chat(provider=p, model=Model(name="fake-model"))
    assert chat.chat_structured("x", data_model=Weather) == Weather(
        city="Paris", temp=21
    )
    assert len(p.calls) == 1


def test_follow_up_chat_after_structured_tool_loop():
    p = ScriptedProvider()
    chat, _ = make_chat(p)
    chat.chat_structured("Temp in Paris?", data_model=Weather)
    chat.chat("And now?", echo="none")
    assert p.calls[-1]["data_model"] is None


def test_chat_structured_include_tools_false_sends_no_tools():
    p = ScriptedProvider()
    chat, log = make_chat(p)
    res = chat.chat_structured("x", data_model=Weather, include_tools=False)
    assert res == Weather(city="Paris", temp=21)
    assert p.calls == [{"tools": [], "data_model": "Weather"}]
    assert log == []
    assert [t.name for t in chat.get_tools()] == ["get_temp"]


@pytest.mark.asyncio
async def test_chat_structured_async_include_tools_false_sends_no_tools():
    p = ScriptedProvider()
    chat, log = make_chat(p)
    res = await chat.chat_structured_async("x", data_model=Weather, include_tools=False)
    assert res == Weather(city="Paris", temp=21)
    assert p.calls == [{"tools": [], "data_model": "Weather"}]
    assert log == []
    assert [t.name for t in chat.get_tools()] == ["get_temp"]


def test_sync_chat_structured_include_tools_false_ignores_async_tools():
    p = ScriptedProvider()
    chat = Chat(provider=p, model=Model(name="fake-model"))

    async def get_temp(city: str) -> int:
        """Get the temperature for a city."""
        return 21

    chat.register_tool(get_temp)
    res = chat.chat_structured("x", data_model=Weather, include_tools=False)
    assert res == Weather(city="Paris", temp=21)


@pytest.mark.asyncio
async def test_parallel_chat_structured_include_tools_false():
    p = ScriptedProvider()
    chat, log = make_chat(p)
    res = await parallel_chat_structured(
        chat, ["a", "b"], Weather, include_tools=False, on_error="stop"
    )
    assert all(isinstance(r, StructuredChatResult) for r in res)
    res = cast("list[StructuredChatResult[Weather, Chat]]", res)
    assert [r.data for r in res] == [Weather(city="Paris", temp=21)] * 2
    assert all(c["tools"] == [] for c in p.calls)
    assert log == []
    assert all([t.name for t in r.chat.get_tools()] == ["get_temp"] for r in res)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async", "parallel"])
async def test_disabled_tools_never_run_unsolicited_calls(mode: str):
    provider = ScriptedProvider(unsolicited_tool_call=True)
    chat, log = make_chat(provider)

    if mode == "parallel":
        [res] = await parallel_chat_structured(
            chat, ["x"], Weather, include_tools=False
        )
        assert isinstance(res, ValueError)
        assert "Data extraction failed" in str(res)
    else:
        with pytest.raises(ValueError, match="Data extraction failed"):
            if mode == "sync":
                chat.chat_structured("x", data_model=Weather, include_tools=False)
            else:
                await chat.chat_structured_async(
                    "x", data_model=Weather, include_tools=False
                )

    assert log == []
    assert len(provider.calls) == 1
