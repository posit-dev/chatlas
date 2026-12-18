from __future__ import annotations

import asyncio
from typing import Any

import pytest
from chatlas import (
    AssistantTurn,
    Chat,
    ChatOpenAI,
    UserTurn,
    tool_context,
    with_tool_context,
)
from chatlas.types import ContentToolRequest, Model, ToolContext, ToolInfo

from .test_chat_structured_tools import ScriptedProvider


def make_request(
    name: str,
    chat: Chat[Any, Any],
    args: dict | None = None,
    request_id: str | None = None,
):
    tool_obj = chat._tools.get(name)
    return ContentToolRequest(
        id=request_id or f"req-{name}",
        name=name,
        arguments=args or {},
        tool=ToolInfo.from_tool(tool_obj) if tool_obj else None,
    )


def test_tool_context_raises_outside_a_tool_invocation():
    with pytest.raises(RuntimeError, match="tool_context"):
        tool_context()


def test_with_tool_context_makes_a_context_available():
    request = ContentToolRequest(id="abc", name="some_tool", arguments={})
    context = ToolContext(request=request, turns=[])

    with with_tool_context(context):
        assert tool_context() is context
        assert tool_context().request is request
        assert tool_context().turns == []

    with pytest.raises(RuntimeError, match="tool_context"):
        tool_context()


def test_with_tool_context_resets_after_an_exception():
    request = ContentToolRequest(id="abc", name="some_tool", arguments={})
    context = ToolContext(request=request, turns=[])

    with pytest.raises(ValueError):
        with with_tool_context(context):
            raise ValueError("boom")

    with pytest.raises(RuntimeError, match="tool_context"):
        tool_context()


def make_scripted_chat() -> tuple[Chat[Any, Any], list[ToolContext]]:
    # ScriptedProvider asks for `get_temp` once, then answers in text.
    seen: list[ToolContext] = []

    def get_temp(city: str) -> int:
        """Get the temperature for a city."""
        seen.append(tool_context())
        return 21

    chat = Chat(provider=ScriptedProvider(), model=Model(name="fake-model"))
    chat.system_prompt = "Be brief."
    chat.register_tool(get_temp)
    return chat, seen


def assert_context_matches_tool_request(chat: Chat[Any, Any], ctx: ToolContext):
    turns = chat.get_turns(include_system_prompt=True)
    # system, user, assistant (tool request), user (tool result), assistant
    assert len(turns) == 5
    request = turns[2].contents[0]
    assert isinstance(request, ContentToolRequest)
    assert ctx.request is request
    assert list(ctx.turns) == turns[:3]
    assert isinstance(ctx.turns[-1], AssistantTurn)


def test_chat_gives_tool_its_request_and_turns_so_far():
    chat, seen = make_scripted_chat()
    chat.chat("What's the temperature in Paris?", echo="none")

    assert len(seen) == 1
    assert_context_matches_tool_request(chat, seen[0])


@pytest.mark.asyncio
async def test_chat_async_gives_tool_its_request_and_turns_so_far():
    chat, seen = make_scripted_chat()
    await chat.chat_async("What's the temperature in Paris?", echo="none")

    assert len(seen) == 1
    assert_context_matches_tool_request(chat, seen[0])


def test_sync_tool_sees_its_own_request_and_turns():
    chat = ChatOpenAI()

    seen: dict = {}

    def whoami() -> str:
        "Report the request id and conversation length."
        ctx = tool_context()
        seen["request_id"] = ctx.request.id
        seen["turns"] = ctx.turns
        return "ok"

    chat.register_tool(whoami)
    chat.set_turns([UserTurn("hi")])

    request = make_request("whoami", chat)
    results = list(chat._invoke_tool(request))

    assert len(results) == 1
    assert results[0].error is None
    assert seen["request_id"] == request.id
    assert list(seen["turns"]) == chat.get_turns(include_system_prompt=True)

    # The context doesn't leak outside the tool invocation.
    with pytest.raises(RuntimeError, match="tool_context"):
        tool_context()


def test_sync_generator_tool_sees_context_on_every_yield():
    chat = ChatOpenAI()

    seen_ids: list[str] = []

    def counting_tool():
        for _ in range(3):
            seen_ids.append(tool_context().request.id)
            yield "chunk"

    chat.register_tool(counting_tool)

    request = make_request("counting_tool", chat)
    results = list(chat._invoke_tool(request))

    assert len(results) == 3
    assert seen_ids == [request.id] * 3


@pytest.mark.asyncio
async def test_async_tool_sees_context_after_an_await():
    chat = ChatOpenAI()

    seen: dict = {}

    async def whoami() -> str:
        await asyncio.sleep(0)
        ctx = tool_context()
        seen["request_id"] = ctx.request.id
        return "ok"

    chat.register_tool(whoami)
    chat.set_turns([UserTurn("hi")])

    request = make_request("whoami", chat)
    results = [res async for res in chat._invoke_tool_async(request)]

    assert len(results) == 1
    assert results[0].error is None
    assert seen["request_id"] == request.id

    with pytest.raises(RuntimeError, match="tool_context"):
        tool_context()


@pytest.mark.asyncio
async def test_async_generator_tool_sees_context_after_each_await():
    chat = ChatOpenAI()

    seen_ids: list[str] = []

    async def counting_tool():
        for _ in range(3):
            await asyncio.sleep(0)
            seen_ids.append(tool_context().request.id)
            yield "chunk"

    chat.register_tool(counting_tool)

    request = make_request("counting_tool", chat)
    results = [res async for res in chat._invoke_tool_async(request)]

    assert len(results) == 3
    assert seen_ids == [request.id] * 3


def test_turns_is_a_snapshot_not_the_live_turn_list():
    chat = ChatOpenAI()

    captured: dict = {}

    def tool() -> str:
        captured["turns"] = tool_context().turns
        return "ok"

    chat.register_tool(tool)
    chat.set_turns([UserTurn("hi")])

    request = make_request("tool", chat)
    list(chat._invoke_tool(request))

    assert len(captured["turns"]) == 1

    # Mutating the chat's turns afterwards must not retroactively change the
    # turns a tool already observed.
    chat._turns.append(UserTurn("later"))
    assert len(captured["turns"]) == 1


def test_context_not_visible_between_generator_advances():
    chat = ChatOpenAI()

    def gen_tool():
        yield "a"
        yield "b"

    chat.register_tool(gen_tool)

    request = make_request("gen_tool", chat)
    gen = chat._invoke_tool(request)
    next(gen)

    # Control has returned to the caller; the tool isn't running right now.
    with pytest.raises(RuntimeError, match="tool_context"):
        tool_context()

    next(gen)
    with pytest.raises(StopIteration):
        next(gen)


def test_generator_tool_cleanup_sees_context_when_abandoned_early():
    chat = ChatOpenAI()

    cleanup_seen: dict = {}

    def gen_tool():
        try:
            yield "a"
            yield "b"
        finally:
            cleanup_seen["request_id"] = tool_context().request.id

    chat.register_tool(gen_tool)

    request = make_request("gen_tool", chat)
    gen = chat._invoke_tool(request)
    next(gen)
    gen.close()

    assert cleanup_seen["request_id"] == request.id


@pytest.mark.asyncio
async def test_sync_generator_tool_cleanup_sees_context_in_async_chat():
    # A sync generator tool invoked via _invoke_tool_async() is driven through
    # _iterate_async(), one level removed from the generator the tool itself
    # defines -- make sure closing that wrapper early still closes (and thus
    # still runs the `finally` of) the tool's own generator under context.
    chat = ChatOpenAI()

    cleanup_seen: dict = {}

    def gen_tool():
        try:
            yield "a"
            yield "b"
        finally:
            cleanup_seen["request_id"] = tool_context().request.id

    chat.register_tool(gen_tool)

    request = make_request("gen_tool", chat)
    gen = chat._invoke_tool_async(request)
    await gen.__anext__()
    await gen.aclose()

    assert cleanup_seen["request_id"] == request.id


@pytest.mark.asyncio
async def test_context_not_visible_between_async_generator_advances():
    chat = ChatOpenAI()

    async def gen_tool():
        yield "a"
        yield "b"

    chat.register_tool(gen_tool)

    request = make_request("gen_tool", chat)
    gen = chat._invoke_tool_async(request)
    await gen.__anext__()

    with pytest.raises(RuntimeError, match="tool_context"):
        tool_context()

    await gen.__anext__()
    with pytest.raises(StopAsyncIteration):
        await gen.__anext__()


@pytest.mark.asyncio
async def test_async_generator_tool_cleanup_sees_context_when_abandoned_early():
    chat = ChatOpenAI()

    cleanup_seen: dict = {}

    async def gen_tool():
        try:
            yield "a"
            yield "b"
        finally:
            cleanup_seen["request_id"] = tool_context().request.id

    chat.register_tool(gen_tool)

    request = make_request("gen_tool", chat)
    gen = chat._invoke_tool_async(request)
    await gen.__anext__()
    await gen.aclose()

    assert cleanup_seen["request_id"] == request.id


def test_generator_tool_cleanup_error_propagates_when_abandoned_early():
    chat = ChatOpenAI()

    def gen_tool():
        try:
            yield "a"
            yield "b"
        finally:
            raise ValueError("cleanup failed")

    chat.register_tool(gen_tool)

    gen = chat._invoke_tool(make_request("gen_tool", chat))
    next(gen)
    with pytest.raises(ValueError, match="cleanup failed"):
        gen.close()


@pytest.mark.asyncio
async def test_async_generator_tool_cleanup_error_propagates_when_abandoned_early():
    chat = ChatOpenAI()

    async def gen_tool():
        try:
            yield "a"
            yield "b"
        finally:
            raise ValueError("cleanup failed")

    chat.register_tool(gen_tool)

    gen = chat._invoke_tool_async(make_request("gen_tool", chat))
    await gen.__anext__()
    with pytest.raises(ValueError, match="cleanup failed"):
        await gen.aclose()


@pytest.mark.asyncio
async def test_sync_generator_tool_cleanup_error_propagates_in_async_chat():
    chat = ChatOpenAI()

    def gen_tool():
        try:
            yield "a"
            yield "b"
        finally:
            raise ValueError("cleanup failed")

    chat.register_tool(gen_tool)

    gen = chat._invoke_tool_async(make_request("gen_tool", chat))
    await gen.__anext__()
    with pytest.raises(ValueError, match="cleanup failed"):
        await gen.aclose()


@pytest.mark.asyncio
async def test_parallel_tool_calls_each_see_their_own_context():
    chat = ChatOpenAI()

    seen_ids: dict[str, str] = {}

    async def echo_id(label: str) -> str:
        # Yield control so overlapping invocations interleave.
        await asyncio.sleep(0)
        seen_ids[label] = tool_context().request.id
        await asyncio.sleep(0)
        # Still correct after a second await, within the same task.
        assert tool_context().request.id == seen_ids[label]
        return label

    chat.register_tool(echo_id)

    request_a = make_request("echo_id", chat, args={"label": "a"}, request_id="req-a")
    request_b = make_request("echo_id", chat, args={"label": "b"}, request_id="req-b")

    async def collect(request: ContentToolRequest):
        return [res async for res in chat._invoke_tool_async(request)]

    results_a, results_b = await asyncio.gather(collect(request_a), collect(request_b))

    assert seen_ids["a"] == request_a.id
    assert seen_ids["b"] == request_b.id
    assert results_a[0].error is None
    assert results_b[0].error is None
