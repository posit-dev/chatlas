"""Tests for parallel_chat error handling."""

import pytest
from chatlas import (
    AssistantTurn,
    ChatOpenAI,
    parallel_chat,
    parallel_chat_structured,
    parallel_chat_text,
)
from chatlas._parallel import StructuredChatResult, structured_chat_result
from chatlas.types import ContentJson, ContentText
from pydantic import BaseModel


class Person(BaseModel):
    name: str
    age: int


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_parallel_chat_error_return_mode():
    """Test that on_error='return' stops new requests but completes in-flight ones."""
    chat = ChatOpenAI(model="gpt-4-does-not-exist-12345")

    prompts = [
        "Say 'A'",
        "Say 'B'",
        "Say 'C'",
    ]

    # With max_active=1, only the first request should attempt and fail
    results = await parallel_chat(
        chat,
        prompts,
        max_active=1,
        on_error="return",
    )

    # First should be an exception, others should be None (not submitted)
    assert len(results) == 3
    assert isinstance(results[0], Exception)
    assert results[1] is None  # Not submitted
    assert results[2] is None  # Not submitted


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_parallel_chat_error_continue_mode():
    """Test that on_error='continue' processes all requests despite errors."""
    chat = ChatOpenAI(model="gpt-4-does-not-exist-12345")

    prompts = [
        "Say 'A'",
        "Say 'B'",
        "Say 'C'",
    ]

    # With max_active=1, only the first request should attempt and fail
    results = await parallel_chat(
        chat,
        prompts,
        max_active=1,
        on_error="continue",
    )
    # All should be exceptions
    assert len(results) == 3
    assert all(isinstance(r, Exception) for r in results)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_parallel_chat_error_stop_mode():
    """Test that on_error='stop' raises immediately on first error."""
    chat = ChatOpenAI(model="gpt-4-invalid-12345")

    prompts = [
        "Say 'A'",
        "Say 'B'",
        "Say 'C'",
    ]

    # Should raise an exception immediately
    with pytest.raises(Exception):
        await parallel_chat(
            chat,
            prompts,
            max_active=1,
            on_error="stop",
        )


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_parallel_chat_text_error_handling():
    """Test that parallel_chat_text handles errors correctly."""
    chat = ChatOpenAI(model="gpt-4-nonexistent-99999")

    prompts = ["Say 'Hello'", "Say 'World'"]

    results = await parallel_chat_text(
        chat,
        prompts,
        max_active=1,
        on_error="return",
    )

    # Should return None for errored prompts
    assert len(results) == 2
    assert isinstance(results[0], Exception)  # First one errors
    # Second one may or may not run depending on timing


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_parallel_chat_structured_error_handling():
    """Test that parallel_chat_structured handles errors correctly."""

    class Person(BaseModel):
        name: str
        age: int

    chat = ChatOpenAI(model="invalid-model-12345")

    prompts = ["John, age 25", "Jane, age 30"]

    results = await parallel_chat_structured(
        chat,
        prompts,
        Person,
        max_active=1,
        on_error="return",
    )

    # Should have exceptions in results
    assert len(results) == 2
    assert isinstance(results[0], Exception)


@pytest.mark.asyncio
async def test_parallel_chat_empty_prompts_with_error_handling():
    """Test that empty prompts list works with error handling."""
    chat = ChatOpenAI()

    results = await parallel_chat(chat, [], on_error="return")
    assert results == []

    results = await parallel_chat(chat, [], on_error="continue")
    assert results == []

    results = await parallel_chat(chat, [], on_error="stop")
    assert results == []


def _chat_with_last_turn(*contents, finish_reason=None) -> ChatOpenAI:
    """A ChatOpenAI with a fake final assistant turn, no network calls involved."""
    chat = ChatOpenAI(api_key="fake-key")
    chat.set_turns(
        [AssistantTurn(list(contents), finish_reason=finish_reason)],
    )
    return chat


def test_structured_chat_result_passes_through_non_chat_values():
    """Request failures (Exception) and unsubmitted requests (None) are
    untouched, since there's no turn to extract data from."""
    error = ValueError("boom")
    assert structured_chat_result(error, Person) is error
    assert structured_chat_result(None, Person) is None


def test_structured_chat_result_extracts_valid_data():
    chat = _chat_with_last_turn(
        ContentJson(value={"name": "Alex", "age": 42}),
        finish_reason="success",
    )

    result = structured_chat_result(chat, Person)

    assert isinstance(result, StructuredChatResult)
    assert result.data == Person(name="Alex", age=42)
    assert result.chat is chat


def test_structured_chat_result_records_missing_json_as_error():
    """A response with no JSON content (e.g. a prose refusal) doesn't crash
    the whole call; it comes back as an exception for that one prompt."""
    chat = _chat_with_last_turn(
        ContentText(text="I'm sorry, I can't do that."),
        finish_reason="success",
    )

    result = structured_chat_result(chat, Person)

    assert isinstance(result, Exception)
    assert "Data extraction failed" in str(result)


def test_structured_chat_result_records_schema_mismatch_as_error():
    """Valid JSON that doesn't match `data_model` is an error for that one
    prompt, not a crash for the whole call."""
    chat = _chat_with_last_turn(
        ContentJson(value={"name": "Alex"}),  # missing required `age`
        finish_reason="success",
    )

    result = structured_chat_result(chat, Person)

    assert isinstance(result, Exception)


def test_structured_chat_result_prefers_finish_reason_over_parse_error():
    """A finish reason explaining the truncation is more useful than a
    generic parse error, so it takes precedence."""
    chat = _chat_with_last_turn(
        ContentJson(value={"name": "Alex", "age": 42}),
        finish_reason="max_tokens",
    )

    result = structured_chat_result(chat, Person)

    assert isinstance(result, Exception)
    assert "max_tokens" in str(result)


def test_structured_chat_result_leaves_healthy_finish_reasons_alone():
    for finish_reason in ["success", "tool_use", "stop_sequence", None]:
        chat = _chat_with_last_turn(
            ContentJson(value={"name": "Alex", "age": 42}),
            finish_reason=finish_reason,
        )

        result = structured_chat_result(chat, Person)

        assert isinstance(result, StructuredChatResult)


def _patch_submit_turns_async(monkeypatch, responses):
    """Replace Chat._submit_turns_async() with a fake that, per call (in
    order), either raises the given exception or appends a valid assistant
    turn -- so parallel_chat_structured() can be exercised without a live
    API call."""
    from chatlas._chat import Chat

    calls = iter(responses)

    async def fake_submit_turns_async(self, user_turn, *args, **kwargs):
        response = next(calls)
        if isinstance(response, Exception):
            raise response
        self._turns.extend([user_turn, response])
        return
        yield  # pragma: no cover - makes this an async generator

    monkeypatch.setattr(Chat, "_submit_turns_async", fake_submit_turns_async)


def _ok_turn(name: str = "Alex", age: int = 42) -> AssistantTurn:
    return AssistantTurn(
        [ContentJson(value={"name": name, "age": age})],
        finish_reason="success",
    )


@pytest.mark.asyncio
async def test_parallel_chat_structured_incomplete_response_does_not_block_others(
    monkeypatch,
):
    """A truncated response is a per-prompt data problem, not a request
    failure, so it shouldn't stop later prompts from being submitted under
    the default on_error="return" (which otherwise does exactly that after
    a genuine request failure)."""
    from chatlas._turn import IncompleteResponseError

    _patch_submit_turns_async(
        monkeypatch,
        [IncompleteResponseError("Response was truncated."), _ok_turn(), _ok_turn()],
    )

    chat = ChatOpenAI(api_key="fake-key")
    results = await parallel_chat_structured(
        chat,
        ["p1", "p2", "p3"],
        Person,
        max_active=1,
        on_error="return",
    )

    assert len(results) == 3
    assert isinstance(results[0], Exception)
    assert isinstance(results[1], StructuredChatResult)
    assert isinstance(results[2], StructuredChatResult)


@pytest.mark.asyncio
async def test_parallel_chat_structured_stop_mode_raises_on_incomplete_response(
    monkeypatch,
):
    from chatlas._turn import IncompleteResponseError

    _patch_submit_turns_async(
        monkeypatch, [IncompleteResponseError("Response was truncated.")]
    )

    chat = ChatOpenAI(api_key="fake-key")
    with pytest.raises(IncompleteResponseError):
        await parallel_chat_structured(
            chat, ["p1"], Person, max_active=1, on_error="stop"
        )


@pytest.mark.asyncio
async def test_parallel_chat_structured_stop_mode_raises_on_schema_mismatch(
    monkeypatch,
):
    """A response that doesn't match `data_model` only surfaces once its
    chat has completed, well after request-level "stop" handling has already
    run, so it needs its own check."""
    mismatched_turn = AssistantTurn(
        [ContentJson(value={"name": "Alex"})],  # missing required `age`
        finish_reason="success",
    )
    _patch_submit_turns_async(monkeypatch, [mismatched_turn])

    chat = ChatOpenAI(api_key="fake-key")
    with pytest.raises(Exception):
        await parallel_chat_structured(
            chat, ["p1"], Person, max_active=1, on_error="stop"
        )


@pytest.mark.asyncio
async def test_parallel_chat_structured_malformed_json_does_not_block_others(
    monkeypatch,
):
    """Malformed (or wrong-shaped) structured-output JSON -- raised as
    IncompleteResponseError by parse_structured_json() inside a provider's
    turn construction -- is a per-prompt data problem, not a request
    failure, so it shouldn't stop later prompts under the default
    on_error="return"."""
    from chatlas._turn import IncompleteResponseError

    _patch_submit_turns_async(
        monkeypatch,
        [IncompleteResponseError("bad json"), _ok_turn(), _ok_turn()],
    )

    chat = ChatOpenAI(api_key="fake-key")
    results = await parallel_chat_structured(
        chat,
        ["p1", "p2", "p3"],
        Person,
        max_active=1,
        on_error="return",
    )

    assert len(results) == 3
    assert isinstance(results[0], Exception)
    assert isinstance(results[1], StructuredChatResult)
    assert isinstance(results[2], StructuredChatResult)


@pytest.mark.asyncio
async def test_parallel_chat_structured_stop_mode_halts_new_submissions(monkeypatch):
    """Under on_error="stop", a truncated response should stop new
    submissions immediately -- not just raise at the end after every other
    prompt has already been submitted (and billed)."""
    from chatlas._chat import Chat
    from chatlas._turn import IncompleteResponseError

    call_count = 0

    async def fake_submit_turns_async(self, user_turn, *args, **kwargs):
        nonlocal call_count
        call_count += 1
        raise IncompleteResponseError("Response was truncated.")
        yield  # pragma: no cover - makes this an async generator

    monkeypatch.setattr(Chat, "_submit_turns_async", fake_submit_turns_async)

    chat = ChatOpenAI(api_key="fake-key")
    with pytest.raises(IncompleteResponseError):
        await parallel_chat_structured(
            chat, ["p1", "p2", "p3"], Person, max_active=1, on_error="stop"
        )

    assert call_count == 1


@pytest.mark.asyncio
async def test_parallel_chat_structured_unrelated_json_decode_error_still_blocks(
    monkeypatch,
):
    """A bare json.JSONDecodeError that has nothing to do with structured
    output (e.g. a malformed HTTP response body, or a tool call's malformed
    arguments) is a genuine request failure, not a structured-extraction
    problem -- parse_structured_json() is what tags the latter as
    IncompleteResponseError, so anything else should still be treated like
    any other request failure and block later submissions under the
    default on_error="return"."""
    import json

    _patch_submit_turns_async(
        monkeypatch,
        [json.JSONDecodeError("bad json", "{", 0), _ok_turn(), _ok_turn()],
    )

    chat = ChatOpenAI(api_key="fake-key")
    results = await parallel_chat_structured(
        chat,
        ["p1", "p2", "p3"],
        Person,
        max_active=1,
        on_error="return",
    )

    assert len(results) == 3
    assert isinstance(results[0], Exception)
    assert results[1] is None
    assert results[2] is None
