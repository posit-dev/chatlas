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
