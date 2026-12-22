"""Parsing tests for Snowflake responses that don't need live credentials."""

from types import SimpleNamespace
from typing import Any, Literal

import pytest
from chatlas import AssistantTurn, UserTurn
from chatlas._content import (
    ContentText,
    ContentThinking,
    ContentToolRequest,
    ContentToolResult,
)
from chatlas._model import Model
from chatlas._turn import SystemTurn, Turn

pytest.importorskip("snowflake.core")

import orjson  # noqa: E402
import snowflake.core.cortex.inference_service._generated.models as models  # noqa: E402
from chatlas._provider_snowflake import SnowflakeProvider, parse_event_data  # noqa: E402


def make_provider(cache: Literal["5m", "none"] = "5m") -> SnowflakeProvider:
    # The methods under test don't touch the connection, so skip __init__
    # (which needs one).
    provider = object.__new__(SnowflakeProvider)
    provider._cache = cache
    return provider


def test_structured_text_beside_tool_use_stays_text():
    completion = models.NonStreamingCompleteResponse.from_dict(
        {
            "choices": [
                {
                    "message": {
                        "content_list": [
                            {"type": "text", "text": "Let me check."},
                            {
                                "type": "tool_use",
                                "tool_use_id": "t1",
                                "name": "get_temp",
                                "input": '{"city": "Paris"}',
                            },
                        ]
                    }
                }
            ]
        }
    )
    assert completion is not None
    turn = make_provider()._as_turn(completion, has_data_model=True)
    assert [type(c) for c in turn.contents] == [ContentText, ContentToolRequest]


def test_thinking_block_parsed_with_signature():
    completion = models.NonStreamingCompleteResponse.from_dict(
        {
            "choices": [
                {
                    "message": {
                        "content_list": [
                            {
                                "type": "anthropic",
                                "anthropic": {
                                    "thinking": {
                                        "thinking": "reasoning text",
                                        "signature": "sig",
                                    }
                                },
                            },
                            {"type": "text", "text": "hello"},
                        ]
                    }
                }
            ]
        }
    )
    assert completion is not None
    turn = make_provider()._as_turn(completion, has_data_model=False)
    assert turn.contents == [
        ContentThinking(thinking="reasoning text", extra={"signature": "sig"}),
        ContentText(text="hello"),
    ]


def test_thinking_block_serialized_into_outgoing_request():
    turns: list[Turn] = [
        UserTurn("hi"),
        AssistantTurn(
            [
                ContentThinking(thinking="reasoning text", extra={"signature": "sig"}),
                ContentText(text="hello"),
            ]
        ),
    ]

    model = Model(name="claude-sonnet-5")
    messages = make_provider(cache="none")._as_request_messages(turns, model)

    content_list = messages[1].content_list
    assert content_list is not None
    assert content_list[0] == {
        "type": "anthropic",
        "anthropic": {"thinking": {"thinking": "reasoning text", "signature": "sig"}},
    }


def test_thinking_block_dropped_when_unreplayable():
    provider = make_provider(cache="none")
    model = Model(name="claude-sonnet-5")

    # Snowflake signs even "no visible reasoning" blocks for short prompts,
    # but rejects them when replayed.
    turns: list[Turn] = [
        AssistantTurn([ContentThinking(thinking="", extra={"signature": "sig"})])
    ]
    assert not provider._as_request_messages(turns, model)[0].content_list

    turns = [AssistantTurn([ContentThinking(thinking="reasoning text")])]
    assert not provider._as_request_messages(turns, model)[0].content_list


def test_cache_control_marks_system_and_last_turn_for_claude_model():
    turns: list[Turn] = [
        SystemTurn("be terse"),
        UserTurn("turn 1"),
        AssistantTurn([ContentText(text="reply 1")]),
        UserTurn("turn 2"),
    ]
    provider = make_provider(cache="5m")
    messages = provider._as_request_messages(turns, Model(name="claude-sonnet-5"))

    system_content = messages[0].content_list
    assert system_content is not None
    assert system_content[-1]["cache_control"] == {"type": "ephemeral"}

    # Turns in between the system prompt and the latest turn are untouched.
    assert not messages[2].content_list

    last_content = messages[-1].content_list
    assert last_content is not None
    assert last_content[-1]["cache_control"] == {"type": "ephemeral"}


def test_cache_control_disabled_with_cache_none():
    turns: list[Turn] = [SystemTurn("be terse"), UserTurn("hi")]
    provider = make_provider(cache="none")
    messages = provider._as_request_messages(turns, Model(name="claude-sonnet-5"))

    assert not messages[0].content_list
    assert not messages[1].content_list


def test_cache_control_skipped_for_non_claude_model():
    turns: list[Turn] = [SystemTurn("be terse"), UserTurn("hi")]
    provider = make_provider(cache="5m")
    messages = provider._as_request_messages(turns, Model(name="llama3.1-70b"))

    assert not messages[0].content_list
    assert not messages[1].content_list


def test_cache_control_skips_trailing_thinking_block():
    turns: list[Turn] = [
        UserTurn("hi"),
        AssistantTurn(
            [ContentThinking(thinking="reasoning", extra={"signature": "sig"})]
        ),
    ]
    provider = make_provider(cache="5m")
    messages = provider._as_request_messages(turns, Model(name="claude-sonnet-5"))

    content_list = messages[-1].content_list
    assert content_list is not None
    assert "cache_control" not in content_list[-1]


def test_cache_control_marks_trailing_tool_result_without_altering_payload():
    request = ContentToolRequest(id="t1", name="get_weather", arguments={})
    result = ContentToolResult(value="72°F and sunny", request=request)
    turns: list[Turn] = [
        UserTurn("what's the weather?"),
        AssistantTurn([request]),
        UserTurn([result]),
    ]
    provider = make_provider(cache="5m")
    messages = provider._as_request_messages(turns, Model(name="claude-sonnet-5"))

    content_list = messages[-1].content_list
    assert content_list is not None
    tool_result_block = content_list[-1]
    assert tool_result_block["type"] == "tool_results"
    assert tool_result_block["tool_results"] == {
        "tool_use_id": "t1",
        "name": "get_weather",
        "content": [{"type": "text", "text": "72°F and sunny"}],
    }
    assert tool_result_block["cache_control"] == {"type": "ephemeral"}


def test_stream_merge_concatenates_thinking_and_signature_fragments():
    chunks = [
        thinking_chunk({"thinking": "step "}),
        thinking_chunk({"thinking": "one"}),
        thinking_chunk({"signature": "sig-part-1"}),
        thinking_chunk({"signature": "-part-2"}),
    ]

    content_list = merge_chunks(chunks)

    assert len(content_list) == 1
    assert content_list[0]["anthropic"]["thinking"] == {
        "thinking": "step one",
        "signature": "sig-part-1-part-2",
    }


def test_stream_merge_keeps_interleaved_blocks_apart():
    chunks = [
        text_chunk("text "),
        text_chunk("A"),
        thinking_chunk({"thinking": "thought A", "signature": "sig-A"}),
        text_chunk("text B"),
        thinking_chunk({"thinking": "thought B", "signature": "sig-B"}),
    ]

    content_list = merge_chunks(chunks)

    assert content_list == [
        {"type": "text", "text": "text A"},
        {
            "type": "anthropic",
            "anthropic": {"thinking": {"thinking": "thought A", "signature": "sig-A"}},
        },
        {"type": "text", "text": "text B"},
        {
            "type": "anthropic",
            "anthropic": {"thinking": {"thinking": "thought B", "signature": "sig-B"}},
        },
    ]


def test_stream_merge_ignores_trailing_empty_text():
    chunks = [
        text_chunk("Let me check."),
        make_chunk(
            {
                "type": "tool_use",
                "tool_use_id": "toolu_1",
                "name": "get_weather",
                "content_list": [{"tool_use_id": "toolu_1", "name": "get_weather"}],
                "text": "",
            }
        ),
        make_chunk(
            {
                "type": "tool_use",
                "input": "{}",
                "content_list": [{"input": "{}"}],
                "text": "",
            }
        ),
        text_chunk(""),
    ]

    content_list = merge_chunks(chunks)

    assert [c.get("type") for c in content_list] == ["text", "tool_use"]


def test_parse_event_data_stream_attaches_nonempty_usage():
    data = orjson.dumps(
        {
            "choices": [{"delta": {"type": "text", "content_list": [], "text": ""}}],
            "usage": {
                "prompt_tokens": 15,
                "completion_tokens": 5,
                "total_tokens": 7891,
                "cache_write_input_tokens": 7871,
            },
        }
    ).decode("utf-8")

    chunk = parse_event_data(data, stream=True)

    usage = getattr(chunk, "usage", None)
    assert usage is not None
    assert usage.prompt_tokens == 15
    assert usage.cache_write_input_tokens == 7871


def test_parse_event_data_stream_ignores_empty_usage():
    data = orjson.dumps(
        {
            "choices": [{"delta": {"type": "text", "content_list": [], "text": ""}}],
            "usage": {},
        }
    ).decode("utf-8")

    chunk = parse_event_data(data, stream=True)

    assert getattr(chunk, "usage", None) is None


def test_stream_merge_carries_usage_from_later_chunk_onto_completion():
    chunk1 = text_chunk("OK")
    chunk2 = text_chunk("")
    object.__setattr__(
        chunk2,
        "usage",
        models.Usage(
            prompt_tokens=15, completion_tokens=5, cache_write_input_tokens=7871
        ),
    )

    provider = make_provider()
    completion = provider.stream_merge_chunks(None, chunk1)
    completion = provider.stream_merge_chunks(completion, chunk2)

    usage = getattr(completion, "usage", None)
    assert usage is not None
    assert usage.prompt_tokens == 15
    assert usage.cache_write_input_tokens == 7871


def test_stream_turn_preserves_usage_for_token_counting():
    data1 = orjson.dumps(
        {
            "choices": [
                {
                    "delta": {
                        "type": "text",
                        "text": "OK",
                        "content_list": [{"type": "text", "text": "OK"}],
                    }
                }
            ],
            "usage": {},
        }
    ).decode("utf-8")
    data2 = orjson.dumps(
        {
            "choices": [
                {
                    "delta": {
                        "type": "text",
                        "text": "",
                        "content_list": [{"type": "text", "text": ""}],
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 15,
                "completion_tokens": 5,
                "cache_write_input_tokens": 7871,
            },
        }
    ).decode("utf-8")

    provider = make_provider()
    completion = provider.stream_merge_chunks(
        None, parse_event_data(data1, stream=True)
    )
    completion = provider.stream_merge_chunks(
        completion, parse_event_data(data2, stream=True)
    )
    turn = provider.stream_turn(completion, has_data_model=False)

    assert turn.completion is not None
    tokens = provider.value_tokens(turn.completion)
    assert tokens == (15 + 7871, 5, 0)


def test_value_tokens_reports_cache_write():
    completion = models.NonStreamingCompleteResponse.from_dict(
        {
            "choices": [{"message": {"content_list": []}}],
            "usage": {
                "prompt_tokens": 15,
                "completion_tokens": 5,
                "cache_write_input_tokens": 7871,
            },
        }
    )
    tokens = make_provider().value_tokens(completion)
    assert tokens == (15 + 7871, 5, 0)


def test_value_tokens_reports_cache_read():
    completion = models.NonStreamingCompleteResponse.from_dict(
        {
            "choices": [{"message": {"content_list": []}}],
            "usage": {
                "prompt_tokens": 15,
                "completion_tokens": 5,
                "cache_read_input_tokens": 7871,
            },
        }
    )
    tokens = make_provider().value_tokens(completion)
    assert tokens == (15, 5, 7871)


def test_value_tokens_no_cache():
    completion = models.NonStreamingCompleteResponse.from_dict(
        {
            "choices": [{"message": {"content_list": []}}],
            "usage": {"prompt_tokens": 15, "completion_tokens": 5},
        }
    )
    tokens = make_provider().value_tokens(completion)
    assert tokens == (15, 5, 0)


def make_chunk(delta: dict[str, Any]) -> Any:
    # stream_merge_chunks only reads .choices[0].delta, so a SimpleNamespace
    # stands in for snowflake-core's (hard to construct) streaming model.
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


def text_chunk(text: str) -> Any:
    return make_chunk(
        {"type": "text", "text": text, "content_list": [{"type": "text", "text": text}]}
    )


def thinking_chunk(thinking: dict[str, str]) -> Any:
    return make_chunk(
        {
            "type": "anthropic",
            "content_list": [
                {"type": "anthropic", "anthropic": {"thinking": thinking}}
            ],
        }
    )


def merge_chunks(chunks: list[Any]) -> list[dict[str, Any]]:
    provider = make_provider()
    completion = None
    for chunk in chunks:
        completion = provider.stream_merge_chunks(completion, chunk)
    assert completion is not None and completion.choices is not None
    delta = completion.choices[0].delta
    assert delta is not None
    return delta["content_list"]
