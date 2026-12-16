"""
Deterministic, credential-free coverage of ChatSnowflake()'s extended-thinking
handling (request serialization and streaming-delta merge).

tests/test_provider_snowflake.py skips at module level without live Snowflake
credentials, so it can't provide CI regression coverage. The methods tested
here don't touch the Snowflake connection or REST client, so SnowflakeProvider
is constructed via __new__ to bypass that.
"""

from types import SimpleNamespace
from typing import Any

from chatlas import AssistantTurn, UserTurn
from chatlas._content import ContentText, ContentThinking
from chatlas._provider_snowflake import SnowflakeProvider
from chatlas._turn import Turn


def make_provider() -> SnowflakeProvider:
    return SnowflakeProvider.__new__(SnowflakeProvider)


def test_thinking_block_serialized_into_outgoing_request():
    provider = make_provider()
    turns: list[Turn] = [
        UserTurn("hi"),
        AssistantTurn(
            [
                ContentThinking(thinking="reasoning text", extra={"signature": "sig"}),
                ContentText(text="hello"),
            ]
        ),
    ]

    messages = provider._as_request_messages(turns)

    content_list = messages[1].content_list
    assert content_list is not None
    assert content_list[0] == {
        "type": "anthropic",
        "anthropic": {"thinking": {"thinking": "reasoning text", "signature": "sig"}},
    }


def test_thinking_block_dropped_when_unreplayable():
    provider = make_provider()

    # Empty thinking text (Snowflake signs even "no visible reasoning" blocks
    # for short prompts) can't be replayed -- Snowflake rejects it outright.
    turns: list[Turn] = [
        AssistantTurn(
            [ContentThinking(thinking="", extra={"signature": "sig"})],
        )
    ]
    messages = provider._as_request_messages(turns)
    assert not messages[0].content_list

    # Missing signature: nothing to replay either.
    turns = [AssistantTurn([ContentThinking(thinking="reasoning text")])]
    messages = provider._as_request_messages(turns)
    assert not messages[0].content_list


def make_chunk(delta: dict) -> Any:
    # stream_merge_chunks only ever accesses .choices[0].delta (dict-like) on
    # its arguments, so a SimpleNamespace stands in for the real (privately
    # generated, hard to construct) snowflake-core pydantic model.
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


def test_stream_merge_concatenates_thinking_and_signature_fragments():
    provider = make_provider()

    start = make_chunk(
        {
            "type": "anthropic",
            "content_list": [
                {"type": "anthropic", "anthropic": {"thinking": {"thinking": "step "}}}
            ],
        }
    )
    more_thinking = make_chunk(
        {
            "type": "anthropic",
            "content_list": [
                {"type": "anthropic", "anthropic": {"thinking": {"thinking": "one"}}}
            ],
        }
    )
    signature = make_chunk(
        {
            "type": "anthropic",
            "content_list": [
                {
                    "type": "anthropic",
                    "anthropic": {"thinking": {"signature": "sig-part-1"}},
                }
            ],
        }
    )
    more_signature = make_chunk(
        {
            "type": "anthropic",
            "content_list": [
                {
                    "type": "anthropic",
                    "anthropic": {"thinking": {"signature": "-part-2"}},
                }
            ],
        }
    )

    completion = provider.stream_merge_chunks(None, start)
    completion = provider.stream_merge_chunks(completion, more_thinking)
    completion = provider.stream_merge_chunks(completion, signature)
    completion = provider.stream_merge_chunks(completion, more_signature)

    assert completion is not None and completion.choices is not None
    # .delta is typed Optional on the real model; our fixtures always set it.
    content_list = completion.choices[0].delta["content_list"]  # type: ignore[reportOptionalSubscript]
    assert len(content_list) == 1
    assert content_list[0]["anthropic"]["thinking"] == {
        "thinking": "step one",
        "signature": "sig-part-1-part-2",
    }


def test_stream_merge_keeps_separate_thinking_blocks_apart():
    """A completed thinking block followed by other content, then a second
    thinking block, must not merge into the first (#431 review comment)."""
    provider = make_provider()

    thought_a = make_chunk(
        {
            "type": "anthropic",
            "content_list": [
                {
                    "type": "anthropic",
                    "anthropic": {
                        "thinking": {"thinking": "thought A", "signature": "sig-A"}
                    },
                }
            ],
        }
    )
    text = make_chunk(
        {
            "type": "text",
            "text": "answer",
            "content_list": [{"type": "text", "text": "answer"}],
        }
    )
    thought_b = make_chunk(
        {
            "type": "anthropic",
            "content_list": [
                {
                    "type": "anthropic",
                    "anthropic": {
                        "thinking": {"thinking": "thought B", "signature": "sig-B"}
                    },
                }
            ],
        }
    )

    completion = provider.stream_merge_chunks(None, thought_a)
    completion = provider.stream_merge_chunks(completion, text)
    completion = provider.stream_merge_chunks(completion, thought_b)

    assert completion is not None and completion.choices is not None
    # .delta is typed Optional on the real model; our fixtures always set it.
    content_list = completion.choices[0].delta["content_list"]  # type: ignore[reportOptionalSubscript]
    anthropic_items = [c for c in content_list if c["type"] == "anthropic"]
    assert len(anthropic_items) == 2
    assert anthropic_items[0]["anthropic"]["thinking"] == {
        "thinking": "thought A",
        "signature": "sig-A",
    }
    assert anthropic_items[1]["anthropic"]["thinking"] == {
        "thinking": "thought B",
        "signature": "sig-B",
    }
