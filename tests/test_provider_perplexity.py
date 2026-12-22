from typing import cast

import pytest
from chatlas import ChatPerplexity
from chatlas._provider_perplexity import PerplexityProvider
from chatlas.types import Model as ChatlasModel
from openai.types.chat import ChatCompletion

MODEL = ChatlasModel(name="sonar")


@pytest.mark.vcr
def test_perplexity_simple_request():
    chat = ChatPerplexity(
        model="sonar",
        system_prompt="Be as terse as possible; no punctuation",
    )
    chat.chat("What is 1 + 1?")
    turn = chat.get_last_turn()
    assert turn is not None
    assert turn.tokens is not None
    assert len(turn.tokens) == 3
    assert turn.tokens[0] >= 1
    assert turn.finish_reason == "success"
    # The recorded cassette's `usage.cost.total_cost`; verifying it reaches
    # `Turn.cost` (rather than just unit-testing `value_cost()` in isolation)
    # confirms the real response-parsing path wires it through, and that
    # `get_cost()` no longer raises `KeyError` for a provider with no
    # bundled price-table entry.
    assert turn.cost is not None
    assert turn.cost > 0
    assert chat.get_cost() == turn.cost


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_perplexity_simple_streaming_request():
    chat = ChatPerplexity(
        model="sonar",
        system_prompt="Be as terse as possible; no punctuation",
    )
    res = []
    async for x in await chat.stream_async("What is 1 + 1?"):
        res.append(x)
    assert "2" in "".join(res)
    turn = chat.get_last_turn()
    assert turn is not None
    assert turn.finish_reason == "success"
    assert turn.cost is not None
    assert turn.cost > 0


def _completion_with_cost(cost: object) -> "ChatCompletion":
    return ChatCompletion.construct(
        id="c1",
        object="chat.completion",
        created=0,
        model="sonar",
        choices=[
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "hi"},
            }
        ],
        usage={
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "cost": cost,
        },
    )


def test_perplexity_cost_prefers_reported_total_cost():
    provider = PerplexityProvider(api_key="fake")
    completion = _completion_with_cost({"total_cost": 0.00384, "request_cost": 0.0025})
    assert provider.value_cost(completion, model=MODEL) == 0.00384


def test_perplexity_cost_reads_streamed_completion_dict():
    provider = PerplexityProvider(api_key="fake")
    completion = _completion_with_cost(
        {"total_cost": 0.00384, "request_cost": 0.0025}
    ).model_dump()
    assert provider.value_cost(cast(ChatCompletion, completion), model=MODEL) == 0.00384


def test_perplexity_cost_zero_is_preserved():
    provider = PerplexityProvider(api_key="fake")
    completion = _completion_with_cost({"total_cost": 0.0})
    assert provider.value_cost(completion, model=MODEL) == 0.0


@pytest.mark.parametrize(
    "bad_cost",
    [
        None,
        "not-a-dict",
        {},
        {"total_cost": "not-a-number"},
        {"total_cost": float("nan")},
        {"total_cost": float("inf")},
        {"total_cost": 10**400},  # too large for float(); isfinite() would overflow
    ],
)
def test_perplexity_cost_falls_back_when_reported_value_is_invalid(bad_cost):
    # No static price row exists for Perplexity, so the fallback is `None`
    # (unknown), not a fabricated zero.
    provider = PerplexityProvider(api_key="fake")
    completion = _completion_with_cost(bad_cost)
    assert provider.value_cost(completion, model=MODEL) is None


def test_perplexity_cost_missing_usage_falls_back():
    completion = ChatCompletion.construct(
        id="c1",
        object="chat.completion",
        created=0,
        model="sonar",
        choices=[
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "hi"},
            }
        ],
        usage=None,
    )
    provider = PerplexityProvider(api_key="fake")
    assert provider.value_cost(completion, model=MODEL) is None
