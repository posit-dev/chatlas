import json
from types import SimpleNamespace
from typing import Any, Optional, cast

import pytest
from chatlas import (
    AssistantTurn,
    ChatAnthropic,
    ChatGoogle,
    ChatOpenAI,
    UserTurn,
    _prices,
)
from chatlas._model import Model
from chatlas._prices import prices_bundled
from chatlas._provider_openai import OpenAIProvider
from chatlas._provider_openai_azure import OpenAIAzureProvider
from chatlas._tokens import (
    get_price_info,
    get_token_cost,
    token_usage,
    tokens_log,
    tokens_reset,
)
from chatlas._turn import StructuredOutputError
from chatlas.types import ContentToolRequest, ContentToolResult
from pydantic import BaseModel

from .conftest import make_vcr_config


# Allow tiktoken to download encoding files from openaipublic.blob.core.windows.net
@pytest.fixture(scope="module")
def vcr_config():
    config = make_vcr_config()
    config["ignore_hosts"] = ["openaipublic.blob.core.windows.net"]
    return config


def test_tokens_method():
    chat = ChatOpenAI(api_key="fake_key")
    assert len(chat.get_tokens()) == 0

    chat = ChatOpenAI()
    chat.set_turns(
        [
            UserTurn("Hi"),
            AssistantTurn("Hello", tokens=(2, 10, 0)),
        ]
    )

    assert chat.get_tokens() == [
        {"role": "user", "tokens": 2, "tokens_cached": 0, "tokens_total": 2},
        {"role": "assistant", "tokens": 10, "tokens_cached": 0, "tokens_total": 10},
    ]

    chat = ChatOpenAI()
    chat.set_turns(
        [
            UserTurn("Hi"),
            AssistantTurn("Hello", tokens=(2, 10, 0)),
            UserTurn("Hi"),
            AssistantTurn("Hello", tokens=(14, 10, 0)),
        ],
    )

    assert chat.get_tokens() == [
        {"role": "user", "tokens": 2, "tokens_cached": 0, "tokens_total": 2},
        {"role": "assistant", "tokens": 10, "tokens_cached": 0, "tokens_total": 10},
        {"role": "user", "tokens": 2, "tokens_cached": 0, "tokens_total": 14},
        {"role": "assistant", "tokens": 10, "tokens_cached": 0, "tokens_total": 10},
    ]

    chat2 = ChatOpenAI()
    chat2.set_turns(
        [
            UserTurn("Hi"),
            AssistantTurn("Hello", tokens=(2, 10, 0)),
            UserTurn("Hi"),
            AssistantTurn("Hello", tokens=(12, 10, 2)),
        ],
    )
    assert chat2.get_tokens() == [
        {"role": "user", "tokens": 2, "tokens_cached": 0, "tokens_total": 2},
        {"role": "assistant", "tokens": 10, "tokens_cached": 0, "tokens_total": 10},
        {"role": "user", "tokens": 2, "tokens_cached": 2, "tokens_total": 14},
        {"role": "assistant", "tokens": 10, "tokens_cached": 0, "tokens_total": 10},
    ]


def test_get_tokens_counts_new_input_after_a_cache_hit():
    chat = ChatOpenAI(api_key="fake_key")
    chat.set_turns(
        [
            UserTurn("Long prompt"),
            AssistantTurn("Hello", tokens=(4000, 5, 0)),
            UserTurn("Follow-up"),
            AssistantTurn("Hi", tokens=(15, 5, 4000)),
        ]
    )

    assert chat.get_tokens()[2] == {
        "role": "user",
        "tokens": 10,
        "tokens_cached": 4000,
        "tokens_total": 4015,
    }


def test_get_tokens_tolerates_trailing_user_turn():
    # A conversation can end with a user turn that has no completed
    # assistant response yet (e.g. after a failed request or add_turn())
    chat = ChatOpenAI()
    chat.set_turns(
        [
            UserTurn("Hi"),
            AssistantTurn("Hello", tokens=(2, 10, 0)),
            UserTurn("Are you there?"),
        ]
    )
    assert chat.get_tokens() == [
        {"role": "user", "tokens": 2, "tokens_cached": 0, "tokens_total": 2},
        {"role": "assistant", "tokens": 10, "tokens_cached": 0, "tokens_total": 10},
    ]


def test_get_tokens_with_only_a_user_turn():
    chat = ChatOpenAI()
    chat.set_turns([UserTurn("Hi")])
    assert chat.get_tokens() == []


def test_get_tokens_tolerates_consecutive_assistant_turns():
    chat = ChatOpenAI()
    chat.set_turns(
        [
            UserTurn("Hi"),
            AssistantTurn("Hello", tokens=(2, 10, 0)),
            AssistantTurn("Hello again", tokens=(20, 5, 0)),
        ]
    )
    assert chat.get_tokens() == [
        {"role": "user", "tokens": 2, "tokens_cached": 0, "tokens_total": 2},
        {"role": "assistant", "tokens": 10, "tokens_cached": 0, "tokens_total": 10},
        {"role": "user", "tokens": 8, "tokens_cached": 0, "tokens_total": 20},
        {"role": "assistant", "tokens": 5, "tokens_cached": 0, "tokens_total": 5},
    ]


def test_get_tokens_with_tool_loop():
    # Tool calls produce user turns holding tool results; token accounting
    # should treat them like any other user turn
    request = ContentToolRequest(id="x1", name="my_tool", arguments={})
    chat = ChatOpenAI()
    chat.set_turns(
        [
            UserTurn("Hi"),
            AssistantTurn([request], tokens=(10, 5, 0)),
            UserTurn([ContentToolResult(value=1, request=request)]),
            AssistantTurn("The answer is 1", tokens=(30, 10, 0)),
        ]
    )
    assert chat.get_tokens() == [
        {"role": "user", "tokens": 10, "tokens_cached": 0, "tokens_total": 10},
        {"role": "assistant", "tokens": 5, "tokens_cached": 0, "tokens_total": 5},
        {"role": "user", "tokens": 15, "tokens_cached": 0, "tokens_total": 30},
        {"role": "assistant", "tokens": 10, "tokens_cached": 0, "tokens_total": 10},
    ]


def test_get_tokens_raises_without_token_counts():
    chat = ChatOpenAI()
    chat.set_turns([UserTurn("Hi"), AssistantTurn("Hello")])
    with pytest.raises(ValueError, match="token counts"):
        chat.get_tokens()


@pytest.mark.vcr
def test_token_count_method():
    chat = ChatOpenAI(model="gpt-4o-mini")
    assert chat.token_count("What is 1 + 1?") == 15

    chat = ChatAnthropic(model="claude-haiku-5-5")
    assert chat.token_count("What is 1 + 1?") == 17

    chat = ChatGoogle(model="gemini-2.5-flash")
    assert chat.token_count("What is 1 + 1?") == 9


def test_get_token_prices():
    chat = ChatOpenAI(model="gpt-5.4")
    pricing = get_price_info(chat.provider.name, chat.model)
    assert pricing is not None
    assert pricing["provider"] == "OpenAI"
    assert pricing["model"] == "gpt-5.4"
    assert "input" in pricing
    assert isinstance(pricing["input"], (int, float))
    # cached_input and output might be optional
    if "cached_input" in pricing:
        assert isinstance(pricing["cached_input"], (int, float))
    if "output" in pricing:
        assert isinstance(pricing["output"], (int, float))


def test_get_token_cost():
    chat = ChatOpenAI(model="gpt-5.4")
    price = get_token_cost(chat.provider.name, chat.model, (10, 50, 0))
    assert isinstance(price, float)
    assert price > 0

    chat = ChatOpenAI(model="ABCD")
    price = get_token_cost(chat.provider.name, chat.model, (10, 50, 0))
    assert price is None


def test_get_token_cost_handles_missing_input_price():
    """Some models (e.g. output-only video generation) have no `input` price."""
    pricing_list = prices_bundled()["data"]

    entry = next((p for p in pricing_list if "input" not in p), None)
    assert entry is not None, "expected at least one price entry without 'input'"

    cost = get_token_cost(entry["provider"], entry["model"], (10, 50, 0))
    assert cost is not None


def test_usage_is_none():
    tokens_reset()
    assert token_usage() is None


def test_can_retrieve_and_log_tokens():
    tokens_reset()

    provider = OpenAIProvider(api_key="fake_key")
    tokens_log(provider, "gpt-4.1", (10, 50, 0), 0.5)
    tokens_log(provider, "gpt-4.1", (0, 10, 0), 0.25)
    usage = token_usage()
    assert usage is not None
    assert len(usage) == 1
    assert usage[0]["name"] == "OpenAI"
    assert usage[0]["input"] == 10
    assert usage[0]["output"] == 60
    assert usage[0]["cost"] == 0.75

    provider2 = OpenAIAzureProvider(
        api_key="fake_key", endpoint="foo", deployment_id="test", api_version="bar"
    )

    tokens_log(provider2, "test", (5, 25, 0), None)
    usage = token_usage()
    assert usage is not None
    assert len(usage) == 2
    assert usage[1]["name"] == "Azure/OpenAI"
    assert usage[1]["input"] == 5
    assert usage[1]["output"] == 25
    assert usage[1]["cost"] is None

    tokens_reset()


class TokenPricePydantic(BaseModel):
    """
    Pydantic model that corresponds to the TokenPrice TypedDict.
    Used for validation of the prices.json data.
    """

    provider: str
    model: str
    cached_input: Optional[float] = None  # Not all models have cached input
    input: Optional[float] = None
    output: Optional[float] = None  # Made optional for embedding models
    variant: Optional[str] = None


def test_prices_json_validates_against_typeddict():
    pricing_list = prices_bundled()["data"]

    try:
        validated_entries = [TokenPricePydantic(**entry) for entry in pricing_list]
    except Exception as e:
        raise AssertionError(f"Validation failed for prices.json: {e}")

    assert len(validated_entries) == len(pricing_list)


def test_get_price_info_with_variants():
    """Test pricing variant lookup and fallback behavior."""
    # gpt-4o has baseline, 'batches', and 'priority' variants

    # Test baseline (empty variant)
    baseline = get_price_info("OpenAI", "gpt-4o", variant="")
    assert baseline is not None
    assert "input" in baseline and baseline["input"] == 2.5
    assert "output" in baseline and baseline["output"] == 10
    assert baseline.get("variant", "") == ""

    # Test specific variant
    batches = get_price_info("OpenAI", "gpt-4o", variant="batches")
    assert batches is not None
    assert "input" in batches and batches["input"] == 1.25  # 50% discount
    assert "output" in batches and batches["output"] == 5
    assert batches.get("variant") == "batches"

    priority = get_price_info("OpenAI", "gpt-4o", variant="priority")
    assert priority is not None
    assert "input" in priority and priority["input"] == 4.25  # Higher price
    assert "output" in priority and priority["output"] == 17
    assert priority.get("variant") == "priority"

    # Test fallback: non-existent variant should fall back to baseline
    fallback = get_price_info("OpenAI", "gpt-4o", variant="nonexistent_variant")
    assert fallback is not None
    assert "input" in fallback and fallback["input"] == 2.5  # Should match baseline
    assert fallback.get("variant", "") == ""

    # Test no fallback when variant not specified and model not found
    unknown = get_price_info("OpenAI", "unknown-model", variant="")
    assert unknown is None


def test_get_token_cost_with_variants():
    """Test cost calculation with different pricing variants."""
    tokens = (1_000_000, 1_000_000, 0)  # 1M input, 1M output, 0 cached

    # Baseline pricing
    baseline_cost = get_token_cost("OpenAI", "gpt-4o", tokens, variant="")
    assert baseline_cost is not None
    expected_baseline = (1_000_000 * 2.5 / 1e6) + (1_000_000 * 10 / 1e6)
    assert baseline_cost == expected_baseline  # $2.50 + $10 = $12.50

    # Batches pricing (cheaper)
    batches_cost = get_token_cost("OpenAI", "gpt-4o", tokens, variant="batches")
    assert batches_cost is not None
    expected_batches = (1_000_000 * 1.25 / 1e6) + (1_000_000 * 5 / 1e6)
    assert batches_cost == expected_batches  # $1.25 + $5 = $6.25

    # Priority pricing (more expensive)
    priority_cost = get_token_cost("OpenAI", "gpt-4o", tokens, variant="priority")
    assert priority_cost is not None
    expected_priority = (1_000_000 * 4.25 / 1e6) + (1_000_000 * 17 / 1e6)
    assert priority_cost == expected_priority  # $4.25 + $17 = $21.25

    # Verify ordering: batches < baseline < priority
    assert batches_cost < baseline_cost < priority_cost


@pytest.mark.parametrize(
    "tokens, rates",
    [
        # The limit is "over 100k", so exactly 100k gets the base rates.
        ((100_000, 10, 0), (0.1, 0.5, 0.01)),
        ((100_001, 10, 0), (0.5, 2.5, 0.05)),
        # Cached tokens count toward the limit.
        ((60_000, 10, 40_000), (0.1, 0.5, 0.01)),
        ((60_000, 10, 40_001), (0.5, 2.5, 0.05)),
    ],
)
def test_get_token_cost_long_prompt(tokens, rates):
    cost = get_token_cost("Anthropic", "claude-haiku-5-5", tokens)
    assert cost == pytest.approx(sum(t * r for t, r in zip(tokens, rates)) / 1e6)


@pytest.mark.parametrize(
    "model, variant, rates",
    [
        ("gpt-5.6", "priority", (20, 90)),
        # OpenAI reports "default" for standard pricing, which has no row.
        ("gpt-5.6", "default", (10, 45)),
        # No long-prompt priority rate, so this keeps the regular one.
        ("gpt-5.4", "priority", (5, 30)),
    ],
)
def test_get_token_cost_long_prompt_with_variant(model, variant, rates):
    cost = get_token_cost("OpenAI", model, (300_000, 1000, 0), variant)
    assert cost == pytest.approx((300_000 * rates[0] + 1000 * rates[1]) / 1e6)


def test_get_token_cost_long_prompt_from_updated_cache(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
):
    """Long-prompt rates also apply to prices from `models_update_prices()`, not just the bundled ones."""
    cache_path = tmp_path / "prices.json"
    monkeypatch.setattr(_prices, "prices_cache_path", lambda: cache_path)
    _prices.prices_get.cache_clear()

    data = [
        {"provider": "Acme", "model": "test-model", "input": 1.0, "output": 2.0},
        {
            "provider": "Acme",
            "model": "test-model",
            "variant": "above_10k_tokens",
            "input": 5.0,
            "output": 2.0,
        },
    ]
    cache_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "updated_at": "2999-01-01T00:00:00Z",
                "data": data,
            }
        )
    )

    try:
        below = get_token_cost("Acme", "test-model", (10_000, 0, 0))
        assert below == pytest.approx(10_000 * 1.0 / 1e6)

        above = get_token_cost("Acme", "test-model", (10_001, 0, 0))
        assert above == pytest.approx(10_001 * 5.0 / 1e6)
    finally:
        _prices.prices_get.cache_clear()


def test_tokens_log_keeps_cost_when_a_later_turn_has_none():
    tokens_reset()

    provider = OpenAIProvider(api_key="fake_key")
    tokens_log(provider, "gpt-4o", (100, 50, 0), 0.5)
    tokens_log(provider, "gpt-4o", (10, 5, 0), None)

    usage = token_usage()
    assert usage is not None
    assert usage[0]["input"] == 110
    assert usage[0]["cost"] == 0.5

    tokens_reset()


def test_provider_value_cost():
    """Test Provider.value_cost() method."""
    provider = OpenAIProvider(api_key="fake_key")

    # Test with pre-computed tokens (completion=None is valid when tokens provided)
    tokens = (1000, 500, 0)
    cost = provider.value_cost(
        completion=None, tokens=tokens, model=Model(name="gpt-4o")
    )
    assert cost is not None
    expected = (1000 * 2.5 / 1e6) + (500 * 10 / 1e6)
    assert cost == expected

    # Test with unknown model returns None
    provider_unknown = OpenAIProvider(api_key="fake_key")
    cost_unknown = provider_unknown.value_cost(
        completion=None, tokens=tokens, model=Model(name="unknown-model")
    )
    assert cost_unknown is None


class Name(BaseModel):
    name: str


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("is_async", [False, True])
async def test_unusable_structured_response_still_logs_tokens(
    stream: bool, is_async: bool
):
    tokens_reset()
    chat = ChatOpenAI(api_key="fake_key", model="gpt-4.1")
    completion = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
        ),
        service_tier=None,
    )

    def perform(*args, **kwargs):
        return iter([completion]) if stream else completion

    async def perform_async(*args, **kwargs):
        if not stream:
            return completion

        async def chunks():
            yield completion

        return chunks()

    def unusable(*args, **kwargs):
        raise StructuredOutputError("truncated")

    provider = cast(Any, chat.provider)
    provider.chat_perform = perform
    provider.chat_perform_async = perform_async
    provider.stream_content = lambda *args, **kwargs: []
    provider.stream_merge_chunks = lambda result, chunk: chunk
    provider.stream_turn = unusable
    provider.value_turn = unusable

    with pytest.raises(StructuredOutputError):
        if is_async:
            await chat.chat_structured_async("hi", data_model=Name, stream=stream)
        else:
            chat.chat_structured("hi", data_model=Name, stream=stream)

    usage = token_usage()
    assert usage is not None
    assert (usage[0]["input"], usage[0]["output"]) == (10, 5)
    assert usage[0]["cost"] is not None
    tokens_reset()
