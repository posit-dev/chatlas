import pytest
from chatlas import ChatOpenRouter
from chatlas._provider_openrouter import OpenRouterProvider, openrouter_rate
from chatlas.types import Model as ChatlasModel
from openai.types.chat import ChatCompletion
from openai.types.model import Model
from pydantic import BaseModel

from .conftest import (
    assert_data_extraction,
    assert_images_inline,
    assert_images_remote,
    assert_tools_simple,
)

MODEL = ChatlasModel(name="openai/gpt-4o-mini")


@pytest.mark.vcr
def test_openrouter_simple_request():
    chat = ChatOpenRouter(
        model="openai/gpt-4o-mini-2024-07-18",
        system_prompt="Be as terse as possible; no punctuation",
    )
    chat.chat("What is 1 + 1?")
    turn = chat.get_last_turn()
    assert turn is not None
    assert turn.tokens is not None
    assert len(turn.tokens) == 3
    assert turn.tokens[0] >= 1
    assert turn.finish_reason == "success"
    # The recorded cassette's `usage.cost` is 0.00000465; verifying it reaches
    # `Turn.cost` (rather than just unit-testing `value_cost()` in isolation)
    # confirms the real response-parsing path wires it through.
    assert turn.cost == 0.00000465


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_openrouter_simple_streaming_request():
    chat = ChatOpenRouter(
        model="openai/gpt-4o-mini-2024-07-18",
        system_prompt="Be as terse as possible; no punctuation",
    )
    res = []
    async for x in await chat.stream_async("What is 1 + 1?"):
        res.append(x)
    assert "2" in "".join(res)
    turn = chat.get_last_turn()
    assert turn is not None
    assert turn.finish_reason == "success"
    assert turn.cost == 0.00000465


@pytest.mark.vcr
def test_openrouter_tool_variations():
    def chat_fun(**kwargs):
        return ChatOpenRouter(model="openai/gpt-4o-mini-2024-07-18", **kwargs)

    assert_tools_simple(chat_fun)


@pytest.mark.vcr
def test_data_extraction():
    def chat_fun(**kwargs):
        return ChatOpenRouter(model="openai/gpt-4o-mini-2024-07-18", **kwargs)

    assert_data_extraction(chat_fun)


@pytest.mark.vcr
def test_openrouter_images():
    def chat_fun(**kwargs):
        return ChatOpenRouter(model="openai/gpt-4o-mini-2024-07-18", **kwargs)

    assert_images_inline(chat_fun)
    assert_images_remote(chat_fun)


@pytest.mark.vcr
def test_openrouter_list_models():
    chat = ChatOpenRouter(api_key="fake")
    models = chat.list_models()
    assert models is not None
    assert len(models) > 0
    assert "id" in models[0]

    # The generic OpenAI-compatible listing has no pricing for OpenRouter (it's
    # not in chatlas's static price snapshot), so this would otherwise be all
    # `None`; the OpenRouter-specific parser below should surface real rates.
    assert any(m.get("input") is not None for m in models)
    assert any(m.get("output") is not None for m in models)
    assert any(m.get("cached_input") is not None for m in models)
    for m in models:
        assert isinstance(m["id"], str)
        assert m.get("name")
        for key in ("input", "output", "cached_input"):
            rate = m.get(key)
            assert rate is None or rate >= 0

    # Check one model's three rates individually (distinct, non-zero values),
    # so a field swap (e.g. `output` <-> `cached_input`) can't pass silently.
    minimax = next(m for m in models if m["id"] == "minimax/minimax-m2.1")
    assert minimax["input"] == 0.3
    assert minimax["output"] == 1.2
    assert minimax["cached_input"] == 0.03
    assert minimax["max_context_length"] == 204800


def test_openrouter_list_models_preserves_owned_by_when_present():
    # OpenRouter's own /models response has no `owned_by`, but a server
    # reached through a custom `base_url` might still report one.
    provider = OpenRouterProvider(api_key="fake")
    model = Model.model_construct(id="m1", created=0, owned_by="acme")
    provider._client.models.list = lambda: [model]  # type: ignore
    info = provider.list_models()[0]
    assert info["owned_by"] == "acme"


def test_openrouter_list_models_omits_owned_by_when_absent():
    provider = OpenRouterProvider(api_key="fake")
    model = Model.model_construct(id="m1", created=0)
    provider._client.models.list = lambda: [model]  # type: ignore
    info = provider.list_models()[0]
    assert "owned_by" not in info


class _Person(BaseModel):
    name: str
    age: int | None = None


def _structured_request_args(provider: OpenRouterProvider):
    return provider._chat_perform_args(
        stream=False,
        turns=[],
        tools={},
        data_model=_Person,
        model=MODEL,
    )


def test_openrouter_strict_false_is_sent_explicitly():
    # OpenRouter treats a missing `strict` as `True` for OpenAI-backed models,
    # which rejects schemas with optional properties, so chatlas must always
    # send the flag explicitly rather than omitting it when `False`.
    provider = OpenRouterProvider(api_key="fake", strict=False)
    args = _structured_request_args(provider)
    json_schema = args["response_format"]["json_schema"]  # type: ignore
    assert json_schema["strict"] is False


def test_openrouter_strict_true_is_sent_explicitly():
    provider = OpenRouterProvider(api_key="fake", strict=True)
    args = _structured_request_args(provider)
    json_schema = args["response_format"]["json_schema"]  # type: ignore
    assert json_schema["strict"] is True


def test_openrouter_strict_preserves_an_explicit_per_request_override():
    # A caller can pass their own `response_format` via `kwargs=`, bypassing
    # `data_model`/`strict` entirely; the provider's own `strict` setting
    # should only fill in a *missing* flag, never override one already set.
    provider = OpenRouterProvider(api_key="fake", strict=False)
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": "x", "schema": {}, "strict": True},
    }
    args = provider._chat_perform_args(
        stream=False,
        turns=[],
        tools={},
        kwargs={"response_format": response_format},  # type: ignore
        model=MODEL,
    )
    json_schema = args["response_format"]["json_schema"]  # type: ignore
    assert json_schema["strict"] is True


def test_openrouter_strict_does_not_mutate_the_callers_schema():
    provider = OpenRouterProvider(api_key="fake", strict=True)
    json_schema = {"name": "x", "schema": {}}
    response_format = {"type": "json_schema", "json_schema": json_schema}
    provider._chat_perform_args(
        stream=False,
        turns=[],
        tools={},
        kwargs={"response_format": response_format},  # type: ignore
        model=MODEL,
    )
    assert "strict" not in json_schema


def _completion_with_cost(cost: object) -> "ChatCompletion":
    return ChatCompletion.construct(
        id="c1",
        object="chat.completion",
        created=0,
        model="openai/gpt-4o-mini",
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


def test_openrouter_cost_prefers_reported_value():
    provider = OpenRouterProvider(api_key="fake")
    assert (
        provider.value_cost(_completion_with_cost(0.00123456), model=MODEL)
        == 0.00123456
    )


def test_openrouter_cost_zero_is_preserved():
    provider = OpenRouterProvider(api_key="fake")
    assert provider.value_cost(_completion_with_cost(0.0), model=MODEL) == 0.0


@pytest.mark.parametrize("bad_cost", [None, "not-a-number", float("nan"), float("inf")])
def test_openrouter_cost_falls_back_when_reported_value_is_invalid(bad_cost):
    # No static price row exists for OpenRouter, so the fallback is `None`
    # (unknown), not a fabricated zero.
    provider = OpenRouterProvider(api_key="fake")
    assert provider.value_cost(_completion_with_cost(bad_cost), model=MODEL) is None


def test_openrouter_cost_missing_usage_falls_back():
    completion = ChatCompletion.construct(
        id="c1",
        object="chat.completion",
        created=0,
        model="openai/gpt-4o-mini",
        choices=[
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "hi"},
            }
        ],
        usage=None,
    )
    provider = OpenRouterProvider(api_key="fake")
    assert provider.value_cost(completion, model=MODEL) is None


def test_openrouter_rate_converts_per_token_usd_to_per_million():
    assert openrouter_rate("0.000002") == 2.0
    assert openrouter_rate(0.000002) == 2.0


def test_openrouter_rate_preserves_zero():
    assert openrouter_rate("0") == 0.0


@pytest.mark.parametrize("sentinel", ["-1", -1, None, "not-a-number", float("nan")])
def test_openrouter_rate_unknown_becomes_none(sentinel):
    # "-1" is OpenRouter's sentinel for a rate set by the underlying provider
    # at request time; missing/invalid values should also be unknown, not 0.
    assert openrouter_rate(sentinel) is None
