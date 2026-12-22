from __future__ import annotations

import math
import os
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, cast

from pydantic import BaseModel

from ._chat import Chat
from ._model import Model, as_model
from ._provider import ModelInfo
from ._provider_openai_completions import OpenAICompletionsProvider
from ._tools import Tool, ToolBuiltIn
from ._turn import Turn
from ._utils import MISSING, MISSING_TYPE, is_testing

if TYPE_CHECKING:
    from anthropic.types.cache_control_ephemeral_param import (
        CacheControlEphemeralParam,
    )
    from openai.types.chat import ChatCompletionMessageParam

    from ._provider_openai_completions import ChatCompletion
    from .types.openai import ChatClientArgs, SubmitInputArgs


def ChatOpenRouter(
    *,
    system_prompt: Optional[str] = None,
    model: Optional[str | Model] = None,
    api_key: Optional[str | Callable[[], str]] = None,
    base_url: str = "https://openrouter.ai/api/v1",
    seed: Optional[int] | MISSING_TYPE = MISSING,
    cache: Literal["5m", "1h", "none"] = "5m",
    strict: bool = False,
    kwargs: Optional["ChatClientArgs"] = None,
) -> Chat["SubmitInputArgs", ChatCompletion]:
    """
    Chat with one of the many models hosted on OpenRouter.

    OpenRouter provides access to a wide variety of language models from different providers
    through a unified API. Support for features depends on the underlying model that you use.

    Prerequisites
    -------------

    ::: {.callout-note}
    ## API key

    Sign up at <https://openrouter.ai> to get an API key.
    :::

    Examples
    --------

    ```python
    import os
    from chatlas import ChatOpenRouter

    chat = ChatOpenRouter(api_key=os.getenv("OPENROUTER_API_KEY"))
    chat.chat("What is the capital of France?")
    ```

    Parameters
    ----------
    system_prompt
        A system prompt to set the behavior of the assistant.
    model
        The model to use for the chat. The default, None, will pick a reasonable
        default, and warn you about it. We strongly recommend explicitly choosing
        a model for all but the most casual use. See <https://openrouter.ai/models>
        for available models.
    api_key
        The API key to use for authentication. You generally should not supply
        this directly, but instead set the `OPENROUTER_API_KEY` environment
        variable. Can also be a function that returns the key, which is called
        before each request (useful for tokens that expire).
    base_url
        The base URL to the endpoint; the default uses OpenRouter's API.
    seed
        Optional integer seed that the model uses to try and make output more
        reproducible.
    cache
        How long to cache inputs for Claude models. Defaults to "5m" (five
        minutes). Set to "1h" to cache for one hour or "none" to disable
        caching. Other models are unaffected.
    strict
        Whether to use OpenAI's strict mode for structured outputs
        (`response_format`). Only enable this if the underlying model's
        provider supports it.
    kwargs
        Additional arguments to pass to the `openai.OpenAI()` client constructor.

    Returns
    -------
    Chat
        A chat object that retains the state of the conversation.

    Note
    ----
    This function is a lightweight wrapper around [](`~chatlas.ChatOpenAICompletions`) with
    the defaults tweaked for OpenRouter.

    Each turn's cost is the charge OpenRouter reports for that request (see
    OpenRouter's [usage accounting documentation](https://openrouter.ai/docs/use-cases/usage-accounting)).

    Note
    ----
    Pasting an API key into a chat constructor (e.g., `ChatOpenRouter(api_key="...")`)
    is the simplest way to get started, and is fine for interactive use, but is
    problematic for code that may be shared with others.

    Instead, consider using environment variables or a configuration file to manage
    your credentials. One popular way to manage credentials is to use a `.env` file
    to store your credentials, and then use the `python-dotenv` package to load them
    into your environment.

    ```shell
    pip install python-dotenv
    ```

    ```shell
    # .env
    OPENROUTER_API_KEY=...
    ```

    ```python
    from chatlas import ChatOpenRouter
    from dotenv import load_dotenv

    load_dotenv()
    chat = ChatOpenRouter()
    chat.console()
    ```

    Another, more general, solution is to load your environment variables into the shell
    before starting Python (maybe in a `.bashrc`, `.zshrc`, etc. file):

    ```shell
    export OPENROUTER_API_KEY=...
    ```
    """
    model = as_model(model, default="gpt-6.1-terra")

    if api_key is None:
        api_key = os.getenv("OPENROUTER_API_KEY")

    if isinstance(seed, MISSING_TYPE):
        seed = 1014 if is_testing() else None

    kwargs2 = add_default_headers(kwargs or {})

    return Chat(
        provider=OpenRouterProvider(
            api_key=api_key,
            base_url=base_url,
            seed=seed,
            name="OpenRouter",
            preserve_thinking=True,
            strict=strict,
            cache=cache,
            kwargs=kwargs2,
        ),
        model=model,
        system_prompt=system_prompt,
    )


def add_default_headers(kwargs: "ChatClientArgs") -> "ChatClientArgs":
    headers = kwargs.get("default_headers", None)
    # https://openrouter.ai/docs/api-keys
    default_headers = {
        "HTTP-Referer": "https://posit-dev.github.io/chatlas",
        "X-Title": "chatlas",
        **(headers or {}),
    }
    return {"default_headers": default_headers, **kwargs}


class OpenRouterProvider(OpenAICompletionsProvider):
    """
    `OpenAICompletionsProvider` with OpenRouter-specific behavior:

    * `strict` is always sent explicitly in structured-output requests,
      since OpenRouter treats a missing `strict` as `True` for OpenAI-backed
      models, which rejects schemas with optional properties.
    * The turn's cost prefers OpenRouter's reported per-request charge
      (`usage.cost`) over chatlas's static token-rate price snapshot, which
      has no entries for OpenRouter.
    * `list_models()` parses OpenRouter's own `/models` pricing fields
      instead of relying on the static price snapshot.
    * For Claude models, explicit `cache_control` markers are added to the
      system message and the last message, since OpenRouter requires an
      explicit breakpoint for Claude (unlike e.g. OpenAI or Gemini models,
      which cache automatically).
    """

    def __init__(
        self,
        *,
        api_key: Optional[str | Callable[[], str]] = None,
        base_url: str = "https://openrouter.ai/api/v1",
        name: str = "OpenRouter",
        seed: int | None = None,
        preserve_thinking: bool = False,
        strict: bool = False,
        cache: Literal["5m", "1h", "none"] = "5m",
        kwargs: Optional["ChatClientArgs"] = None,
    ):
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            name=name,
            seed=seed,
            preserve_thinking=preserve_thinking,
            strict=strict,
            kwargs=kwargs,
        )
        self._cache: Literal["5m", "1h", "none"] = cache

    def _strict_flag(self, model: Model) -> bool | None:
        return self._strict

    def _chat_perform_args(
        self,
        stream: bool,
        turns: list[Turn],
        tools: dict[str, "Tool | ToolBuiltIn"],
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional["SubmitInputArgs"] = None,
        *,
        model: Model,
    ) -> "SubmitInputArgs":
        kwargs_full = super()._chat_perform_args(
            stream, turns, tools, data_model, kwargs, model=model
        )
        cache_control = self._cache_control()
        # A per-call `kwargs={"model": ...}` override (a supported
        # SubmitInputArgs field) replaces `model.name` in the merged
        # request, so the Claude check needs to follow it there too.
        request_model = kwargs_full.get("model") or model.name
        if cache_control is not None and is_openrouter_claude_model(request_model):
            messages = list(kwargs_full.get("messages") or [])
            kwargs_full["messages"] = add_cache_control(messages, cache_control)
        return kwargs_full

    def _cache_control(self) -> "Optional[CacheControlEphemeralParam]":
        if self._cache == "none":
            return None
        return {"type": "ephemeral", "ttl": self._cache}

    def value_cost(
        self,
        completion: "ChatCompletion",
        tokens: tuple[int, int, int] | None = None,
        *,
        model: Model,
    ) -> float | None:
        cost = openrouter_actual_cost(completion)
        if cost is not None:
            return cost
        return super().value_cost(completion, tokens, model=model)

    def list_models(self) -> list[ModelInfo]:
        res: list[ModelInfo] = []
        for m in self._client.models.list():
            pricing = getattr(m, "pricing", None) or {}
            info: ModelInfo = {
                "id": m.id,
                "name": getattr(m, "name", None) or m.id,
                "input": openrouter_rate(pricing.get("prompt")),
                "output": openrouter_rate(pricing.get("completion")),
                "cached_input": openrouter_rate(pricing.get("input_cache_read")),
                "max_context_length": getattr(m, "context_length", None),
            }
            if m.created is not None:
                info["created_at"] = datetime.fromtimestamp(m.created).date()
            # OpenRouter's own /models response has no `owned_by`, but a
            # server reached through a custom `base_url` might still report
            # one (as the inherited OpenAI-shaped listing would've shown).
            # `getattr` rather than `m.owned_by` since a constructed `Model`
            # (e.g. in tests) may not set it at all.
            owned_by = getattr(m, "owned_by", None)
            if owned_by:
                info["owned_by"] = owned_by
            res.append(info)

        res.sort(key=lambda x: x.get("created_at") or date.min, reverse=True)
        return res


def is_openrouter_claude_model(model_id: str) -> bool:
    # Kept strict because marking other models can backfire: explicit markers
    # doubled Gemini's reported input tokens and raised its cost.
    base = model_id.removeprefix("~").split(":", 1)[0]
    return base.startswith("anthropic/claude-")


def add_cache_control(
    messages: list["ChatCompletionMessageParam"],
    cache_control: "CacheControlEphemeralParam",
) -> list["ChatCompletionMessageParam"]:
    # OpenRouter also has a top-level `cache_control` field, but it only marks
    # the end of the request, so separate chats that share a system prompt
    # would never share a cache.
    if not messages:
        return messages

    is_system_first = messages[0].get("role") == "system"
    targets = {0, len(messages) - 1} if is_system_first else {len(messages) - 1}

    result: list[dict[str, Any]] = [dict(m) for m in messages]
    for idx in targets:
        content = result[idx].get("content")
        if not content:
            continue
        blocks: list[dict[str, Any]] = (
            [{"type": "text", "text": content}]
            if isinstance(content, str)
            else [dict(b) for b in content]
        )
        blocks[-1]["cache_control"] = cache_control
        result[idx]["content"] = blocks

    return cast(list["ChatCompletionMessageParam"], result)


def openrouter_actual_cost(
    completion: "ChatCompletion | dict[str, Any]",
) -> float | None:
    """The charge OpenRouter reports for `completion`, if any.

    A scalar finite number always takes precedence over the static price
    table, including `0`; a missing, `None`, or otherwise invalid cost
    (non-numeric, `NaN`, infinite) returns `None` so an unknown cost stays
    unknown instead of becoming a fabricated charge.
    """
    # A streamed response is still the dict that `stream_merge_chunks()`
    # accumulates when an unusable structured response logs its tokens.
    if isinstance(completion, dict):
        usage = completion.get("usage") or {}
        cost = usage.get("cost")
    else:
        cost = getattr(completion.usage, "cost", None)
    if isinstance(cost, bool) or not isinstance(cost, (int, float)):
        return None
    if not math.isfinite(cost):
        return None

    return float(cost)


def openrouter_rate(rate: object) -> float | None:
    """Convert an OpenRouter per-token USD price into USD per million tokens.

    OpenRouter reports prices as strings in USD per token, and uses `"-1"`
    as a sentinel for models priced by the underlying provider at request
    time. Both that sentinel and a missing/invalid rate become `None`
    (unknown); a genuine `0` is preserved.
    """
    if isinstance(rate, bool) or not isinstance(rate, (int, float, str)):
        return None

    try:
        value = float(rate)
    except ValueError:
        return None

    if not math.isfinite(value) or value < 0:
        return None

    return round(value * 1e6, 6)
