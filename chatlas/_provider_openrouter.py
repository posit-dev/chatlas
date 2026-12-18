from __future__ import annotations

import math
import os
from datetime import date, datetime
from typing import TYPE_CHECKING, Optional

from pydantic import BaseModel

from ._chat import Chat
from ._logging import log_model_default
from ._model import Model
from ._provider import ModelInfo
from ._provider_openai_completions import OpenAICompletionsProvider
from ._tools import Tool, ToolBuiltIn
from ._turn import Turn
from ._utils import MISSING, MISSING_TYPE, is_testing

if TYPE_CHECKING:
    from ._provider_openai_completions import ChatCompletion
    from .types.openai import ChatClientArgs, SubmitInputArgs


def ChatOpenRouter(
    *,
    system_prompt: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: str = "https://openrouter.ai/api/v1",
    seed: Optional[int] | MISSING_TYPE = MISSING,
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
        this directly, but instead set the `OPENROUTER_API_KEY` environment variable.
    base_url
        The base URL to the endpoint; the default uses OpenRouter's API.
    seed
        Optional integer seed that the model uses to try and make output more
        reproducible.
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

    Note
    ----
    OpenRouter reports the actual charge for each request, which is used as
    the turn's cost whenever it's available (including when it's `0`). If a
    valid charge isn't reported, the cost is unknown (`None`) rather than
    estimated. See [](`~chatlas.ChatOpenRouter`)'s `list_models()` for the
    per-model token rates OpenRouter advertises, and OpenRouter's
    [usage accounting documentation](https://openrouter.ai/docs/use-cases/usage-accounting)
    for details on what's included in the reported charge.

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
    if model is None:
        model = log_model_default("gpt-6.1-terra")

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
            kwargs=kwargs2,
        ),
        model=Model(name=model),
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
    """

    def _chat_perform_args(
        self,
        stream: bool,
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional["SubmitInputArgs"] = None,
        *,
        model: Model,
    ) -> "SubmitInputArgs":
        kwargs_full = super()._chat_perform_args(
            stream, turns, tools, data_model, kwargs, model=model
        )

        response_format = kwargs_full.get("response_format")
        if (
            isinstance(response_format, dict)
            and response_format["type"] == "json_schema"
        ):
            json_schema = response_format["json_schema"]
            # Only fill in `strict` when the request doesn't already specify
            # one (e.g. a per-request `kwargs={"response_format": ...}`
            # override): copy rather than mutate in place, since callers may
            # reuse that dict across calls.
            if "strict" not in json_schema:
                kwargs_full["response_format"] = {
                    **response_format,
                    "json_schema": {**json_schema, "strict": self._strict},
                }

        return kwargs_full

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


def openrouter_actual_cost(completion: "ChatCompletion") -> float | None:
    """The charge OpenRouter reports for `completion`, if any.

    A scalar finite number always takes precedence over the static price
    table, including `0`; a missing, `None`, or otherwise invalid cost
    (non-numeric, `NaN`, infinite) returns `None` so an unknown cost stays
    unknown instead of becoming a fabricated charge.
    """
    usage = completion.usage
    if usage is None:
        return None

    cost = getattr(usage, "cost", None)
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
