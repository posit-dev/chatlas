from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Any, Callable, Optional

from ._chat import Chat
from ._model import Model, as_model
from ._provider_openai_completions import OpenAICompletionsProvider
from ._utils import MISSING, MISSING_TYPE, is_testing

if TYPE_CHECKING:
    from ._provider_openai_completions import ChatCompletion
    from .types.openai import ChatClientArgs, SubmitInputArgs


def ChatPerplexity(
    *,
    system_prompt: Optional[str] = None,
    model: Optional[str | Model] = None,
    api_key: Optional[str | Callable[[], str]] = None,
    base_url: str = "https://api.perplexity.ai/",
    seed: Optional[int] | MISSING_TYPE = MISSING,
    kwargs: Optional["ChatClientArgs"] = None,
) -> Chat["SubmitInputArgs", ChatCompletion]:
    """
    Chat with a model hosted on perplexity.ai.

    Perplexity AI is a platform for running LLMs that are capable of
    searching the web in real-time to help them answer questions with
    information that may not have been available when the model was trained.

    Prerequisites
    -------------

    ::: {.callout-note}
    ## API key

    Sign up at <https://www.perplexity.ai> to get an API key.
    :::


    Examples
    --------

    ```python
    import os
    from chatlas import ChatPerplexity

    chat = ChatPerplexity(api_key=os.getenv("PERPLEXITY_API_KEY"))
    chat.chat("What is the capital of France?")
    ```

    Parameters
    ----------
    system_prompt
        A system prompt to set the behavior of the assistant.
    model
        The model to use for the chat. The default, None, will pick a reasonable
        default, and warn you about it. We strongly recommend explicitly
        choosing a model for all but the most casual use.
    api_key
        The API key to use for authentication. You generally should not supply
        this directly, but instead set the `PERPLEXITY_API_KEY` environment
        variable. Can also be a function that returns the key, which is called
        before each request (useful for tokens that expire).
    base_url
        The base URL to the endpoint; the default uses Perplexity's API.
    seed
        Optional integer seed that ChatGPT uses to try and make output more
        reproducible.
    kwargs
        Additional arguments to pass to the `openai.OpenAI()` client
        constructor.

    Returns
    -------
    Chat
        A chat object that retains the state of the conversation.

    Note
    ----
    This function is a lightweight wrapper around [](`~chatlas.ChatOpenAICompletions`) with
    the defaults tweaked for perplexity.ai.

    Note
    ----
    Pasting an API key into a chat constructor (e.g., `ChatPerplexity(api_key="...")`)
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
    PERPLEXITY_API_KEY=...
    ```

    ```python
    from chatlas import ChatPerplexity
    from dotenv import load_dotenv

    load_dotenv()
    chat = ChatPerplexity()
    chat.console()
    ```

    Another, more general, solution is to load your environment variables into the shell
    before starting Python (maybe in a `.bashrc`, `.zshrc`, etc. file):

    ```shell
    export PERPLEXITY_API_KEY=...
    ```
    """
    model = as_model(model, default="sonar")
    if api_key is None:
        api_key = os.getenv("PERPLEXITY_API_KEY")

    if isinstance(seed, MISSING_TYPE):
        seed = 1014 if is_testing() else None

    return Chat(
        provider=PerplexityProvider(
            api_key=api_key,
            base_url=base_url,
            seed=seed,
            name="Perplexity",
            kwargs=kwargs,
        ),
        model=model,
        system_prompt=system_prompt,
    )


class PerplexityProvider(OpenAICompletionsProvider):
    """
    `OpenAICompletionsProvider` with Perplexity-specific behavior:

    * The turn's cost prefers Perplexity's reported per-request charge
      (`usage.cost.total_cost`) over chatlas's static token-rate price
      snapshot, which has no entries for Perplexity.
    """

    def list_models(self):
        raise NotImplementedError(
            ".list_models() is not yet implemented for Perplexity."
            " To view available models online, see https://docs.perplexity.ai/getting-started/models"
        )

    def value_cost(
        self,
        completion: "ChatCompletion",
        tokens: tuple[int, int, int] | None = None,
        *,
        model: Model,
    ) -> float | None:
        cost = perplexity_actual_cost(completion)
        if cost is not None:
            return cost
        return super().value_cost(completion, tokens, model=model)


def perplexity_actual_cost(
    completion: "ChatCompletion | dict[str, Any]",
) -> float | None:
    """The charge Perplexity reports for `completion`, if any.

    Perplexity reports cost as `usage.cost.total_cost`; a missing, malformed,
    non-numeric, or non-finite value returns `None` so an unknown cost stays
    unknown instead of becoming a fabricated charge.
    """
    # A streamed response is still the dict that `stream_merge_chunks()`
    # accumulates when an unusable structured response logs its tokens.
    if isinstance(completion, dict):
        usage = completion.get("usage") or {}
        cost = usage.get("cost")
    else:
        cost = getattr(completion.usage, "cost", None)

    if not isinstance(cost, dict):
        return None

    total_cost = cost.get("total_cost")
    if isinstance(total_cost, bool) or not isinstance(total_cost, (int, float)):
        return None
    try:
        if not math.isfinite(total_cost):
            return None
        return float(total_cost)
    except OverflowError:
        # An int too large to represent as a float (e.g. 10**400).
        return None
