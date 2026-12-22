from __future__ import annotations

import os
from typing import TYPE_CHECKING, Callable, Optional

from ._chat import Chat
from ._model import Model, as_model
from ._provider_openai_completions import OpenAICompletionsProvider
from ._utils import MISSING, MISSING_TYPE, is_testing

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletion
    from openai.types.shared.reasoning_effort import ReasoningEffort

    from ._provider import StandardModelParamNames, StandardModelParams
    from .types.openai import ChatClientArgs, SubmitInputArgs


def ChatDeepSeek(
    *,
    system_prompt: Optional[str] = None,
    model: Optional[str | Model] = None,
    api_key: Optional[str | Callable[[], str]] = None,
    base_url: str = "https://api.deepseek.com",
    reasoning_effort: "Optional[ReasoningEffort]" = None,
    seed: Optional[int] | MISSING_TYPE = MISSING,
    kwargs: Optional["ChatClientArgs"] = None,
) -> Chat["SubmitInputArgs", ChatCompletion]:
    """
    Chat with a model hosted on DeepSeek.

    DeepSeek is a platform for AI inference with competitive pricing
    and performance.

    Prerequisites
    -------------

    ::: {.callout-note}
    ## API key

    Sign up at <https://platform.deepseek.com> to get an API key.
    :::

    Examples
    --------

    ```python
    import os
    from chatlas import ChatDeepSeek

    chat = ChatDeepSeek(api_key=os.getenv("DEEPSEEK_API_KEY"))
    chat.chat("What is the capital of France?")
    ```

    Known limitations
    --------------

    * PDFs are not supported.

    Parameters
    ----------
    system_prompt
        A system prompt to set the behavior of the assistant.
    model
        The model to use for the chat. The default, None, will pick a reasonable
        default, and warn you about it. We strongly recommend explicitly choosing
        a model for all but the most casual use.
    api_key
        The API key to use for authentication. You generally should not supply
        this directly, but instead set the `DEEPSEEK_API_KEY` environment
        variable. Can also be a function that returns the key, which is called
        before each request (useful for tokens that expire).
    base_url
        The base URL to the endpoint; the default uses DeepSeek's API.
    reasoning_effort
        DeepSeek models think by default. Use this to control how much effort
        goes into reasoning: `"low"`, `"high"`, or `"max"`, or `"none"` to turn
        thinking off.
    seed
        Optional integer seed that DeepSeek uses to try and make output more
        reproducible.
    kwargs
        Additional arguments to pass to the `openai.OpenAI()` client constructor.

    Returns
    -------
    Chat
        A chat object that retains the state of the conversation.

    Note
    ----
    This function is a lightweight wrapper around [](`~chatlas.ChatOpenAICompletions`) with
    the defaults tweaked for DeepSeek.

    Note
    ----
    Pasting an API key into a chat constructor (e.g., `ChatDeepSeek(api_key="...")`)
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
    DEEPSEEK_API_KEY=...
    ```

    ```python
    from chatlas import ChatDeepSeek
    from dotenv import load_dotenv

    load_dotenv()
    chat = ChatDeepSeek()
    chat.console()
    ```

    Another, more general, solution is to load your environment variables into the shell
    before starting Python (maybe in a `.bashrc`, `.zshrc`, etc. file):

    ```shell
    export DEEPSEEK_API_KEY=...
    ```
    """
    model = as_model(model, default="deepseek-flash")

    if api_key is None:
        api_key = os.getenv("DEEPSEEK_API_KEY")

    if isinstance(seed, MISSING_TYPE):
        seed = 1014 if is_testing() else None

    kwargs_chat: "SubmitInputArgs" = {}
    if reasoning_effort is not None:
        kwargs_chat["reasoning_effort"] = reasoning_effort

    return Chat(
        provider=DeepSeekProvider(
            api_key=api_key,
            base_url=base_url,
            seed=seed,
            preserve_thinking=True,
            name="DeepSeek",
            kwargs=kwargs,
        ),
        model=model,
        system_prompt=system_prompt,
        kwargs_chat=kwargs_chat,
    )


class DeepSeekProvider(OpenAICompletionsProvider):
    # DeepSeek no longer supports frequency_penalty/presence_penalty on its
    # current models (tidyverse/ellmer#1257), so drop them instead of sending
    # values the API will ignore.
    def translate_model_params(self, params: StandardModelParams) -> "SubmitInputArgs":
        res = super().translate_model_params(params)
        res.pop("frequency_penalty", None)
        res.pop("presence_penalty", None)
        return res

    def supported_model_params(self) -> set[StandardModelParamNames]:
        return super().supported_model_params() - {
            "frequency_penalty",
            "presence_penalty",
        }
