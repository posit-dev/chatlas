from __future__ import annotations

import os
from typing import TYPE_CHECKING, Callable, Optional

from ._chat import Chat
from ._model import Model, as_model
from ._provider_openai_completions import OpenAICompletionsProvider
from ._utils import drop_none

if TYPE_CHECKING:
    from ._provider_openai_completions import ChatCompletion
    from .types.openai import ChatClientArgs, SubmitInputArgs


def ChatPortkey(
    *,
    system_prompt: Optional[str] = None,
    model: Optional[str | Model] = None,
    api_key: Optional[str | Callable[[], str]] = None,
    virtual_key: Optional[str] = None,
    base_url: str = "https://api.portkey.ai/v1",
    strict: bool = False,
    kwargs: Optional["ChatClientArgs"] = None,
) -> Chat["SubmitInputArgs", ChatCompletion]:
    """
    Chat with a model hosted on PortkeyAI

    [PortkeyAI](https://portkey.ai/docs/product/ai-gateway/universal-api)
    provides an interface (AI Gateway) to connect through its Universal API to a
    variety of LLMs providers with a single endpoint.

    Prerequisites
    -------------

    ::: {.callout-note}
    ## Portkey credentials

    Follow the instructions at <https://portkey.ai/docs/introduction/make-your-first-request>
    to get started making requests to PortkeyAI. You will need to set the
    `PORTKEY_API_KEY` environment variable to your Portkey API key, and optionally
    the `PORTKEY_VIRTUAL_KEY` environment variable to your virtual key.
    :::

    Examples
    --------
    ```python
    import os
    from chatlas import ChatPortkey

    chat = ChatPortkey(api_key=os.getenv("PORTKEY_API_KEY"))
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
        this directly, but instead set the `PORTKEY_API_KEY` environment variable.
        Can also be a function that returns the key, which is called before each
        request (useful for tokens that expire).
    virtual_key
        An (optional) virtual identifier, storing the LLM provider's API key. See
        [documentation](https://portkey.ai/docs/product/ai-gateway/virtual-keys).
        You generally should not supply this directly, but instead set the
        `PORTKEY_VIRTUAL_KEY` environment variable.
    base_url
        The base URL for the Portkey API. The default is suitable for most users.
    strict
        Whether to use OpenAI's strict mode for structured outputs
        (`response_format`). Only enable this if the underlying provider
        supports it.
    kwargs
        Additional arguments to pass to the OpenAIProvider, such as headers or
        other client configuration options.

    Returns
    -------
    Chat
        A chat object that retains the state of the conversation.

    Notes
    -----
    This function is a lightweight wrapper around [](`~chatlas.ChatOpenAICompletions`) with
    the defaults tweaked for PortkeyAI.

    """
    model = as_model(model, default="gpt-5.4")
    if api_key is None:
        api_key = os.getenv("PORTKEY_API_KEY")

    kwargs2 = add_default_headers(
        kwargs or {},
        api_key=None if callable(api_key) else api_key,
        virtual_key=virtual_key,
    )

    if callable(api_key):
        provider = PortkeyProvider(
            get_api_key=api_key,
            base_url=base_url,
            strict=strict,
            kwargs=kwargs2,
        )
    else:
        provider = OpenAICompletionsProvider(
            api_key=api_key,
            base_url=base_url,
            name="Portkey",
            strict=strict,
            kwargs=kwargs2,
        )

    return Chat(
        provider=provider,
        model=model,
        system_prompt=system_prompt,
    )


def add_default_headers(
    kwargs: "ChatClientArgs",
    api_key: Optional[str] = None,
    virtual_key: Optional[str] = None,
) -> "ChatClientArgs":
    headers = kwargs.get("default_headers", None)
    default_headers = drop_none(
        {
            "x-portkey-api-key": api_key,
            "x-portkey-virtual-key": virtual_key,
            **(headers or {}),
        }
    )
    return {"default_headers": default_headers, **kwargs}


class PortkeyProvider(OpenAICompletionsProvider):
    # Used when `api_key` is a function. The OpenAI client can refresh the
    # `Authorization` header, but not `x-portkey-api-key`, so set both here.
    def __init__(
        self,
        *,
        get_api_key: Callable[[], str],
        base_url: str,
        strict: bool = False,
        kwargs: Optional["ChatClientArgs"] = None,
    ):
        super().__init__(
            api_key="not-used",
            base_url=base_url,
            name="Portkey",
            strict=strict,
            kwargs=kwargs,
        )
        self._get_api_key = get_api_key

    def _chat_perform_args(
        self, stream, turns, tools, data_model=None, kwargs=None, *, model: Model
    ) -> "SubmitInputArgs":
        res = super()._chat_perform_args(
            stream, turns, tools, data_model, kwargs, model=model
        )
        key = self._get_api_key()
        res["extra_headers"] = {
            "x-portkey-api-key": key,
            "Authorization": f"Bearer {key}",
            **(res.get("extra_headers") or {}),
        }
        return res

    def list_models(self):
        raise NotImplementedError(
            ".list_models() is not yet implemented for Portkey. "
            "To view model availability online, see https://portkey.ai/docs/product/model-catalog"
        )
