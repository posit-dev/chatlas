from __future__ import annotations

import os
import re
import urllib.request
from typing import TYPE_CHECKING, Optional

import orjson

from ._chat import Chat
from ._logging import logger
from ._model import Model
from ._provider import ModelInfo
from ._provider_openai_completions import OpenAICompletionsProvider
from ._utils import MISSING, MISSING_TYPE, is_testing

if TYPE_CHECKING:
    from ._provider_openai_completions import ChatCompletion
    from .types.openai import ChatClientArgs, SubmitInputArgs


def ChatLMStudio(
    model: Optional[str | Model] = None,
    *,
    system_prompt: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    seed: int | None | MISSING_TYPE = MISSING,
    kwargs: Optional["ChatClientArgs"] = None,
) -> "Chat[SubmitInputArgs, ChatCompletion]":
    """
    Chat with a local LM Studio model.

    [LM Studio](https://lmstudio.ai) makes it easy to run a wide variety of
    open-source models locally on Mac, Windows, and Linux. It is particularly
    notable for its excellent support for Apple's MLX inference engine, making
    it a compelling choice for local inference on Apple Silicon.


    Prerequisites
    -------------

    ::: {.callout-note}
    ## LM Studio runtime

    `ChatLMStudio` requires [LM Studio](https://lmstudio.ai/download) to be
    installed and running on your machine with at least one model loaded.
    :::

    ::: {.callout-note}
    ## Load a model

    Open LM Studio, load a model from the Discover tab, then start the local
    server from the Developer tab.
    :::


    Examples
    --------

    ```python
    from chatlas import ChatLMStudio

    chat = ChatLMStudio(model="zai-org/glm-4.7-flash")
    chat.chat("What is the capital of France?")
    ```

    Parameters
    ----------
    model
        The model to use for the chat. If `None`, a list of locally loaded
        models will be printed.
    system_prompt
        A system prompt to set the behavior of the assistant.
    base_url
        The base URL to the endpoint; the default is the `LMSTUDIO_BASE_URL`
        environment variable if set, and `"http://localhost:1234"` otherwise.
    api_key
        An optional API key. LM Studio doesn't require credentials for local
        usage. If you're accessing an LM Studio instance behind a reverse proxy
        or secured endpoint that enforces bearer-token authentication, you can
        set the `LMSTUDIO_API_KEY` environment variable or provide a value here.
    seed
        Optional integer seed that helps to make output more reproducible.
    kwargs
        Additional arguments to pass to the `openai.OpenAI()` client constructor.

    Note
    ----
    This function is a lightweight wrapper around [](`~chatlas.ChatOpenAICompletions`) with
    the defaults tweaked for LM Studio.
    """
    base_url = re.sub("/+$", "", resolve_lmstudio_base_url(base_url))

    if api_key is None:
        api_key = os.getenv("LMSTUDIO_API_KEY", "")

    if not has_lmstudio(base_url, api_key=api_key):
        raise RuntimeError("Can't find locally running LM Studio.")

    models = lmstudio_model_info(base_url, api_key=api_key)
    model_ids = [m["id"] for m in models]

    if model is None:
        raise ValueError(
            f"Must specify model. Locally loaded models: {', '.join(model_ids)}"
        )

    if isinstance(model, str):
        model = Model(name=model)

    if model.name not in model_ids:
        raise ValueError(
            f"Model '{model.name}' is not available in LM Studio. "
            f"Load the model using the LM Studio GUI. "
            f"Locally loaded models: {', '.join(model_ids)}"
        )

    if isinstance(seed, MISSING_TYPE):
        seed = 1014 if is_testing() else None

    return Chat(
        provider=LMStudioProvider(
            api_key=api_key if api_key else "lmstudio",
            base_url=base_url,
            seed=seed,
            name="LM Studio",
            kwargs=kwargs,
        ),
        model=model,
        system_prompt=system_prompt,
    )


class LMStudioProvider(OpenAICompletionsProvider):
    def __init__(self, *, api_key, base_url, seed, name, kwargs):
        super().__init__(
            api_key=api_key,
            base_url=f"{base_url}/v1",
            seed=seed,
            name=name,
            kwargs=kwargs,
        )
        # Model discovery uses the server root, not the `/v1` chat endpoint.
        self._discovery_base_url = base_url

    def list_models(self):
        return lmstudio_model_info(
            self._discovery_base_url, api_key=self._client.api_key or ""
        )


def lmstudio_model_info(base_url: str, api_key: str = "") -> list[ModelInfo]:
    req = urllib.request.Request(f"{base_url}/v1/models")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    response = urllib.request.urlopen(req)
    data = orjson.loads(response.read())
    models = data.get("data", [])
    if not models:
        return []

    ids = [model["id"] for model in models]
    context_lengths = lmstudio_max_context_lengths(base_url, ids, api_key=api_key)

    return [{"id": id_, "max_context_length": context_lengths.get(id_)} for id_ in ids]


def lmstudio_max_context_lengths(
    base_url: str, ids: list[str], api_key: str = ""
) -> dict[str, int | None]:
    """Map model id to max context length, read from LM Studio's native API.

    The OpenAI-compatible `/v1/models` endpoint doesn't report context
    length, but LM Studio's own `/api/v1/models` does, keyed by `key` rather
    than `id`.
    """
    req = urllib.request.Request(f"{base_url}/api/v1/models")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        response = urllib.request.urlopen(req)
        data = orjson.loads(response.read())
    except Exception:
        return {}

    by_key = {m["key"]: m.get("max_context_length") for m in data.get("models", [])}
    return {id_: by_key.get(id_) for id_ in ids}


def resolve_lmstudio_base_url(base_url: Optional[str]) -> str:
    """
    Resolve the LM Studio URL: `base_url` if given, then the
    `LMSTUDIO_BASE_URL` env var, then LM Studio's default local address.
    """
    if base_url:
        return base_url
    env_url = os.environ.get("LMSTUDIO_BASE_URL")
    if env_url:
        # The URL itself isn't logged, since it may contain credentials
        logger.info("Using `base_url` from the LMSTUDIO_BASE_URL env var.")
        return env_url
    return "http://localhost:1234"


def has_lmstudio(base_url: str = "http://localhost:1234", api_key: str = "") -> bool:
    try:
        req = urllib.request.Request(f"{base_url}/v1/models")
        if api_key:
            req.add_header("Authorization", f"Bearer {api_key}")
        urllib.request.urlopen(req)
        return True
    except Exception:
        return False
