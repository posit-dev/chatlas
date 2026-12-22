from __future__ import annotations

import os
import re
import urllib.request
from typing import TYPE_CHECKING, Any, Optional
from urllib.parse import urlparse

import orjson
from pydantic import BaseModel

from ._chat import Chat
from ._logging import logger
from ._model import Model
from ._provider import ModelInfo
from ._provider_openai_completions import OpenAICompletionsProvider
from ._tools import Tool, ToolBuiltIn
from ._turn import Turn
from ._utils import MISSING, MISSING_TYPE, is_testing

if TYPE_CHECKING:
    from openai.types.shared.reasoning_effort import ReasoningEffort

    from ._provider_openai_completions import ChatCompletion
    from .types.openai import ChatClientArgs, SubmitInputArgs


def ChatOllama(
    model: Optional[str | Model] = None,
    *,
    system_prompt: Optional[str] = None,
    base_url: Optional[str] = None,
    reasoning_effort: "ReasoningEffort" = None,
    seed: int | None | MISSING_TYPE = MISSING,
    kwargs: Optional["ChatClientArgs"] = None,
) -> Chat["SubmitInputArgs", ChatCompletion]:
    """
    Chat with a local Ollama model.

    [Ollama](https://ollama.com) makes it easy to run a wide-variety of
    open-source models locally, making it a great choice for privacy
    and security.


    Prerequisites
    -------------

    ::: {.callout-note}
    ## Ollama runtime

    `ChatOllama` requires the [ollama](https://ollama.com/download) executable
    to be installed and running on your machine.
    :::

    ::: {.callout-note}
    ## Pull model(s)

    Once ollama is running locally, download a model from the command line
    (e.g. `ollama pull llama3.2`).
    :::


    Examples
    --------

    ```python
    from chatlas import ChatOllama

    chat = ChatOllama(model="llama3.2")
    chat.chat("What is the capital of France?")
    ```

    Parameters
    ----------
    model
        The model to use for the chat. If `None`, the returned chat can list the
        available models (with `.list_models()`), but sending a message raises an
        error that names them.
    system_prompt
        A system prompt to set the behavior of the assistant.
    base_url
        The base URL to the endpoint; the default is the `OLLAMA_BASE_URL`
        environment variable if set, and `"http://localhost:11434"` otherwise.
        Set this (or the environment variable) to use ollama running on
        another machine.
    reasoning_effort
        Enables extended "thinking" for models that support it (e.g. qwen3,
        gpt-oss). Which values are accepted is model-dependent -- qwen3 only
        distinguishes `"none"` from any other value (thinking on), while
        gpt-oss accepts `"low"`, `"medium"`, or `"high"` but ignores `"none"`.
        See <https://docs.ollama.com/capabilities/thinking> for details.
    seed
        Optional integer seed that helps to make output more reproducible.
    kwargs
        Additional arguments to pass to the `openai.OpenAI()` client constructor.

    Note
    ----
    This function is a lightweight wrapper around [](`~chatlas.ChatOpenAICompletions`) with
    the defaults tweaked for ollama.

    Context window
    --------------
    The size of the context window is a setting on the ollama server, not
    something `ChatOllama` can set per chat. To change it, start ollama with the
    `OLLAMA_CONTEXT_LENGTH` environment variable (e.g.
    `OLLAMA_CONTEXT_LENGTH=64000 ollama serve`), or
    [create a model](https://docs.ollama.com/modelfile) with a different
    `num_ctx`. Run `ollama ps` to see the size currently in use.

    Limitations
    -----------
    `ChatOllama` currently doesn't work with streaming tools, and tool calling more
    generally doesn't seem to work very well with currently available models.
    """

    base_url = re.sub("/+$", "", resolve_ollama_base_url(base_url))
    is_local = is_local_ollama(base_url)

    if not has_ollama(base_url):
        if is_local:
            raise RuntimeError("Can't find locally running ollama.")
        raise RuntimeError(f"Can't connect to ollama at {base_url}.")

    model_ids = ollama_model_ids(base_url)

    if isinstance(model, str):
        model = Model(name=model)
    if model is None:
        # Allowed so that `ChatOllama().list_models()` works; chatting requires a model.
        model = Model(name="")
    elif re.sub(":latest$", "", model.name) not in model_ids:
        if is_local:
            raise ValueError(
                f"Model {model.name!r} is not installed locally. "
                f"Run `ollama pull {model.name}` to install it. "
                f"Available models: {', '.join(model_ids)}"
            )
        raise ValueError(
            f"Model {model.name!r} is not available on {base_url}. "
            f"Available models: {', '.join(model_ids)}"
        )
    if isinstance(seed, MISSING_TYPE):
        seed = 1014 if is_testing() else None

    kwargs_chat: "SubmitInputArgs" = {}
    if reasoning_effort is not None:
        kwargs_chat["reasoning_effort"] = reasoning_effort

    return Chat(
        provider=OllamaProvider(
            api_key="ollama",  # ignored
            base_url=base_url,
            seed=seed,
            name="Ollama",
            kwargs=kwargs,
        ),
        model=model,
        system_prompt=system_prompt,
        kwargs_chat=kwargs_chat,
    )


class OllamaProvider(OpenAICompletionsProvider):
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
        return ollama_model_info(self._discovery_base_url)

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
        if not model.name:
            model_ids = ", ".join(ollama_model_ids(self._discovery_base_url))
            raise ValueError(f"Must specify model. Available models: {model_ids}")
        return super()._chat_perform_args(
            stream, turns, tools, data_model, kwargs, model=model
        )


def ollama_tags(base_url: str) -> list[dict[str, Any]]:
    """The `/api/tags` listing, with each model's `:latest` tag dropped."""
    response = urllib.request.urlopen(url=f"{base_url}/api/tags")
    data = orjson.loads(response.read())
    return [
        {
            "id": re.sub(":latest$", "", model["name"]),
            "created_at": model["modified_at"],
            "size": model["size"],
        }
        for model in data.get("models", [])
    ]


def ollama_model_ids(base_url: str) -> list[str]:
    """The installed model ids, for constructor/chat-time validation.

    Only hits `/api/tags`, unlike `ollama_model_info()`, so validating a
    model name doesn't also fetch every installed model's `/api/show`
    details.
    """
    return [m["id"] for m in ollama_tags(base_url)]


def ollama_model_info(base_url: str) -> list[ModelInfo]:
    res: list[ModelInfo] = []
    for tag in ollama_tags(base_url):
        # TODO: add capabilities
        info: ModelInfo = {
            "id": tag["id"],
            "created_at": tag["created_at"],
            "size": tag["size"],
            "max_context_length": ollama_max_context_length(base_url, tag["id"]),
        }
        res.append(info)

    return res


# Very unlikely to change during a session, and `/api/show` is a per-model
# request, so a model listing with many models doesn't refetch each one.
ollama_model_details_cache: dict[tuple[str, str], Any] = {}


def ollama_model_details(base_url: str, model: str) -> Any:
    """Raw `/api/show` response for `model`.

    See https://github.com/ollama/ollama/blob/main/docs/api.md#show-model-information
    """
    key = (base_url, model)
    if key in ollama_model_details_cache:
        return ollama_model_details_cache[key]

    req = urllib.request.Request(
        url=f"{base_url}/api/show",
        data=orjson.dumps({"model": model, "verbose": False}),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    response = urllib.request.urlopen(req)
    details = orjson.loads(response.read())

    ollama_model_details_cache[key] = details
    return details


def ollama_max_context_length(base_url: str, model: str) -> int | None:
    try:
        details = ollama_model_details(base_url, model)
    except Exception:
        return None

    info = details.get("model_info", {})
    arch = info.get("general.architecture")
    if arch is None:
        return None
    return info.get(f"{arch}.context_length")


def resolve_ollama_base_url(base_url: Optional[str]) -> str:
    """
    Resolve the ollama URL: `base_url` if given, then the `OLLAMA_BASE_URL`
    env var, then ollama's default local address.
    """
    if base_url:
        return base_url
    env_url = os.environ.get("OLLAMA_BASE_URL")
    if env_url:
        # The URL itself isn't logged, since it may contain credentials
        logger.info("Using `base_url` from the OLLAMA_BASE_URL env var.")
        return env_url
    return "http://localhost:11434"


def has_ollama(base_url):
    try:
        urllib.request.urlopen(url=f"{base_url}/api/tags")
        return True
    except Exception:
        return False


def is_local_ollama(base_url: str) -> bool:
    host = urlparse(base_url).hostname
    return host in ("localhost", "127.0.0.1", "::1")
