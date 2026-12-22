from __future__ import annotations

import os
import re
import urllib.error
import urllib.request
from typing import TYPE_CHECKING, Callable, Optional

import orjson

from ._chat import Chat
from ._logging import logger
from ._model import Model
from ._provider import ModelInfo, StandardModelParamNames, StandardModelParams
from ._provider_openai_completions import OpenAICompletionsProvider
from ._utils import MISSING, MISSING_TYPE, is_testing

if TYPE_CHECKING:
    from ._provider_openai_completions import ChatCompletion
    from .types.openai import ChatClientArgs, SubmitInputArgs


def ChatLlamaCpp(
    model: Optional[str | Model] = None,
    *,
    system_prompt: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str | Callable[[], str]] = None,
    seed: int | None | MISSING_TYPE = MISSING,
    kwargs: Optional["ChatClientArgs"] = None,
) -> Chat["SubmitInputArgs", ChatCompletion]:
    """
    Chat with a local llama.cpp server.

    [llama.cpp](https://github.com/ggml-org/llama.cpp) is a highly optimized
    C/C++ library for running GGUF models locally. Start the server with a
    model file, then connect with `ChatLlamaCpp()`:

    ```bash
    llama-server -m /path/to/model.gguf --alias my-model
    ```

    The server names the model after its file path unless you set `--alias`.


    Prerequisites
    -------------

    ::: {.callout-note}
    ## llama.cpp runtime

    `ChatLlamaCpp` requires [llama.cpp](https://github.com/ggml-org/llama.cpp)
    to be installed, with its server running and a model loaded.
    :::


    Examples
    --------

    ```python
    from chatlas import ChatLlamaCpp

    chat = ChatLlamaCpp()
    chat.chat("Tell me three jokes about statisticians")
    ```

    Parameters
    ----------
    model
        The model to use for the chat. If `None` (the default), uses the first
        model the server lists, which is the loaded model unless you've set the
        server up to serve several. Use `.list_models()` to see all options.
    system_prompt
        A system prompt to set the behavior of the assistant.
    base_url
        The base URL to the endpoint; the default is the `LLAMACPP_BASE_URL`
        environment variable if set, and `"http://localhost:8080"` otherwise.
    api_key
        llama.cpp doesn't require credentials for local usage, so you
        generally don't need to supply this. If you're accessing a llama.cpp
        instance hosted behind a reverse proxy or secured endpoint that
        enforces bearer-token authentication, set the `LLAMACPP_API_KEY`
        environment variable or provide a value here. Can also be a function
        that returns the key, which is called before each request (useful for
        tokens that expire).
    seed
        Optional integer seed that helps to make output more reproducible.
    kwargs
        Additional arguments to pass to the `openai.OpenAI()` client constructor.

    Note
    ----
    This function is a lightweight wrapper around [](`~chatlas.ChatOpenAICompletions`) with
    the defaults tweaked for llama.cpp.

    Limitations
    -----------
    Tool calling support depends on the model.
    """
    base_url = re.sub("/+$", "", resolve_llamacpp_base_url(base_url))

    if api_key is None:
        api_key = os.getenv("LLAMACPP_API_KEY", "")

    discovery_key = resolved_api_key(api_key)

    if not has_llamacpp(base_url, api_key=discovery_key):
        raise RuntimeError(
            f"Can't find a llama.cpp server at {base_url}. "
            "Start it with `llama-server -m /path/to/model.gguf`."
        )

    models = llamacpp_model_info(base_url, api_key=discovery_key)
    model_ids = [m["id"] for m in models]

    if isinstance(model, str):
        model = Model(name=model)

    if model is None:
        if not model_ids:
            raise ValueError("The llama.cpp server has no models available.")
        model = Model(name=model_ids[0])
    elif model.name not in model_ids:
        raise ValueError(
            f"Model {model.name!r} is not available in llama.cpp. "
            f"Available models: {', '.join(model_ids)}"
        )

    if isinstance(seed, MISSING_TYPE):
        seed = 1014 if is_testing() else None

    return Chat(
        provider=LlamaCppProvider(
            api_key=api_key if api_key else "llamacpp",
            base_url=base_url,
            seed=seed,
            name="llama.cpp",
            kwargs=kwargs,
        ),
        model=model,
        system_prompt=system_prompt,
    )


class LlamaCppProvider(OpenAICompletionsProvider):
    def __init__(self, *, api_key, base_url, seed, name, kwargs):
        super().__init__(
            api_key=api_key,
            base_url=f"{base_url}/v1",
            seed=seed,
            name=name,
            kwargs=kwargs,
        )
        self._api_key = api_key
        # `/v1/models` lives under the same `/v1` prefix as chat, but the
        # discovery helpers take the server root and append it themselves.
        self._discovery_base_url = base_url

    def list_models(self):
        return llamacpp_model_info(
            self._discovery_base_url, api_key=resolved_api_key(self._api_key)
        )

    def translate_model_params(self, params: StandardModelParams) -> "SubmitInputArgs":
        res = super().translate_model_params(params)
        if "top_k" in params:
            res["extra_body"] = {"top_k": params["top_k"]}
        return res

    def supported_model_params(self) -> set[StandardModelParamNames]:
        extra: set[StandardModelParamNames] = {"top_k"}
        return super().supported_model_params() | extra


def resolved_api_key(api_key: Optional[str | Callable[[], str]]) -> str:
    key = api_key() if callable(api_key) else api_key
    return key or ""


def llamacpp_model_info(base_url: str, api_key: str = "") -> list[ModelInfo]:
    req = urllib.request.Request(f"{base_url}/v1/models")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    response = urllib.request.urlopen(req)
    data = orjson.loads(response.read())

    res: list[ModelInfo] = []
    for m in data.get("data", []):
        meta = m.get("meta") or {}
        res.append({"id": m["id"], "max_context_length": meta.get("n_ctx")})
    return res


def resolve_llamacpp_base_url(base_url: Optional[str]) -> str:
    """
    Resolve the llama.cpp URL: `base_url` if given, then the
    `LLAMACPP_BASE_URL` env var, then llama.cpp's default local address.
    """
    if base_url:
        return base_url
    env_url = os.environ.get("LLAMACPP_BASE_URL")
    if env_url:
        # The URL itself isn't logged, since it may contain credentials
        logger.info("Using `base_url` from the LLAMACPP_BASE_URL env var.")
        return env_url
    return "http://localhost:8080"


def has_llamacpp(base_url: str = "http://localhost:8080", api_key: str = "") -> bool:
    req = urllib.request.Request(f"{base_url}/v1/models")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        urllib.request.urlopen(req)
        return True
    except urllib.error.HTTPError:
        # Any response means a server is there, even an error such as the 503
        # that llama.cpp returns while the model loads.
        return True
    except Exception:
        return False
