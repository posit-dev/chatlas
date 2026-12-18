from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import httpx2
import requests
from openai import AsyncOpenAI, OpenAI, OpenAIError
from platformdirs import user_cache_dir

from ._chat import Chat
from ._logging import log_model_default
from ._model import Model
from ._provider import ModelInfo, no_file_management
from ._provider_anthropic import AnthropicProvider, StructuredOutputMode
from ._provider_openai_completions import OpenAICompletionsProvider

DEVICE_AUTHORIZE_URL = "https://login.posit.cloud/oauth/device/authorize"
TOKEN_URL = "https://login.posit.cloud/oauth/token"
OAUTH_CLIENT_ID = "rstudio-ide"
# posit.cloud only mints a gateway-authorized token when this is sent on
# every token exchange (device-code poll and refresh), not just the
# initial device authorize request.
OAUTH_SCOPE = "prism"


def is_interactive() -> bool:
    return sys.stdin.isatty()


def token_from_response(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "access_token": data["access_token"],
        "refresh_token": data.get("refresh_token"),
        "expires_at": time.time() + data.get("expires_in", 3600),
    }


class PositCredentials:
    """
    Manages a cached OAuth (RFC 8628 device-flow) access token for the Posit
    AI gateway, refreshing or re-authenticating as needed.
    """

    def __init__(self, cache_path: Optional[Path] = None):
        self._cache_path = cache_path or (
            Path(user_cache_dir("chatlas")) / "posit-credentials.json"
        )

    def get_token(self) -> str:
        cached = self._read_cache()

        if cached is not None and cached.get("expires_at", 0) - time.time() > 60:
            return cached["access_token"]

        if cached is not None and cached.get("refresh_token"):
            try:
                token = self._refresh(cached["refresh_token"])
                self._write_cache(token)
                return token["access_token"]
            except requests.HTTPError:
                pass

        token = self._device_flow()
        self._write_cache(token)
        return token["access_token"]

    def _read_cache(self) -> Optional[dict[str, Any]]:
        if not self._cache_path.exists():
            return None
        try:
            return json.loads(self._cache_path.read_text())
        except (json.JSONDecodeError, OSError):
            return None

    def _write_cache(self, token: dict[str, Any]) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(json.dumps(token))
        os.chmod(self._cache_path, 0o600)

    def _refresh(self, refresh_token: str) -> dict[str, Any]:
        resp = requests.post(
            TOKEN_URL,
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": OAUTH_CLIENT_ID,
                "scope": OAUTH_SCOPE,
            },
        )
        resp.raise_for_status()
        return token_from_response(resp.json())

    def _device_flow(self) -> dict[str, Any]:
        resp = requests.post(
            DEVICE_AUTHORIZE_URL,
            data={"client_id": OAUTH_CLIENT_ID, "scope": OAUTH_SCOPE},
        )
        resp.raise_for_status()
        device = resp.json()

        verification_uri = (
            device.get("verification_uri_complete") or device["verification_uri"]
        )
        print(f"Visit {verification_uri} and enter code {device['user_code']}")
        if is_interactive():
            try:
                webbrowser.open(verification_uri)
            except Exception:
                pass

        interval = device.get("interval", 5)
        deadline = time.time() + device.get("expires_in", 600)

        while time.time() < deadline:
            time.sleep(interval)

            resp = requests.post(
                TOKEN_URL,
                data={
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    "device_code": device["device_code"],
                    "client_id": OAUTH_CLIENT_ID,
                    "scope": OAUTH_SCOPE,
                },
            )
            body = resp.json()

            if resp.status_code == 200:
                return token_from_response(body)

            error = body.get("error")
            if error == "slow_down":
                interval += 5
            elif error == "authorization_pending":
                continue
            elif error == "expired_token":
                raise TimeoutError(
                    "Posit AI device-flow login expired before it was confirmed."
                )
            elif error == "access_denied":
                raise PermissionError("Posit AI device-flow login was denied.")
            else:
                resp.raise_for_status()

        raise TimeoutError("Timed out waiting for Posit AI device-flow login.")


def _safe_json(response: Any) -> Optional[dict[str, Any]]:
    try:
        return response.json()
    except ValueError:
        return None


def _posit_error_message(
    status_code: int, body: Optional[dict[str, Any]]
) -> Optional[str]:
    if status_code == 402:
        return "Your Posit AI credits are depleted."

    if body is None:
        return None

    error = body.get("error")
    error_type = body.get("error_type")
    if error_type is None and isinstance(error, dict):
        error_type = error.get("error_type")

    if error_type == "prism_account_not_found":
        return (
            "You must finish setting up your Posit AI account before using the "
            "API. Visit https://posit.ai/ to accept the service agreement."
        )

    return None


class PositHttpx2Auth(httpx2.Auth):
    """
    Turns a bearer-token callable into `Authorization: Bearer` headers on
    every request, overriding any `x-api-key` header a client set by default.
    """

    def __init__(self, credentials: Callable[[], str]):
        self._credentials = credentials

    def _apply(self, request: httpx2.Request, token: str) -> None:
        request.headers.pop("x-api-key", None)
        request.headers["Authorization"] = f"Bearer {token}"

    def sync_auth_flow(self, request: httpx2.Request):
        token = self._credentials()
        self._apply(request, token)
        yield request

    async def async_auth_flow(self, request: httpx2.Request):
        token = await asyncio.to_thread(self._credentials)
        self._apply(request, token)
        yield request


def make_posit_error_hook(error_cls: type[Exception]):
    def hook(response: httpx2.Response) -> None:
        if response.status_code < 400:
            return
        response.read()
        message = _posit_error_message(response.status_code, _safe_json(response))
        if message is not None:
            raise error_cls(message)

    return hook


def make_posit_error_hook_async(error_cls: type[Exception]):
    async def hook(response: httpx2.Response) -> None:
        if response.status_code < 400:
            return
        await response.aread()
        message = _posit_error_message(response.status_code, _safe_json(response))
        if message is not None:
            raise error_cls(message)

    return hook


def list_models_posit(
    base_url: str = "https://gateway.posit.ai",
    credentials: Optional[Callable[[], str]] = None,
) -> list[ModelInfo]:
    token_provider = credentials or PositCredentials().get_token

    resp = requests.get(
        f"{base_url.rstrip('/')}/models",
        headers={"Authorization": f"Bearer {token_provider()}"},
    )

    if not resp.ok:
        message = _posit_error_message(resp.status_code, _safe_json(resp))
        if message is not None:
            raise RuntimeError(message)
        resp.raise_for_status()

    data = resp.json()

    res: list[ModelInfo] = []
    for m in data.get("chat", []):
        info: ModelInfo = {
            "id": m["id"],
            "name": m.get("display_name", m["id"]),
            "max_context_length": m.get("max_context_length"),
        }
        res.append(info)

    return res


# Posit's Anthropic gateway proxy doesn't support the beta Files API.
@no_file_management
class PositAnthropicProvider(AnthropicProvider):
    def __init__(
        self,
        *,
        base_url: str,
        credentials: Callable[[], str],
        max_tokens: int = 32000,
        cache: Literal["5m", "1h", "none"] = "5m",
        structured_output_mode: StructuredOutputMode = "auto",
        name: str = "Posit",
    ):
        super().__init__(
            api_key="not-used",
            max_tokens=max_tokens,
            cache=cache,
            structured_output_mode=structured_output_mode,
            name=name,
        )

        from anthropic import Anthropic, AnthropicError, AsyncAnthropic

        self._gateway_base_url = base_url.rstrip("/")
        self._credentials = credentials

        auth = PositHttpx2Auth(credentials)
        # The anthropic SDK appends "/v1/messages" to base_url itself, so
        # this must not also include "/v1" (unlike the OpenAI flavor below,
        # whose SDK already includes "/v1" in its default base_url).
        flavor_base_url = f"{self._gateway_base_url}/anthropic"

        self._client = Anthropic(
            api_key="not-used",
            base_url=flavor_base_url,
            http_client=httpx2.Client(
                auth=auth,
                event_hooks={"response": [make_posit_error_hook(AnthropicError)]},
            ),
        )
        self._async_client = AsyncAnthropic(
            api_key="not-used",
            base_url=flavor_base_url,
            http_client=httpx2.AsyncClient(
                auth=auth,
                event_hooks={
                    "response": [make_posit_error_hook_async(AnthropicError)]
                },
            ),
        )
        self._base_url = flavor_base_url

    def has_batch_support(self) -> bool:
        # The gateway has no batch endpoints; a live test flags when it gains
        # them (`test_posit_gateway_still_lacks_batch_endpoints`).
        return False

    def set_model(self, value: str) -> "PositAnthropicProvider | PositOpenAIProvider":
        if value.startswith("claude"):
            return self
        return PositOpenAIProvider(
            base_url=self._gateway_base_url,
            credentials=self._credentials,
            cache=self._cache,
            name=self.name,
        )

    def list_models(self) -> list[ModelInfo]:
        return list_models_posit(self._gateway_base_url, self._credentials)


class PositOpenAIProvider(OpenAICompletionsProvider):
    def __init__(
        self,
        *,
        base_url: str,
        credentials: Callable[[], str],
        cache: Literal["5m", "1h", "none"] = "5m",
        name: str = "Posit",
    ):
        super().__init__(api_key="not-used", name=name)

        self._gateway_base_url = base_url.rstrip("/")
        self._credentials = credentials
        # Inert on this flavor (caching is Claude-only); stored so the
        # setting survives a round trip through `set_model()`.
        self._cache: Literal["5m", "1h", "none"] = cache

        auth = PositHttpx2Auth(credentials)
        flavor_base_url = f"{self._gateway_base_url}/openai/v1"

        self._client = OpenAI(
            api_key="not-used",
            base_url=flavor_base_url,
            http_client=httpx2.Client(
                auth=auth,
                event_hooks={"response": [make_posit_error_hook(OpenAIError)]},
            ),
        )
        self._async_client = AsyncOpenAI(
            api_key="not-used",
            base_url=flavor_base_url,
            http_client=httpx2.AsyncClient(
                auth=auth,
                event_hooks={
                    "response": [make_posit_error_hook_async(OpenAIError)]
                },
            ),
        )
        self._base_url = flavor_base_url

    def has_batch_support(self) -> bool:
        # The gateway has no batch endpoints; a live test flags when it gains
        # them (`test_posit_gateway_still_lacks_batch_endpoints`).
        return False

    def set_model(self, value: str) -> "PositAnthropicProvider | PositOpenAIProvider":
        if value.startswith("claude"):
            return PositAnthropicProvider(
                base_url=self._gateway_base_url,
                credentials=self._credentials,
                cache=self._cache,
                name=self.name,
            )
        return self

    def _strict_flag(self, model: Model) -> bool | None:
        # The gateway serves models from several providers behind an
        # OpenAI-compatible API; only OpenAI's own models can be counted on
        # to enforce strict mode for structured outputs. (The gateway catalog
        # doesn't guarantee the `openai/` naming yet, hence a heuristic.)
        return True if model.name.startswith("openai/") else None

    def list_models(self) -> list[ModelInfo]:
        return list_models_posit(self._gateway_base_url, self._credentials)


def ChatPosit(
    *,
    system_prompt: Optional[str] = None,
    base_url: str = "https://gateway.posit.ai",
    model: Optional[str] = None,
    credentials: Optional[Callable[[], str]] = None,
    cache: Literal["5m", "1h", "none"] = "5m",
) -> "Chat[Any, Any]":
    """
    Chat with a model hosted by Posit AI.

    [Posit AI](https://posit.ai) provides access to a curated set of models
    for Posit subscribers. The gateway exposes two API flavors: Claude models
    are served via the Anthropic Messages API and all other models are
    served via an OpenAI-compatible API. `ChatPosit()` automatically picks
    the appropriate flavor based on the model name.

    Prerequisites
    -------------

    ::: {.callout-note}
    ## Python requirements

    Claude models require the `anthropic` package: `pip install "chatlas[posit]"`.
    OpenAI-compatible models work with the base `chatlas` install.
    :::

    ::: {.callout-note}
    ## Authentication

    By default, `ChatPosit()` authenticates with an OAuth device flow
    against `login.posit.cloud`: the first time you use it, you'll be
    prompted to visit a URL and enter a code. The resulting tokens are
    cached on disk and refreshed automatically, so you should only need to
    do this once per machine.
    :::

    Examples
    --------

    ```python
    from chatlas import ChatPosit

    chat = ChatPosit()
    chat.chat("Tell me three jokes about statisticians")
    ```

    Parameters
    ----------
    system_prompt
        A system prompt to set the behavior of the assistant.
    base_url
        The base URL of the Posit AI gateway.
    model
        The model to use for the chat. The default, None, will pick a
        reasonable default, and warn you about it. We strongly recommend
        explicitly choosing a model for all but the most casual use.
    credentials
        A zero-argument function that returns a bearer token string. If
        omitted, `ChatPosit()` manages the OAuth device-flow login and its
        on-disk token cache automatically.
    cache
        How long to cache inputs? Defaults to "5m" (five minutes). Only
        applies when a Claude model is selected. See `ChatAnthropic` for
        details.

    Returns
    -------
    Chat
        A chat object that retains the state of the conversation. Note that
        the concrete provider (and hence some response-object typing
        precision) depends on whether a Claude model or another model was
        selected.
    """
    if model is None:
        model = log_model_default("claude-sonnet-5-5")

    token_provider = credentials or PositCredentials().get_token

    provider: "PositAnthropicProvider | PositOpenAIProvider"
    if model.startswith("claude"):
        provider = PositAnthropicProvider(
            base_url=base_url,
            credentials=token_provider,
            cache=cache,
        )
    else:
        provider = PositOpenAIProvider(
            base_url=base_url,
            credentials=token_provider,
            cache=cache,
        )

    return Chat(provider=provider, model=Model(name=model), system_prompt=system_prompt)
