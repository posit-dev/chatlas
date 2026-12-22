from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional

import httpx2
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel

from ._chat import Chat
from ._content import Content
from ._content_file import materialize_url_content
from ._model import Model, as_model
from ._provider import ModelInfo, StandardModelParams, no_file_management
from ._provider_anthropic import AnthropicProvider
from ._provider_openai_completions import OpenAICompletionsProvider
from ._snowflake_auth import (
    SnowflakeAccess,
    SnowflakeHttpx2Auth,
    partner,
    resolve_access,
)
from ._tools import Tool, ToolBuiltIn
from ._turn import Turn

if TYPE_CHECKING:
    from snowflake.snowpark import Session

    from ._provider_anthropic import ContentBlockParam
    from .types.openai import SubmitInputArgs as OpenAISubmitInputArgs


def ChatSnowflake(
    *,
    system_prompt: Optional[str] = None,
    model: Optional[str | Model] = None,
    connection_name: Optional[str] = None,
    account: Optional[str] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    private_key_file: Optional[str] = None,
    private_key_file_pwd: Optional[str] = None,
    session: Optional["Session"] = None,
    credentials: Optional[Callable[[], str]] = None,
    cache: Literal["5m", "1h", "none"] = "5m",
    kwargs: Optional[dict[str, "str | int"]] = None,
) -> "Chat[Any, Any]":
    """
    Chat with a Snowflake Cortex LLM

    Uses the [Cortex REST
    API](https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-rest-api).
    Claude models are served via its Anthropic Messages API and all other models
    via its OpenAI-compatible API. `ChatSnowflake()` automatically picks the
    appropriate one based on the model name.

    Prerequisites
    -------------

    ::: {.callout-note}
    ## Python requirements

    `ChatSnowflake()` requires some additional packages:
    `pip install "chatlas[snowflake]"`.

    Logging in with a password or single sign-on also requires Snowpark:
    `pip install snowflake-snowpark-python`.
    :::

    ::: {.callout-note}
    ## Snowflake credentials

    Snowflake provides a handful of ways to authenticate, but it's recommended
    to use [key-pair
    auth](https://docs.snowflake.com/en/user-guide/key-pair-auth)
    to generate a `private_key_file`. It's also recommended to place your
    credentials in a [`connections.toml`
    file](https://docs.snowflake.com/en/developer-guide/snowpark/python/creating-session#connect-by-using-the-connections-toml-file).

    This way, once your credentials are in the `connections.toml` file, you can
    simply call `ChatSnowflake(connection_name="my_connection")` to
    authenticate. If you don't want to use a `connections.toml` file, you can
    specify the connection parameters directly (with `account`, `user`,
    `private_key_file`, etc.).

    If you provide neither, `ChatSnowflake()` looks for the `SNOWFLAKE_ACCOUNT`
    environment variable along with either `SNOWFLAKE_TOKEN` (an OAuth or
    programmatic access token) or `SNOWFLAKE_USER` and `SNOWFLAKE_PRIVATE_KEY`
    (a PEM-encoded private key, or a path to one). On Posit Workbench, it uses
    your Workbench-managed Snowflake credentials.

    In a Shiny app on Posit Connect, `ChatSnowflake()` uses the viewer's own
    Snowflake credentials if the app has a Snowflake [OAuth
    integration](https://docs.posit.co/connect/user/oauth-integrations/) for
    `SNOWFLAKE_ACCOUNT`. Create the chat inside the `server` function so that
    each viewer gets their own.

    Password and single sign-on logins hold a Snowflake session open. In
    long-lived applications that create a chat per session (e.g., Shiny), call
    [`Chat.close()`](`chatlas.Chat.close`) when the session ends to release it --
    for example, `session.on_ended(chat.close)`.
    :::

    Examples
    --------

    ```python
    from chatlas import ChatSnowflake

    chat = ChatSnowflake(connection_name="my_connection")
    chat.chat("Tell me three jokes about statisticians")
    ```

    Parameters
    ----------
    system_prompt
        A system prompt to set the behavior of the assistant.
    model
        The model to use for the chat. The default, None, will pick a reasonable
        default, and warn you about it. We strongly recommend explicitly
        choosing a model for all but the most casual use.
    connection_name
        The name of the connection (i.e., section) within the connections.toml file.
        This is useful if you want to keep your credentials in a connections.toml file
        rather than specifying them directly in the arguments.
        https://docs.snowflake.com/en/developer-guide/snowpark/python/creating-session#connect-by-using-the-connections-toml-file
    account
        Your Snowflake account identifier. Defaults to the `SNOWFLAKE_ACCOUNT`
        environment variable if `connection_name` is not provided.
        https://docs.snowflake.com/en/user-guide/admin-account-identifier
    user
        Your Snowflake user name.
    password
        Your Snowflake password. Requires the `snowflake-snowpark-python`
        package.
    private_key_file
        The path to your private key file. Required if you are using key pair authentication.
        https://docs.snowflake.com/en/user-guide/key-pair-auth
    private_key_file_pwd
        The password for your private key file, if it's encrypted.
        https://docs.snowflake.com/en/user-guide/key-pair-auth
    session
        A `snowflake.snowpark.Session` to use for the connection. Note that
        calling [`Chat.close()`](`chatlas.Chat.close`) does not close a
        caller-supplied `Session` -- it only closes a session that chatlas
        created itself.
    credentials
        A zero-argument function that returns a token (e.g., an OAuth or
        programmatic access token) to authenticate with. It's called on every
        request, so it can refresh a token that expires.
    cache
        How long to cache inputs? Defaults to "5m" (five minutes). Only
        applies when a Claude model is selected. See `ChatAnthropic` for
        details.
    kwargs
        Additional [connection
        parameters](https://docs.snowflake.com/en/developer-guide/snowpark/python/creating-session#connect-by-specifying-connection-parameters),
        such as `role` or `authenticator`.

    Returns
    -------
    Chat
        A chat object that retains the state of the conversation.
    """

    model = as_model(model, default="claude-sonnet-5-5")

    access = resolve_access(
        connection_name=connection_name,
        account=account,
        user=user,
        password=password,
        private_key_file=private_key_file,
        private_key_file_pwd=private_key_file_pwd,
        session=session,
        credentials=credentials,
        kwargs=kwargs,
    )

    return Chat(
        provider=snowflake_provider(model.name, access=access, cache=cache),
        model=model,
        system_prompt=system_prompt,
    )


def snowflake_provider(
    model: str,
    *,
    access: SnowflakeAccess,
    cache: Literal["5m", "1h", "none"],
    name: str = "Snowflake",
) -> "SnowflakeAnthropicProvider | SnowflakeOpenAIProvider":
    if is_claude(model):
        return SnowflakeAnthropicProvider(access=access, cache=cache, name=name)
    return SnowflakeOpenAIProvider(access=access, cache=cache, name=name)


def is_claude(model: str) -> bool:
    return model.startswith("claude")


@no_file_management
class SnowflakeAnthropicProvider(AnthropicProvider):
    """Reaches Snowflake Cortex's Anthropic Messages API."""

    supported_builtin_tools = ()

    def __init__(
        self,
        *,
        access: SnowflakeAccess,
        cache: Literal["5m", "1h", "none"] = "5m",
        name: str = "Snowflake",
    ):
        super().__init__(api_key="not-used", cache=cache, name=name)

        from anthropic import Anthropic, AsyncAnthropic

        self._access = access
        # The anthropic SDK appends "/v1/messages" itself
        self._base_url = f"{access.base_url}/api/v2/cortex"
        auth = SnowflakeHttpx2Auth(access)
        self._client = Anthropic(
            api_key="not-used",
            base_url=self._base_url,
            default_headers=snowflake_headers(access),
            http_client=httpx2.Client(auth=auth),
        )
        self._async_client = AsyncAnthropic(
            api_key="not-used",
            base_url=self._base_url,
            default_headers=snowflake_headers(access),
            http_client=httpx2.AsyncClient(auth=auth),
        )

    def set_model(
        self, value: str
    ) -> "SnowflakeAnthropicProvider | SnowflakeOpenAIProvider":
        if is_claude(value):
            return self
        provider = snowflake_provider(
            value, access=self._access, cache=self._cache, name=self.name
        )
        self._access = without_close(self._access)
        return provider

    def close(self) -> None:
        super().close()
        self._access.close()

    def list_models(self) -> list[ModelInfo]:
        raise NotImplementedError(LIST_MODELS_MESSAGE)

    def has_batch_support(self) -> bool:
        return False

    def token_count(
        self,
        turns: list[Turn],
        *,
        model: Model,
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
    ) -> int:
        raise NotImplementedError(TOKEN_COUNT_MESSAGE)

    async def token_count_async(
        self,
        turns: list[Turn],
        *,
        model: Model,
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
    ) -> int:
        raise NotImplementedError(TOKEN_COUNT_MESSAGE)

    @staticmethod
    def _as_content_block(content: Content) -> "ContentBlockParam":
        return AnthropicProvider._as_content_block(materialize_url_content(content))


@no_file_management
class SnowflakeOpenAIProvider(OpenAICompletionsProvider):
    """Reaches Snowflake Cortex's OpenAI-compatible Chat Completions API."""

    def __init__(
        self,
        *,
        access: SnowflakeAccess,
        cache: Literal["5m", "1h", "none"] = "5m",
        name: str = "Snowflake",
    ):
        super().__init__(api_key="not-used", name=name)

        self._access = access
        # Unused here (caching is Claude-only); stored so the setting survives
        # a round trip through `set_model()`.
        self._cache: Literal["5m", "1h", "none"] = cache
        self._base_url = f"{access.base_url}/api/v2/cortex/v1"
        auth = SnowflakeHttpx2Auth(access)
        self._client = OpenAI(
            api_key="not-used",
            base_url=self._base_url,
            default_headers=snowflake_headers(access),
            http_client=httpx2.Client(auth=auth),
        )
        self._async_client = AsyncOpenAI(
            api_key="not-used",
            base_url=self._base_url,
            default_headers=snowflake_headers(access),
            http_client=httpx2.AsyncClient(auth=auth),
        )

    def set_model(
        self, value: str
    ) -> "SnowflakeAnthropicProvider | SnowflakeOpenAIProvider":
        if not is_claude(value):
            return self
        provider = snowflake_provider(
            value, access=self._access, cache=self._cache, name=self.name
        )
        self._access = without_close(self._access)
        return provider

    def close(self) -> None:
        super().close()
        self._access.close()

    def list_models(self) -> list[ModelInfo]:
        raise NotImplementedError(LIST_MODELS_MESSAGE)

    def has_batch_support(self) -> bool:
        return False

    def token_count(
        self,
        turns: list[Turn],
        *,
        model: Model,
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
    ) -> int:
        raise NotImplementedError(TOKEN_COUNT_MESSAGE)

    def _strict_flag(self, model: Model) -> bool | None:
        # Without strict mode, OpenAI models don't always follow the schema.
        return True if model.name.startswith("openai-") else None

    def translate_model_params(
        self, params: StandardModelParams
    ) -> "OpenAISubmitInputArgs":
        res = super().translate_model_params(params)
        # Snowflake rejects `max_tokens`
        if "max_tokens" in res:
            res["max_completion_tokens"] = res.pop("max_tokens")
        return res


LIST_MODELS_MESSAGE = (
    ".list_models() is not yet implemented for Snowflake. "
    "To view model availability online, see https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-rest-api"
)

TOKEN_COUNT_MESSAGE = "Snowflake does not currently support token counting."


def snowflake_headers(access: SnowflakeAccess) -> dict[str, str]:
    headers = {"User-Agent": partner()}
    if access.role:
        headers["X-Snowflake-Role"] = access.role
    return headers


def without_close(access: SnowflakeAccess) -> SnowflakeAccess:
    # `Chat.model` closes the provider it switches away from, but the new
    # provider still needs the session.
    return replace(access, close=lambda: None)
