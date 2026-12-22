# ChatSnowflake

``` python
ChatSnowflake(
    system_prompt=None,
    model=None,
    connection_name=None,
    account=None,
    user=None,
    password=None,
    private_key_file=None,
    private_key_file_pwd=None,
    session=None,
    credentials=None,
    cache='5m',
    kwargs=None,
)
```

Chat with a Snowflake Cortex LLM

Uses the [Cortex REST API](https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-rest-api). Claude models are served via its Anthropic Messages API and all other models via its OpenAI-compatible API. `ChatSnowflake()` automatically picks the appropriate one based on the model name.

## Prerequisites

> **NOTE:**
>
> `ChatSnowflake()` requires some additional packages: `pip install "chatlas[snowflake]"`.
>
> Logging in with a password or single sign-on also requires Snowpark: `pip install snowflake-snowpark-python`.

> **NOTE:**
>
> Snowflake provides a handful of ways to authenticate, but it’s recommended to use [key-pair auth](https://docs.snowflake.com/en/user-guide/key-pair-auth) to generate a `private_key_file`. It’s also recommended to place your credentials in a [`connections.toml` file](https://docs.snowflake.com/en/developer-guide/snowpark/python/creating-session#connect-by-using-the-connections-toml-file).
>
> This way, once your credentials are in the `connections.toml` file, you can simply call `ChatSnowflake(connection_name="my_connection")` to authenticate. If you don’t want to use a `connections.toml` file, you can specify the connection parameters directly (with `account`, `user`, `private_key_file`, etc.).
>
> If you provide neither, `ChatSnowflake()` looks for the `SNOWFLAKE_ACCOUNT` environment variable along with either `SNOWFLAKE_TOKEN` (an OAuth or programmatic access token) or `SNOWFLAKE_USER` and `SNOWFLAKE_PRIVATE_KEY` (a PEM-encoded private key, or a path to one). On Posit Workbench, it uses your Workbench-managed Snowflake credentials.
>
> In a Shiny app on Posit Connect, `ChatSnowflake()` uses the viewer’s own Snowflake credentials if the app has a Snowflake [OAuth integration](https://docs.posit.co/connect/user/oauth-integrations/) for `SNOWFLAKE_ACCOUNT`. Create the chat inside the `server` function so that each viewer gets their own.
>
> Password and single sign-on logins hold a Snowflake session open. In long-lived applications that create a chat per session (e.g., Shiny), call [`Chat.close()`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.close) when the session ends to release it – for example, `session.on_ended(chat.close)`.

## Examples

``` python
from chatlas import ChatSnowflake

chat = ChatSnowflake(connection_name="my_connection")
chat.chat("Tell me three jokes about statisticians")
```

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| system_prompt | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | A system prompt to set the behavior of the assistant. | `None` |
| model | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str) \| [Model](https://posit-dev.github.io/chatlas/reference/types.Model.html#chatlas.types.Model)\] | The model to use for the chat. The default, None, will pick a reasonable default, and warn you about it. We strongly recommend explicitly choosing a model for all but the most casual use. | `None` |
| connection_name | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | The name of the connection (i.e., section) within the connections.toml file. This is useful if you want to keep your credentials in a connections.toml file rather than specifying them directly in the arguments. https://docs.snowflake.com/en/developer-guide/snowpark/python/creating-session#connect-by-using-the-connections-toml-file | `None` |
| account | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | Your Snowflake account identifier. Defaults to the `SNOWFLAKE_ACCOUNT` environment variable if `connection_name` is not provided. https://docs.snowflake.com/en/user-guide/admin-account-identifier | `None` |
| user | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | Your Snowflake user name. | `None` |
| password | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | Your Snowflake password. Requires the `snowflake-snowpark-python` package. | `None` |
| private_key_file | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | The path to your private key file. Required if you are using key pair authentication. https://docs.snowflake.com/en/user-guide/key-pair-auth | `None` |
| private_key_file_pwd | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | The password for your private key file, if it’s encrypted. https://docs.snowflake.com/en/user-guide/key-pair-auth | `None` |
| session | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\['Session'\] | A `snowflake.snowpark.Session` to use for the connection. Note that calling [`Chat.close()`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.close) does not close a caller-supplied `Session` – it only closes a session that chatlas created itself. | `None` |
| credentials | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[Callable](https://docs.python.org/3/library/typing.html#typing.Callable)\[\[\], [str](https://docs.python.org/3/builtins/stdtypes.html#str)\]\] | A zero-argument function that returns a token (e.g., an OAuth or programmatic access token) to authenticate with. It’s called on every request, so it can refresh a token that expires. | `None` |
| cache | [Literal](https://docs.python.org/3/library/typing.html#typing.Literal)\['5m', '1h', 'none'\] | How long to cache inputs? Defaults to “5m” (five minutes). Only applies when a Claude model is selected. See `ChatAnthropic` for details. | `'5m'` |
| kwargs | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[dict](https://docs.python.org/3/builtins/stdtypes.html#dict)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str), 'str \| int'\]\] | Additional [connection parameters](https://docs.snowflake.com/en/developer-guide/snowpark/python/creating-session#connect-by-specifying-connection-parameters), such as `role` or `authenticator`. | `None` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | [Chat](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat) | A chat object that retains the state of the conversation. |
