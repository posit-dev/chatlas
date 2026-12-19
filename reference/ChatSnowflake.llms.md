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
    kwargs=None,
)
```

Chat with a Snowflake Cortex LLM

https://docs.snowflake.com/en/user-guide/snowflake-cortex/llm-functions

Each `ChatSnowflake()` holds an underlying Snowpark session (and Snowflake connection). In long-lived applications that create a chat per session (e.g., Shiny), call [`Chat.close()`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.close) when the session ends to release it – for example, `session.on_ended(chat.close)`.

## Prerequisites

> **NOTE:**
>
> `ChatSnowflake` requires the `snowflake-core` and `snowflake-snowpark-python` packages: `pip install "chatlas[snowflake]"`.

> **NOTE:**
>
> Snowflake provides a handful of ways to authenticate, but it’s recommended to use [key-pair auth](https://docs.snowflake.com/en/developer-guide/python-connector/python-connector-connect#label-python-connection-toml) to generate a `private_key_file`. It’s also recommended to place your credentials in a [`connections.toml` file](https://docs.snowflake.com/en/developer-guide/snowpark/python/creating-session#connect-by-using-the-connections-toml-file).
>
> This way, once your credentials are in the `connections.toml` file, you can simply call `ChatSnowflake(connection_name="my_connection")` to authenticate. If you don’t want to use a `connections.toml` file, you can specify the connection parameters directly (with `account`, `user`, `password`, etc.).

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| system_prompt | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | A system prompt to set the behavior of the assistant. | `None` |
| model | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str) \| [Model](https://posit-dev.github.io/chatlas/reference/types.Model.html#chatlas.types.Model)\] | The model to use for the chat. The default, None, will pick a reasonable default, and warn you about it. We strongly recommend explicitly choosing a model for all but the most casual use. | `None` |
| connection_name | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | The name of the connection (i.e., section) within the connections.toml file. This is useful if you want to keep your credentials in a connections.toml file rather than specifying them directly in the arguments. https://docs.snowflake.com/en/developer-guide/snowpark/python/creating-session#connect-by-using-the-connections-toml-file | `None` |
| account | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | Your Snowflake account identifier. Required if `connection_name` is not provided. https://docs.snowflake.com/en/user-guide/admin-account-identifier | `None` |
| user | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | Your Snowflake user name. Required if `connection_name` is not provided. | `None` |
| password | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | Your Snowflake password. Required if doing password authentication and `connection_name` is not provided. | `None` |
| private_key_file | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | The path to your private key file. Required if you are using key pair authentication. https://docs.snowflake.com/en/user-guide/key-pair-auth | `None` |
| private_key_file_pwd | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | The password for your private key file. Required if you are using key pair authentication. https://docs.snowflake.com/en/user-guide/key-pair-auth | `None` |
| session | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\['Session'\] | A `snowflake.snowpark.Session` to use for the connection. If not provided, a new session will be created from the other connection parameters. Note that calling [`Chat.close()`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.close) does not close a caller-supplied `Session` – it only closes a session that chatlas created itself. | `None` |
| kwargs | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[dict](https://docs.python.org/3/builtins/stdtypes.html#dict)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str), 'str \| int'\]\] | Additional keyword arguments passed along to the Snowflake connection builder. These can include any parameters supported by the `snowflake-snowpark-python` package. https://docs.snowflake.com/en/developer-guide/snowpark/python/creating-session#connect-by-specifying-connection-parameters | `None` |
