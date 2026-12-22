# ChatOpenRouter

``` python
ChatOpenRouter(
    system_prompt=None,
    model=None,
    api_key=None,
    base_url='https://openrouter.ai/api/v1',
    seed=MISSING,
    cache='5m',
    strict=False,
    kwargs=None,
)
```

Chat with one of the many models hosted on OpenRouter.

OpenRouter provides access to a wide variety of language models from different providers through a unified API. Support for features depends on the underlying model that you use.

## Prerequisites

> **NOTE:**
>
> Sign up at <https://openrouter.ai> to get an API key.

## Examples

``` python
import os
from chatlas import ChatOpenRouter

chat = ChatOpenRouter(api_key=os.getenv("OPENROUTER_API_KEY"))
chat.chat("What is the capital of France?")
```

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| system_prompt | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | A system prompt to set the behavior of the assistant. | `None` |
| model | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str) \| [Model](https://posit-dev.github.io/chatlas/reference/types.Model.html#chatlas.types.Model)\] | The model to use for the chat. The default, None, will pick a reasonable default, and warn you about it. We strongly recommend explicitly choosing a model for all but the most casual use. See <https://openrouter.ai/models> for available models. | `None` |
| api_key | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str) \| [Callable](https://docs.python.org/3/library/typing.html#typing.Callable)\[\[\], [str](https://docs.python.org/3/builtins/stdtypes.html#str)\]\] | The API key to use for authentication. You generally should not supply this directly, but instead set the `OPENROUTER_API_KEY` environment variable. Can also be a function that returns the key, which is called before each request (useful for tokens that expire). | `None` |
| base_url | [str](https://docs.python.org/3/builtins/stdtypes.html#str) | The base URL to the endpoint; the default uses OpenRouter’s API. | `'https://openrouter.ai/api/v1'` |
| seed | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[int](https://docs.python.org/3/builtins/functions.html#int)\] \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | Optional integer seed that the model uses to try and make output more reproducible. | `MISSING` |
| cache | [Literal](https://docs.python.org/3/library/typing.html#typing.Literal)\['5m', '1h', 'none'\] | How long to cache inputs for Claude models. Defaults to “5m” (five minutes). Set to “1h” to cache for one hour or “none” to disable caching. Other models are unaffected. | `'5m'` |
| strict | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether to use OpenAI’s strict mode for structured outputs (`response_format`). Only enable this if the underlying model’s provider supports it. | `False` |
| kwargs | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\['ChatClientArgs'\] | Additional arguments to pass to the `openai.OpenAI()` client constructor. | `None` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | [Chat](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat) | A chat object that retains the state of the conversation. |

## Note

This function is a lightweight wrapper around [`ChatOpenAICompletions`](https://posit-dev.github.io/chatlas/reference/ChatOpenAICompletions.html#chatlas.ChatOpenAICompletions) with the defaults tweaked for OpenRouter.

Each turn’s cost is the charge OpenRouter reports for that request (see OpenRouter’s [usage accounting documentation](https://openrouter.ai/docs/use-cases/usage-accounting)).

## Note

Pasting an API key into a chat constructor (e.g., `ChatOpenRouter(api_key="...")`) is the simplest way to get started, and is fine for interactive use, but is problematic for code that may be shared with others.

Instead, consider using environment variables or a configuration file to manage your credentials. One popular way to manage credentials is to use a `.env` file to store your credentials, and then use the `python-dotenv` package to load them into your environment.

``` shell
pip install python-dotenv
```

``` shell
# .env
OPENROUTER_API_KEY=...
```

``` python
from chatlas import ChatOpenRouter
from dotenv import load_dotenv

load_dotenv()
chat = ChatOpenRouter()
chat.console()
```

Another, more general, solution is to load your environment variables into the shell before starting Python (maybe in a `.bashrc`, `.zshrc`, etc. file):

``` shell
export OPENROUTER_API_KEY=...
```
