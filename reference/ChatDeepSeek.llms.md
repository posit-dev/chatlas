# ChatDeepSeek

``` python
ChatDeepSeek(
    system_prompt=None,
    model=None,
    api_key=None,
    base_url='https://api.deepseek.com',
    reasoning_effort=None,
    seed=MISSING,
    kwargs=None,
)
```

Chat with a model hosted on DeepSeek.

DeepSeek is a platform for AI inference with competitive pricing and performance.

## Prerequisites

> **NOTE:**
>
> Sign up at <https://platform.deepseek.com> to get an API key.

## Examples

``` python
import os
from chatlas import ChatDeepSeek

chat = ChatDeepSeek(api_key=os.getenv("DEEPSEEK_API_KEY"))
chat.chat("What is the capital of France?")
```

## Known limitations

- PDFs are not supported.
- Structured data extraction can fail, since DeepSeek doesn’t always follow the requested schema.

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| system_prompt | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | A system prompt to set the behavior of the assistant. | `None` |
| model | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str) \| [Model](https://posit-dev.github.io/chatlas/reference/types.Model.html#chatlas.types.Model)\] | The model to use for the chat. The default, None, will pick a reasonable default, and warn you about it. We strongly recommend explicitly choosing a model for all but the most casual use. | `None` |
| api_key | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str) \| [Callable](https://docs.python.org/3/library/typing.html#typing.Callable)\[\[\], [str](https://docs.python.org/3/builtins/stdtypes.html#str)\]\] | The API key to use for authentication. You generally should not supply this directly, but instead set the `DEEPSEEK_API_KEY` environment variable. Can also be a function that returns the key, which is called before each request (useful for tokens that expire). | `None` |
| base_url | [str](https://docs.python.org/3/builtins/stdtypes.html#str) | The base URL to the endpoint; the default uses DeepSeek’s API. | `'https://api.deepseek.com'` |
| reasoning_effort | 'Optional\[ReasoningEffort\]' | DeepSeek models think by default. Use this to control how much effort goes into reasoning: `"low"`, `"high"`, or `"max"`, or `"none"` to turn thinking off. | `None` |
| seed | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[int](https://docs.python.org/3/builtins/functions.html#int)\] \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | Optional integer seed that DeepSeek uses to try and make output more reproducible. | `MISSING` |
| kwargs | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\['ChatClientArgs'\] | Additional arguments to pass to the `openai.OpenAI()` client constructor. | `None` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | [Chat](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat) | A chat object that retains the state of the conversation. |

## Note

This function is a lightweight wrapper around [`ChatOpenAICompletions`](https://posit-dev.github.io/chatlas/reference/ChatOpenAICompletions.html#chatlas.ChatOpenAICompletions) with the defaults tweaked for DeepSeek.

## Note

Pasting an API key into a chat constructor (e.g., `ChatDeepSeek(api_key="...")`) is the simplest way to get started, and is fine for interactive use, but is problematic for code that may be shared with others.

Instead, consider using environment variables or a configuration file to manage your credentials. One popular way to manage credentials is to use a `.env` file to store your credentials, and then use the `python-dotenv` package to load them into your environment.

``` shell
pip install python-dotenv
```

``` shell
# .env
DEEPSEEK_API_KEY=...
```

``` python
from chatlas import ChatDeepSeek
from dotenv import load_dotenv

load_dotenv()
chat = ChatDeepSeek()
chat.console()
```

Another, more general, solution is to load your environment variables into the shell before starting Python (maybe in a `.bashrc`, `.zshrc`, etc. file):

``` shell
export DEEPSEEK_API_KEY=...
```
