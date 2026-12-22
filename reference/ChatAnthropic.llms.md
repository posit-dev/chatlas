# ChatAnthropic

``` python
ChatAnthropic(
    system_prompt=None,
    model=None,
    max_tokens=32000,
    reasoning=None,
    cache='5m',
    structured_output_mode='auto',
    api_key=None,
    kwargs=None,
)
```

Chat with an Anthropic Claude model.

[Anthropic](https://www.anthropic.com) provides a number of chat based models under the [Claude](https://www.anthropic.com/claude) moniker.

## Prerequisites

> **NOTE:**
>
> Note that a Claude Pro membership does not give you the ability to call models via the API. You will need to go to the [developer console](https://console.anthropic.com/account/keys) to sign up (and pay for) a developer account that will give you an API key that you can use with this package.

> **NOTE:**
>
> `ChatAnthropic` requires the `anthropic` package: `pip install "chatlas[anthropic]"`.

## Examples

``` python
import os
from chatlas import ChatAnthropic

chat = ChatAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
chat.chat("What is the capital of France?")
```

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| system_prompt | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | A system prompt to set the behavior of the assistant. | `None` |
| model | 'Optional\[ModelParam \| Model\]' | The model to use for the chat. The default, None, will pick a reasonable default, and warn you about it. We strongly recommend explicitly choosing a model for all but the most casual use. | `None` |
| max_tokens | [int](https://docs.python.org/3/builtins/functions.html#int) | Maximum number of tokens to generate before stopping. | `32000` |
| reasoning | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\['int \| ReasoningEffort \| ThinkingConfigEnabledParam'\] | Controls Claude’s extended thinking. Pass a string effort level (`"low"`, `"medium"`, `"high"`, `"xhigh"`, or `"max"`) to enable adaptive thinking, where Claude decides how much to think based on the requested effort. Alternatively, pass an integer to set a fixed thinking budget (the number of tokens allocated to reasoning; must be ≥1024 and less than `max_tokens`). Fixed budgets are deprecated on Claude Opus 4.6 / Sonnet 4.6 and rejected by later models (including the default, Claude Sonnet 5), so use an effort level there. See [extended thinking](https://docs.claude.com/en/docs/build-with-claude/extended-thinking) for details. | `None` |
| cache | [Literal](https://docs.python.org/3/library/typing.html#typing.Literal)\['5m', '1h', 'none'\] | How long to cache inputs? Defaults to “5m” (five minutes). Set to “none” to disable caching or “1h” to cache for one hour. See the Caching section for details. | `'5m'` |
| structured_output_mode | `StructuredOutputMode` | How to extract structured data (`data_model=`). `"auto"` (the default) uses Claude’s native structured output, which streams, and falls back to a tool call when the model or the schema isn’t supported (e.g., a recursive model, or many optional fields). `"native"` uses only native structured output; `"tool"` uses only the tool call, which doesn’t stream. | `'auto'` |
| api_key | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str) \| [Callable](https://docs.python.org/3/library/typing.html#typing.Callable)\[\[\], [str](https://docs.python.org/3/builtins/stdtypes.html#str)\]\] | The API key to use for authentication. You generally should not supply this directly, but instead set the `ANTHROPIC_API_KEY` environment variable. Can also be a function that returns the key, which is called before each request (useful for tokens that expire). | `None` |
| kwargs | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\['ChatClientArgs'\] | Additional arguments to pass to the `anthropic.Anthropic()` client constructor. Note that the client defaults `base_url` to the `ANTHROPIC_BASE_URL` environment variable when it is set, so setting that variable is enough to route requests through a proxy or gateway. | `None` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | [Chat](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat) | A Chat object. |

## Note

Pasting an API key into a chat constructor (e.g., `ChatAnthropic(api_key="...")`) is the simplest way to get started, and is fine for interactive use, but is problematic for code that may be shared with others.

Instead, consider using environment variables or a configuration file to manage your credentials. One popular way to manage credentials is to use a `.env` file to store your credentials, and then use the `python-dotenv` package to load them into your environment.

``` shell
pip install python-dotenv
```

``` shell
# .env
ANTHROPIC_API_KEY=...
```

``` python
from chatlas import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()
chat = ChatAnthropic()
chat.console()
```

Another, more general, solution is to load your environment variables into the shell before starting Python (maybe in a `.bashrc`, `.zshrc`, etc. file):

``` shell
export ANTHROPIC_API_KEY=...
```

## Caching

Reusing a long prompt can save money because cache reads cost less than ordinary input. Claude charges 1.25 times the input rate for five-minute cache writes and twice the input rate for one-hour writes.

Use `chat.get_tokens()` to see cache reads and `chat.get_cost()` to estimate the cost. See [Anthropic’s prompt caching guide](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) for minimum prompt lengths and pricing.
