# types.Model

``` python
types.Model(name, params=StandardModelParams(), extra_args=dict())
```

A model configuration.

A `Model` captures the details of a specific model: its name, standard parameters, and any extra arguments to include in the API request body. It’s paired with a [`Provider`](https://posit-dev.github.io/chatlas/reference/Provider.html#chatlas.Provider), which captures *who* you’re talking to, while the `Model` captures *what* you’re asking for.

You generally don’t need to create `Model` objects directly; they’re created for you by `Chat*()` functions like [`ChatOpenAI`](https://posit-dev.github.io/chatlas/reference/ChatOpenAI.html#chatlas.ChatOpenAI) and [`ChatAnthropic`](https://posit-dev.github.io/chatlas/reference/ChatAnthropic.html#chatlas.ChatAnthropic). Use [`get_model_object`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.get_model_object) to get the one a chat is using.

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| name | [str](https://docs.python.org/3/builtins/stdtypes.html#str) | Name of the model (e.g. `"gpt-4.1"`, `"claude-sonnet-4-6"`). | *required* |
| params | `StandardModelParams` | Standard model parameters, as set by [`set_model_params`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.set_model_params). | `StandardModelParams()` |
| extra_args | [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Any](https://docs.python.org/3/library/typing.html#typing.Any)\] | Extra arguments to include in every request body (the same as `Chat(kwargs_chat=)`). | `dict()` |

## Examples

``` python
from chatlas.types import Model

Model(name="gpt-4.1")
Model(name="claude-sonnet-4-6", params={"temperature": 0})
```
