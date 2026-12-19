# types.Model

``` python
types.Model(
    name,
    params=StandardModelParams(),
    extra_args=dict(),
    structured_output_mode='auto',
)
```

A model configuration.

A `Model` captures the details of a specific model: its name, standard parameters, and any extra arguments to include in the API request body. It’s paired with a [`Provider`](https://posit-dev.github.io/chatlas/reference/Provider.html#chatlas.Provider), which captures *who* you’re talking to, while the `Model` captures *what* you’re asking for.

You generally don’t need to create `Model` objects directly: `Chat*()` functions like [`ChatOpenAI`](https://posit-dev.github.io/chatlas/reference/ChatOpenAI.html#chatlas.ChatOpenAI) and [`ChatAnthropic`](https://posit-dev.github.io/chatlas/reference/ChatAnthropic.html#chatlas.ChatAnthropic) create one from the model name you give them. To choose a model’s other settings up front, pass a `Model` wherever those functions accept a model name. Use [`get_model_object`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.get_model_object) to get the one a chat is using.

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| name | [str](https://docs.python.org/3/builtins/stdtypes.html#str) | Name of the model (e.g. `"gpt-4.1"`, `"claude-sonnet-4-6"`). | *required* |
| params | `StandardModelParams` | Standard model parameters, as set by [`set_model_params`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.set_model_params). | `StandardModelParams()` |
| extra_args | [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Any](https://docs.python.org/3/library/typing.html#typing.Any)\] | Extra arguments to include in every request body (the same as `Chat(kwargs_chat=)`). | `dict()` |
| structured_output_mode | `StructuredOutputMode` | How to extract structured data (`data_model=`) from a model that offers more than one way: Claude models, and any model on [`ChatBedrock`](https://posit-dev.github.io/chatlas/reference/ChatBedrock.html#chatlas.ChatBedrock). `"auto"` (the default) uses the model’s native structured output, which streams, and falls back to a tool call when the model or the schema isn’t supported (e.g., a recursive model with Claude). `"native"` uses only native structured output; `"tool"` uses only the tool call, which doesn’t stream. Models with a single way ignore this. | `'auto'` |

## Examples

``` python
from chatlas.types import Model

Model(name="gpt-4.1")
Model(name="claude-sonnet-4-6", params={"temperature": 0})
```

``` python
from chatlas import ChatAnthropic

chat = ChatAnthropic(
    model=Model(name="claude-sonnet-4-6", params={"temperature": 0})
)
```
