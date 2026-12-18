# tool_context

``` python
tool_context()
```

Access the context of the tool call currently in flight.

Call this from inside a tool function to see which `ContentToolRequest` triggered the call, and the conversation history that led up to it, without needing the `Chat` object passed in as an argument.

This works the same way for synchronous, `async`, and generator tools, including after an `await`.

## Returns

| Name | Type | Description |
|----|----|----|
|  | [ToolContext](https://posit-dev.github.io/chatlas/reference/types.ToolContext.html#chatlas.types.ToolContext) | The context of the currently-running tool call. |

## Raises

| Name | Type | Description |
|----|----|----|
|  | [RuntimeError](https://docs.python.org/3/builtins/exceptions.html#RuntimeError) | If called outside of a tool invocation made by a `Chat`. Use `with_tool_context()` to supply a context when testing a tool function on its own. |

## Examples

``` python
from chatlas import tool_context


def current_request_id() -> str:
    "Report the id of the tool request currently being handled."
    return tool_context().request.id
```
