# with_tool_context

``` python
with_tool_context(context)
```

Temporarily make a tool context available.

This is mainly useful for testing a tool function that calls `tool_context()` outside of a live `Chat`.

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| context | [ToolContext](https://posit-dev.github.io/chatlas/reference/types.ToolContext.html#chatlas.types.ToolContext) | The context to make available to `tool_context()` for the duration of the `with` block. | *required* |

## Examples

``` python
from chatlas import tool_context, with_tool_context
from chatlas.types import ContentToolRequest, ToolContext


def current_request_id() -> str:
    return tool_context().request.id


request = ContentToolRequest(id="abc", name="current_request_id", arguments={})
with with_tool_context(ToolContext(request=request, turns=[])):
    assert current_request_id() == "abc"
```
