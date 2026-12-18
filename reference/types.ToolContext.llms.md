# types.ToolContext

``` python
types.ToolContext(request, turns)
```

The context available to a tool while it’s being called.

An instance of this class is returned by `tool_context()`. It’s read-only – if a tool needs to share mutable state with other tools or with the calling code, give it a shared object (e.g. a class instance, or a variable captured in a closure) when you define it.

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| request | [ContentToolRequest](https://posit-dev.github.io/chatlas/reference/types.ContentToolRequest.html#chatlas.types.ContentToolRequest) | The tool request that triggered this call. | *required* |
| turns | [Sequence](https://docs.python.org/3/library/typing.html#typing.Sequence)\[[Turn](https://posit-dev.github.io/chatlas/reference/Turn.html#chatlas.Turn)\] | The conversation history up to and including the assistant turn that issued `request` (including the system prompt, if any, as the first turn). Sibling tool results from the same turn aren’t included yet, since they’re only added to the conversation once every tool request in the turn has been handled. | *required* |
