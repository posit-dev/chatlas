# Provider

``` python
Provider(name, model=None, base_url=None)
```

A model provider interface for a [`Chat`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat).

This abstract class defines the interface a model provider must implement in order to be used with a [`Chat`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat) instance. The provider is responsible for performing the actual chat completion, and for handling the streaming of the completion results.

Note that this class is exposed for developers who wish to implement their own provider. In general, you should not need to interact with this class directly.

## Attributes

| Name | Description |
|----|----|
| [base_url](#chatlas.Provider.base_url) | The base URL the provider sends requests to, if known. |
| [model](#chatlas.Provider.model) | Deprecated: use [`model`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.model) instead. |
| [name](#chatlas.Provider.name) | Get the name of the provider |
| [supported_builtin_tools](#chatlas.Provider.supported_builtin_tools) | The provider-agnostic built-in tool classes (e.g. `ToolWebSearch`) that this |
| [unsupported_builtin_tool_hint](#chatlas.Provider.unsupported_builtin_tool_hint) | Provider-specific context added to the error raised by |

## Methods

| Name | Description |
|----|----|
| [batch_poll](#chatlas.Provider.batch_poll) | Poll the status of a submitted batch. |
| [batch_result_turn](#chatlas.Provider.batch_result_turn) | Convert a batch result to a Turn. |
| [batch_retrieve](#chatlas.Provider.batch_retrieve) | Retrieve results from a completed batch. |
| [batch_status](#chatlas.Provider.batch_status) | Get the status of a batch. |
| [batch_submit](#chatlas.Provider.batch_submit) | Submit a batch of conversations for processing. |
| [check_builtin_tool_support](#chatlas.Provider.check_builtin_tool_support) | Raise if this provider can’t translate `tool` into its API’s format. |
| [close](#chatlas.Provider.close) | Release resources held by this provider (e.g., HTTP connection pools, |
| [close_async](#chatlas.Provider.close_async) | Asynchronous variant of `close()`. |
| [has_batch_support](#chatlas.Provider.has_batch_support) | Returns whether this provider supports batch processing. |
| [list_models](#chatlas.Provider.list_models) | List all available models for the provider. |
| [set_model](#chatlas.Provider.set_model) | Get the provider to use after the chat’s model changes to `value`. |
| [stream_content](#chatlas.Provider.stream_content) | Content to yield for `chunk`. |
| [structured_output_tool](#chatlas.Provider.structured_output_tool) | The private tool added to the request to implement `data_model`, for |
| [value_cost](#chatlas.Provider.value_cost) | Compute the cost for a completion. |
| [value_reasoning_level](#chatlas.Provider.value_reasoning_level) | The reasoning effort level that the request arguments `kwargs` send, |
| [value_reasoning_tokens](#chatlas.Provider.value_reasoning_tokens) | Number of reasoning tokens in the completion, or None if the provider |

### batch_poll

``` python
Provider.batch_poll(batch)
```

Poll the status of a submitted batch.

Args: batch: Batch information returned from batch_submit

Returns: Updated batch information

### batch_result_turn

``` python
Provider.batch_result_turn(result, has_data_model=False)
```

Convert a batch result to a Turn.

Args: result: Individual BatchResult from batch_retrieve has_data_model: Whether the request used a structured data model

Returns: Turn object or None if the result was an error

### batch_retrieve

``` python
Provider.batch_retrieve(batch)
```

Retrieve results from a completed batch.

Args: batch: Batch information

Returns: List of BatchResult objects, one for each request in the batch

### batch_status

``` python
Provider.batch_status(batch)
```

Get the status of a batch.

Args: batch: Batch information

Returns: BatchStatus with processing status information

### batch_submit

``` python
Provider.batch_submit(conversations, data_model=None, tools=None, *, model)
```

Submit a batch of conversations for processing.

Args: conversations: List of conversation histories (each is a list of Turns) data_model: Optional structured data model for responses tools: Built-in (provider-executed) tools to include in each request. Batches are a single round trip, so regular `Tool`s – which require running Python code and sending the result back – aren’t supported here; callers must filter those out first. model: The model to send the conversations to

Returns: BatchInfo containing batch job information

### check_builtin_tool_support

``` python
Provider.check_builtin_tool_support(tool)
```

Raise if this provider can’t translate `tool` into its API’s format.

Called when a built-in tool is registered with a [`Chat`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat), so that unsupported tools fail immediately rather than being silently dropped (or rejected by a cryptic API error) on the first request.

### close

``` python
Provider.close()
```

Release resources held by this provider (e.g., HTTP connection pools, database sessions).

This is best-effort and only closes synchronous resources; use `close_async()` to also release asynchronous resources. Providers only close resources they created themselves – clients or connections supplied by the caller are left open. Implementations must be safe to call multiple times.

The default implementation does nothing.

### close_async

``` python
Provider.close_async()
```

Asynchronous variant of `close()`.

Releases both synchronous and asynchronous resources held by this provider. The default implementation calls `close()`.

### has_batch_support

``` python
Provider.has_batch_support()
```

Returns whether this provider supports batch processing. Override this method to return True for providers that implement batch methods.

### list_models

``` python
Provider.list_models()
```

List all available models for the provider.

### set_model

``` python
Provider.set_model(value)
```

Get the provider to use after the chat’s model changes to `value`.

Called when [`model`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.model) is set. The default returns the provider unchanged. Providers that dispatch to a different API flavor based on the model name (e.g., Posit AI) override this to return a different provider instance when the new model belongs to another flavor. The chat keeps the model name; providers must not store it.

#### Returns

| Name | Type | Description |
|----|----|----|
|  | [Provider](https://posit-dev.github.io/chatlas/reference/Provider.html#chatlas.Provider) | The provider to use for subsequent requests (possibly `self`). |

### stream_content

``` python
Provider.stream_content(chunk, completion, turns=())
```

Content to yield for `chunk`.

`completion` is the result of merging every chunk up to and including `chunk` (i.e. `stream_merge_chunks` runs first). Providers needing cross-chunk state read it from there rather than storing it on `self`: a single provider instance is shared across forked chats (`Chat.__deepcopy__` keeps `provider` by reference), so several streams can be in flight at once.

`turns` is the full request history (prior turns plus the newest user turn) that produced this stream, for providers that need to resolve content referencing something outside `completion` itself (e.g. Anthropic’s `document_index` citations, which can reference a document from an earlier turn). Defaults to `()` for callers that don’t have it.

### structured_output_tool

``` python
Provider.structured_output_tool(data_model, model_name)
```

The private tool added to the request to implement `data_model`, for providers that implement structured output via tool calling.

### value_cost

``` python
Provider.value_cost(completion, tokens=None, *, model)
```

Compute the cost for a completion.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| completion | `ChatCompletionT` | The completion object from the provider. | *required* |
| tokens | [tuple](https://docs.python.org/3/builtins/stdtypes.html#tuple)\[[int](https://docs.python.org/3/builtins/functions.html#int), [int](https://docs.python.org/3/builtins/functions.html#int), [int](https://docs.python.org/3/builtins/functions.html#int)\] \| None | Optional pre-computed tokens tuple. If not provided, will be extracted from the completion. | `None` |
| model | [Model](https://posit-dev.github.io/chatlas/reference/types.Model.html#chatlas.types.Model) | The model the completion was requested from. | *required* |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | [float](https://docs.python.org/3/builtins/functions.html#float) \| None | The cost in USD, or None if cost cannot be computed. |

### value_reasoning_level

``` python
Provider.value_reasoning_level(kwargs)
```

The reasoning effort level that the request arguments `kwargs` send, exactly as sent (e.g. “low”, “high”), or None if they send no level (a token budget isn’t a level).

### value_reasoning_tokens

``` python
Provider.value_reasoning_tokens(completion)
```

Number of reasoning tokens in the completion, or None if the provider does not report them separately.
