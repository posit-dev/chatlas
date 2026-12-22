# Chat

``` python
Chat(provider, system_prompt=None, kwargs_chat=None, *, model=None)
```

A chat object that can be used to interact with a language model.

A `Chat` is an sequence of sequence of user and assistant [`Turn`](https://posit-dev.github.io/chatlas/reference/Turn.html#chatlas.Turn)s sent to a specific [`Provider`](https://posit-dev.github.io/chatlas/reference/Provider.html#chatlas.Provider). A `Chat` takes care of managing the state associated with the chat; i.e. it records the messages that you send to the server, and the messages that you receive back. If you register a tool (i.e. an function that the assistant can call on your behalf), it also takes care of the tool loop.

You should generally not create this object yourself, but instead call [`ChatOpenAI`](https://posit-dev.github.io/chatlas/reference/ChatOpenAI.html#chatlas.ChatOpenAI) or friends instead.

## Attributes

| Name | Description |
|----|----|
| [conversation_id](#chatlas.Chat.conversation_id) | A property to get (or set) an identifier for the current conversation. |
| [current_display](#chatlas.Chat.current_display) | Get the currently active markdown display, if any. |
| [files](#chatlas.Chat.files) | Manage files hosted by this chat’s provider. |
| [kwargs_chat](#chatlas.Chat.kwargs_chat) | Additional arguments sent with every request (see `Chat(kwargs_chat=)`). |
| [model](#chatlas.Chat.model) | A property to get (or set) the model used by the chat. |
| [system_prompt](#chatlas.Chat.system_prompt) | A property to get (or set) the system prompt for the chat. |

## Methods

| Name | Description |
|----|----|
| [add_turn](#chatlas.Chat.add_turn) | Add a turn to the chat. |
| [app](#chatlas.Chat.app) | Enter a web-based chat app to interact with the LLM. |
| [chat](#chatlas.Chat.chat) | Generate a response from the chat. |
| [chat_async](#chatlas.Chat.chat_async) | Generate a response from the chat asynchronously. |
| [chat_structured](#chatlas.Chat.chat_structured) | Extract structured data. |
| [chat_structured_async](#chatlas.Chat.chat_structured_async) | Extract structured data from the given input asynchronously. |
| [cleanup_mcp_tools](#chatlas.Chat.cleanup_mcp_tools) | Remove tools registered from MCP servers, and disconnect from the servers. |
| [close](#chatlas.Chat.close) | Release resources held by this chat’s provider (e.g., HTTP connection |
| [close_async](#chatlas.Chat.close_async) | Asynchronous variant of `close()`. |
| [console](#chatlas.Chat.console) | Enter a chat console to interact with the LLM. |
| [export](#chatlas.Chat.export) | Export the chat history to a file. |
| [export_eval](#chatlas.Chat.export_eval) | Creates an Inspect AI eval dataset sample from the current chat. |
| [extract_data](#chatlas.Chat.extract_data) | Deprecated: use `.chat_structured()` instead. |
| [extract_data_async](#chatlas.Chat.extract_data_async) | Deprecated: use `.chat_structured_async()` instead. |
| [get_cost](#chatlas.Chat.get_cost) | Estimate the cost of the chat. |
| [get_last_round](#chatlas.Chat.get_last_round) | Get the last [`Round`](https://posit-dev.github.io/chatlas/reference/Round.html#chatlas.Round) of conversation. |
| [get_last_turn](#chatlas.Chat.get_last_turn) | Get the last turn in the chat with a specific role. |
| [get_max_context_length](#chatlas.Chat.get_max_context_length) | The maximum context length (in tokens) for the chat’s current model, |
| [get_model_object](#chatlas.Chat.get_model_object) | Get the chat’s [`Model`](https://posit-dev.github.io/chatlas/reference/types.Model.html#chatlas.types.Model). |
| [get_rounds](#chatlas.Chat.get_rounds) | Get the conversation grouped into logical [`Round`](https://posit-dev.github.io/chatlas/reference/Round.html#chatlas.Round)s. |
| [get_tokens](#chatlas.Chat.get_tokens) | Get the tokens for each turn in the chat. |
| [get_tools](#chatlas.Chat.get_tools) | Get the list of registered tools. |
| [get_turns](#chatlas.Chat.get_turns) | Get all the turns (i.e., message contents) in the chat. |
| [list_models](#chatlas.Chat.list_models) | List all models available for the provider. |
| [on_request_end](#chatlas.Chat.on_request_end) | Register a callback that fires after each model request. |
| [on_request_start](#chatlas.Chat.on_request_start) | Register a callback that fires before each model request. |
| [on_tool_request](#chatlas.Chat.on_tool_request) | Register a callback for a tool request event. |
| [on_tool_result](#chatlas.Chat.on_tool_result) | Register a callback for a tool result event. |
| [register_mcp_tools](#chatlas.Chat.register_mcp_tools) | Register tools from an MCP server. |
| [register_mcp_tools_async](#chatlas.Chat.register_mcp_tools_async) | Register tools from an MCP server (async). |
| [register_mcp_tools_http_stream_async](#chatlas.Chat.register_mcp_tools_http_stream_async) | Register tools from an MCP server using streamable HTTP transport. |
| [register_mcp_tools_stdio_async](#chatlas.Chat.register_mcp_tools_stdio_async) | Register tools from a MCP server using stdio (standard input/output) transport. |
| [register_tool](#chatlas.Chat.register_tool) | Register a tool (function) with the chat. |
| [set_echo_options](#chatlas.Chat.set_echo_options) | Set echo styling options for the chat. |
| [set_model_params](#chatlas.Chat.set_model_params) | Set common model parameters for the chat. |
| [set_tools](#chatlas.Chat.set_tools) | Set the tools for the chat. |
| [set_turns](#chatlas.Chat.set_turns) | Set the turns of the chat. |
| [stream](#chatlas.Chat.stream) | Generate a response from the chat in a streaming fashion. |
| [stream_async](#chatlas.Chat.stream_async) | Generate a response from the chat in a streaming fashion asynchronously. |
| [to_solver](#chatlas.Chat.to_solver) | Create an InspectAI solver from this chat. |
| [token_count](#chatlas.Chat.token_count) | Get an estimated token count for the given input. |
| [token_count_async](#chatlas.Chat.token_count_async) | Get an estimated token count for the given input asynchronously. |
| [unregister_mcp_tools](#chatlas.Chat.unregister_mcp_tools) | Remove tools registered from MCP servers, and disconnect from the servers. |
| [unregister_mcp_tools_async](#chatlas.Chat.unregister_mcp_tools_async) | Remove tools registered from MCP servers, and disconnect from the servers |

### add_turn

``` python
Chat.add_turn(turn)
```

Add a turn to the chat.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| turn | [Turn](https://posit-dev.github.io/chatlas/reference/Turn.html#chatlas.Turn) | The turn to add. Turns with the role “system” are not allowed. | *required* |

### app

``` python
Chat.app(
    stream=True,
    port=0,
    host='127.0.0.1',
    launch_browser=True,
    bookmark_store='url',
    bg_thread=None,
    echo=None,
    content='all',
    history=None,
    kwargs=None,
)
```

Enter a web-based chat app to interact with the LLM.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| stream | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether to stream the response (i.e., have the response appear in chunks). | `True` |
| port | [int](https://docs.python.org/3/builtins/functions.html#int) | The port to run the app on (the default is 0, which will choose a random port). | `0` |
| host | [str](https://docs.python.org/3/builtins/stdtypes.html#str) | The host to run the app on (the default is “127.0.0.1”). | `'127.0.0.1'` |
| launch_browser | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether to launch a browser window. | `True` |
| bookmark_store | [Literal](https://docs.python.org/3/library/typing.html#typing.Literal)\['url', 'server', 'disable'\] | One of the following (default is “url”): - `"url"`: Store bookmarks in the URL (default). - `"server"`: Store bookmarks on the server (requires a server-side storage backend). - `"disable"`: Disable bookmarking. | `'url'` |
| bg_thread | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[bool](https://docs.python.org/3/builtins/functions.html#bool)\] | Whether to run the app in a background thread. If `None`, the app will run in a background thread if the current environment is a notebook. | `None` |
| echo | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[`EchoOptions`\] | One of the following (defaults to `"none"` when `stream=True` and `"text"` when `stream=False`): - `"text"`: Echo just the text content of the response. - `"output"`: Echo text and tool call content. - `"all"`: Echo both the assistant and user turn. - `"none"`: Do not echo any content. | `None` |
| content | [Literal](https://docs.python.org/3/library/typing.html#typing.Literal)\['text', 'all'\] | Whether to display text content or all content (i.e., tool calls). | `'all'` |
| history | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[bool](https://docs.python.org/3/builtins/functions.html#bool)\] | Whether to enable shinychat’s conversation-history feature (a drawer for browsing and resuming past conversations, persisted to disk). Defaults to `None`, which enables it only when the chat has no turns yet. shinychat can’t fold turns the chat already had before the app started (e.g., from earlier `.chat()` calls) into that persisted history, so they’d inform the model but never appear in the UI. When the chat already has turns, the default instead disables history for the session and replays those turns into the UI as soon as the app starts. Pass `True` or `False` explicitly to override this – e.g. `True` to keep the history drawer even though earlier turns won’t be shown. | `None` |
| kwargs | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[SubmitInputArgsT](https://posit-dev.github.io/chatlas/reference/types.SubmitInputArgsT.html#chatlas.types.SubmitInputArgsT)\] | Additional keyword arguments to pass to the method used for requesting the response. | `None` |

### chat

``` python
Chat.chat(*args, echo='output', stream=True, kwargs=None)
```

Generate a response from the chat.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| args | `ContentInput` | The user input(s) to generate a response from. Each may be a string, a `Content` object, or any object implementing `.to_content()` (e.g. `FileMetadata` from `chat.files.get()`). | `()` |
| echo | `EchoOptions` | One of the following (default is “output”): - `"text"`: Echo just the text content of the response. - `"output"`: Echo text and tool call content. - `"all"`: Echo both the assistant and user turn. - `"none"`: Do not echo any content. | `'output'` |
| stream | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether to stream the response (i.e., have the response appear in chunks). | `True` |
| kwargs | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[SubmitInputArgsT](https://posit-dev.github.io/chatlas/reference/types.SubmitInputArgsT.html#chatlas.types.SubmitInputArgsT)\] | Additional keyword arguments to pass to the method used for requesting the response. | `None` |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | [ChatResponse](https://posit-dev.github.io/chatlas/reference/types.ChatResponse.html#chatlas.types.ChatResponse) | A (consumed) response from the chat. Apply `str()` to this object to get the text content of the response. |

### chat_async

``` python
Chat.chat_async(*args, echo='output', stream=True, kwargs=None)
```

Generate a response from the chat asynchronously.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| args | `ContentInput` | The user input(s) to generate a response from. Each may be a string, a `Content` object, or any object implementing `.to_content()` (e.g. `FileMetadata` from `chat.files.get()`). | `()` |
| echo | `EchoOptions` | One of the following (default is “output”): - `"text"`: Echo just the text content of the response. - `"output"`: Echo text and tool call content. - `"all"`: Echo both the assistant and user turn. - `"none"`: Do not echo any content. | `'output'` |
| stream | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether to stream the response (i.e., have the response appear in chunks). | `True` |
| kwargs | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[SubmitInputArgsT](https://posit-dev.github.io/chatlas/reference/types.SubmitInputArgsT.html#chatlas.types.SubmitInputArgsT)\] | Additional keyword arguments to pass to the method used for requesting the response. | `None` |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | [ChatResponseAsync](https://posit-dev.github.io/chatlas/reference/types.ChatResponseAsync.html#chatlas.types.ChatResponseAsync) | A (consumed) response from the chat. Apply `str()` to this object to get the text content of the response. |

### chat_structured

``` python
Chat.chat_structured(
    *args,
    data_model,
    echo='none',
    stream=False,
    include_tools=True,
    kwargs=None,
)
```

Extract structured data.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| args | `ContentInput` | The input to send to the chatbot. This is typically the text you want to extract data from, but it can be omitted if the data is obvious from the existing conversation. | `()` |
| data_model | [type](https://docs.python.org/3/builtins/functions.html#type)\[`BaseModelT`\] | A Pydantic model describing the structure of the data to extract. | *required* |
| echo | `EchoOptions` | One of the following (default is “none”): - `"text"`: Echo just the text content of the response. - `"output"`: Echo text and tool call content. - `"all"`: Echo both the assistant and user turn. - `"none"`: Do not echo any content. | `'none'` |
| stream | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether to stream the response (i.e., have the response appear in chunks). | `False` |
| include_tools | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether the model can call the chat’s registered tools. Set to `False` if the provider doesn’t support tools with structured output. | `True` |
| kwargs | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[SubmitInputArgsT](https://posit-dev.github.io/chatlas/reference/types.SubmitInputArgsT.html#chatlas.types.SubmitInputArgsT)\] | Additional keyword arguments to pass to the method used for requesting the response. | `None` |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | `BaseModelT` | An instance of the provided `data_model` containing the extracted data. |

### chat_structured_async

``` python
Chat.chat_structured_async(
    *args,
    data_model,
    echo='none',
    stream=False,
    include_tools=True,
    kwargs=None,
)
```

Extract structured data from the given input asynchronously.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| args | `ContentInput` | The input to send to the chatbot. This is typically the text you want to extract data from, but it can be omitted if the data is obvious from the existing conversation. | `()` |
| data_model | [type](https://docs.python.org/3/builtins/functions.html#type)\[`BaseModelT`\] | A Pydantic model describing the structure of the data to extract. | *required* |
| echo | `EchoOptions` | One of the following (default is “none”): - `"text"`: Echo just the text content of the response. - `"output"`: Echo text and tool call content. - `"all"`: Echo both the assistant and user turn. - `"none"`: Do not echo any content. | `'none'` |
| stream | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether to stream the response (i.e., have the response appear in chunks). Defaults to `True` if `echo` is not “none”. | `False` |
| include_tools | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether the model can call the chat’s registered tools. Set to `False` if the provider doesn’t support tools with structured output. | `True` |
| kwargs | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[SubmitInputArgsT](https://posit-dev.github.io/chatlas/reference/types.SubmitInputArgsT.html#chatlas.types.SubmitInputArgsT)\] | Additional keyword arguments to pass to the method used for requesting the response. | `None` |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | `BaseModelT` | An instance of the provided `data_model` containing the extracted data. |

### cleanup_mcp_tools

``` python
Chat.cleanup_mcp_tools(names=None)
```

Remove tools registered from MCP servers, and disconnect from the servers.

> **WARNING:**
>
> Deprecated: use `.unregister_mcp_tools_async()` (or, from synchronous code, `.unregister_mcp_tools()`) instead.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| names | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[Sequence](https://docs.python.org/3/library/typing.html#typing.Sequence)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\]\] | The `name`(s) of the MCP servers to remove. By default, all of them. | `None` |

### close

``` python
Chat.close()
```

Release resources held by this chat’s provider (e.g., HTTP connection pools, database sessions), and close any MCP servers.

This is useful in long-lived applications (e.g., Shiny, FastAPI) that create a `Chat` per session and need to release resources when the session ends.

Safe to call multiple times. Providers only close resources they created themselves; clients or connections supplied by the caller are left open.

#### Examples

In a Shiny app, close the chat when the session ends:

``` python
from chatlas import ChatSnowflake

chat = ChatSnowflake(model="llama3.1-70b")
session.on_ended(chat.close)
```

### close_async

``` python
Chat.close_async()
```

Asynchronous variant of `close()`.

Like `close()`, this releases the provider’s resources and closes any MCP servers.

### console

``` python
Chat.console(echo='output', stream=True, kwargs=None)
```

Enter a chat console to interact with the LLM.

To quit, input ‘exit’ or press Ctrl+C.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| echo | `EchoOptions` | One of the following (default is “output”): - `"text"`: Echo just the text content of the response. - `"output"`: Echo text and tool call content. - `"all"`: Echo both the assistant and user turn. - `"none"`: Do not echo any content. | `'output'` |
| stream | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether to stream the response (i.e., have the response appear in chunks). | `True` |
| kwargs | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[SubmitInputArgsT](https://posit-dev.github.io/chatlas/reference/types.SubmitInputArgsT.html#chatlas.types.SubmitInputArgsT)\] | Additional keyword arguments to pass to the method used for requesting the response | `None` |

#### Returns

| Name | Type | Description |
|------|------|-------------|
|      | None |             |

### export

``` python
Chat.export(
    filename,
    *,
    turns=None,
    title=None,
    content='text',
    include_system_prompt=True,
    overwrite=False,
)
```

Export the chat history to a file.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| filename | [str](https://docs.python.org/3/builtins/stdtypes.html#str) \| [Path](https://docs.python.org/3/library/pathlib.html#pathlib.Path) | The filename to export the chat to. Currently this must be a `.md` or `.html` file. | *required* |
| turns | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[Sequence](https://docs.python.org/3/library/typing.html#typing.Sequence)\[[Turn](https://posit-dev.github.io/chatlas/reference/Turn.html#chatlas.Turn)\]\] | The `.get_turns()` to export. If not provided, the chat’s current turns will be used. | `None` |
| title | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | A title to place at the top of the exported file. | `None` |
| overwrite | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether to overwrite the file if it already exists. | `False` |
| content | [Literal](https://docs.python.org/3/library/typing.html#typing.Literal)\['text', 'all'\] | Whether to include text content, all content (i.e., tool calls), or no content. | `'text'` |
| include_system_prompt | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether to include the system prompt in a | `True` |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | [Path](https://docs.python.org/3/library/pathlib.html#pathlib.Path) | The path to the exported file. |

### export_eval

``` python
Chat.export_eval(
    filename,
    *,
    target=None,
    include_system_prompt=True,
    turns=None,
    overwrite='append',
    **kwargs,
)
```

Creates an Inspect AI eval dataset sample from the current chat.

Creates an Inspect AI eval [Sample](https://inspect.aisi.org.uk/reference/inspect_ai.dataset.html#sample) from the current chat and appends it to a JSONL file. In Inspect, a eval dataset is a collection of Samples, where each Sample represents a single `input` (i.e., user prompt) and the expected `target` (i.e., the target answer and/or grading guidance for it). Note that each `input` of a particular sample can contain a series of messages (from both the user and assistant).

#### Note

Each call to this method appends a single Sample as a new line in the specified JSONL file. If the file does not exist, it will be created.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| filename | [str](https://docs.python.org/3/builtins/stdtypes.html#str) \| [Path](https://docs.python.org/3/library/pathlib.html#pathlib.Path) | The filename to export the chat to. Currently this must be a `.jsonl` file. | *required* |
| target | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | The target output for the eval sample. By default, this is taken to be the content of the last assistant turn. | `None` |
| include_system_prompt | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether to include the system prompt (if any) as the first turn in the eval sample. | `True` |
| turns | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[list](https://docs.python.org/3/builtins/stdtypes.html#list)\[[Turn](https://posit-dev.github.io/chatlas/reference/Turn.html#chatlas.Turn)\]\] | The input turns for the eval sample. By default, this is taken to be all turns except the last (assistant) turn. Note that system prompts are not allowed here, but controlled separately via the `include_system_prompt` parameter. | `None` |
| overwrite | [Literal](https://docs.python.org/3/library/typing.html#typing.Literal)\['append', True, False\] | Behavior when the file already exists: - `"append"` (default): Append to the existing file. - `True`: Overwrite the existing file. - `False`: Raise an error if the file already exists. | `'append'` |
| kwargs | [Any](https://docs.python.org/3/library/typing.html#typing.Any) | Additional keyword arguments to pass to the `Sample()` constructor. This is primarily useful for setting an ID or metadata on the sample. | `{}` |

#### Examples

Step 1: export the chat to an eval JSONL file

``` python
from chatlas import ChatOpenAI

chat = ChatOpenAI(system_prompt="You are a helpful assistant.")
chat.chat("Hello, how are you?")

chat.export_eval("my_eval_1.jsonl")
```

Step 2: load the eval JSONL file into an Inspect AI eval task

``` python
from chatlas import ChatOpenAI
from inspect_ai import Task, task
from inspect_ai.dataset import json_dataset
from inspect_ai.scorer import model_graded_qa

# No need to load in system prompt -- it's included in the eval JSONL file by default
chat = ChatOpenAI()


@task
def my_eval():
    return Task(
        dataset=json_dataset("my_eval.jsonl"),
        solver=chat.to_solver(),
        scorer=model_graded_qa(model="openai/gpt-4o-mini"),
    )
```

### extract_data

``` python
Chat.extract_data(*args, data_model, echo='none', stream=False)
```

Deprecated: use `.chat_structured()` instead.

### extract_data_async

``` python
Chat.extract_data_async(
    *args,
    data_model,
    echo='none',
    stream=False,
    kwargs=None,
)
```

Deprecated: use `.chat_structured_async()` instead.

### get_cost

``` python
Chat.get_cost(include='all', token_price=None)
```

Estimate the cost of the chat.

#### Note

This is a rough estimate, treat it as such. Providers may change their pricing frequently and without notice.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| include | [Literal](https://docs.python.org/3/library/typing.html#typing.Literal)\['all', 'last'\] | One of the following (default is “all”): - `"all"`: Return the total cost of all turns in the chat. - `"last"`: Return the cost of the last turn in the chat. | `'all'` |
| token_price | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[tuple](https://docs.python.org/3/builtins/stdtypes.html#tuple)\[[float](https://docs.python.org/3/builtins/functions.html#float), [float](https://docs.python.org/3/builtins/functions.html#float), [float](https://docs.python.org/3/builtins/functions.html#float)\]\] | Custom prices in USD per million tokens, given as `(input, output, cache_read)`. Cache writes use the input price. | `None` |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | [float](https://docs.python.org/3/builtins/functions.html#float) | The cost of the chat, in USD. |

### get_last_round

``` python
Chat.get_last_round(include_system_prompt=True)
```

Get the last [`Round`](https://posit-dev.github.io/chatlas/reference/Round.html#chatlas.Round) of conversation.

Note that, by default, system prompt turns are included: this is equivalent to the last item of `.get_rounds(include_system_prompt=True)`.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| include_system_prompt | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether to fold a preceding system turn into the round’s `input`. See `.get_rounds()`. | `True` |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | [Round](https://posit-dev.github.io/chatlas/reference/Round.html#chatlas.Round) \| None | The last round, or `None` if no rounds have occurred. |

### get_last_turn

``` python
Chat.get_last_turn(role='assistant')
```

Get the last turn in the chat with a specific role.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| role | [Literal](https://docs.python.org/3/library/typing.html#typing.Literal)\['assistant', 'user', 'system'\] | The role of the turn to return. | `'assistant'` |

### get_max_context_length

``` python
Chat.get_max_context_length()
```

The maximum context length (in tokens) for the chat’s current model, as reported by the provider.

Compare it against `.token_count(include="complete")` to see how much of a model’s context window a conversation has used. Local servers like Ollama may run a model with a smaller context window than this maximum, depending on their configuration.

The first call lists the provider’s models, which costs a request to its model listing endpoint; the result is cached for the life of this `Chat`. Switching `.model` doesn’t require a new request, since the cached listing already covers every model the provider offers.

#### Returns

| Name | Type | Description |
|----|----|----|
|  | [int](https://docs.python.org/3/builtins/functions.html#int) \| None | The maximum context length in tokens, or `None` if the provider doesn’t support `.list_models()`, or doesn’t report a maximum context length for the current model. |

#### Examples

``` python
from chatlas import ChatAnthropic

chat = ChatAnthropic()
chat.chat("What is 1 + 1?")
used = chat.token_count(include="complete")
print(f"{used} / {chat.get_max_context_length()}")
```

### get_model_object

``` python
Chat.get_model_object()
```

Get the chat’s [`Model`](https://posit-dev.github.io/chatlas/reference/types.Model.html#chatlas.types.Model).

This is for expert use: most of the time, [`model`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.model), [`set_model_params`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.set_model_params), and `kwargs_chat` are all you need. The returned object is a copy, so changing it doesn’t affect the chat; use those instead.

### get_rounds

``` python
Chat.get_rounds(include_system_prompt=False)
```

Get the conversation grouped into logical [`Round`](https://posit-dev.github.io/chatlas/reference/Round.html#chatlas.Round)s.

Each `Round` pairs a user turn with the assistant and tool-result turns it produced, including any tool-calling loop. This is a read-only view derived from `.get_turns()`: it doesn’t change how turns are stored or submitted to the provider.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| include_system_prompt | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether to include system turns in the rounds. When `False` (the default), all system turns are dropped. When `True`, each system turn is folded into the `input` of the round it precedes. | `False` |

### get_tokens

``` python
Chat.get_tokens()
```

Get the tokens for each turn in the chat.

#### Returns

| Name | Type | Description |
|----|----|----|
|  | [list](https://docs.python.org/3/builtins/stdtypes.html#list)\[`TokensDict`\] | A list of dictionaries with the token counts for each (non-system) turn |

#### Raises

| Name | Type | Description |
|----|----|----|
|  | [ValueError](https://docs.python.org/3/builtins/exceptions.html#ValueError) | If an assistant turn doesn’t contain token counts. This may happen if the chat history is manually set (i.e., `.set_turns()`). In this case, you can inspect the “raw” token values via the `.get_turns()` method (each turn has a `.tokens` attribute). |

### get_tools

``` python
Chat.get_tools()
```

Get the list of registered tools.

#### Returns

| Name | Type | Description |
|----|----|----|
|  | [list](https://docs.python.org/3/builtins/stdtypes.html#list)\[[Tool](https://posit-dev.github.io/chatlas/reference/Tool.html#chatlas.Tool) \| `ToolBuiltIn`\] | A list of `Tool` or `ToolBuiltIn` instances that are currently registered with the chat. |

### get_turns

``` python
Chat.get_turns(include_system_prompt=False, tool_result_role='user')
```

Get all the turns (i.e., message contents) in the chat.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| include_system_prompt | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether to include the system prompt in the turns. | `False` |
| tool_result_role | [Literal](https://docs.python.org/3/library/typing.html#typing.Literal)\['assistant', 'user'\] | The role to assign to turns containing tool results. By default, tool results are assigned a role of “user” since they represent information provided to the assistant. If set to “assistant” tool result content (plus the surrounding assistant turn contents) is collected into a single assistant turn. This is convenient for display purposes and more generally if you want the tool calling loop to be contained in a single turn. | `'user'` |

### list_models

``` python
Chat.list_models()
```

List all models available for the provider.

This method returns detailed information about all models supported by the provider, including model IDs, pricing information, creation dates, and other metadata. This is useful for discovering available models and their characteristics without needing to consult provider documentation.

#### Examples

Get all available models:

``` python
from chatlas import ChatOpenAI

chat = ChatOpenAI()
models = chat.list_models()
print(f"Found {len(models)} models")
print(f"First model: {models[0]['id']}")
```

View models in a table format:

``` python
import pandas as pd
from chatlas import ChatAnthropic

chat = ChatAnthropic()
df = pd.DataFrame(chat.list_models())
print(df[["id", "input", "output"]].head())  # Show pricing info
```

Find models by criteria:

``` python
from chatlas import ChatGoogle

chat = ChatGoogle()
models = chat.list_models()

# Find cheapest input model
cheapest = min(models, key=lambda m: m.get("input", float("inf")))
print(f"Cheapest model: {cheapest['id']}")
```

#### Returns

| Name | Type | Description |
|----|----|----|
|  | [list](https://docs.python.org/3/builtins/stdtypes.html#list)\[`ModelInfo`\] | A list of ModelInfo dictionaries containing model information. Each dictionary contains: - `id` (str): The model identifier to use with the Chat constructor - `name` (str, optional): Human-readable model name - `input` (float, optional): Cost per input token in USD per million tokens - `output` (float, optional): Cost per output token in USD per million tokens - `cached_input` (float, optional): Cost per cached input token in USD per million tokens - `created_at` (date, optional): Date the model was created - `owned_by` (str, optional): Organization that owns the model - `provider` (str, optional): Model provider name - `size` (int, optional): Model size in bytes - `max_context_length` (int, optional): The model’s maximum context length in tokens, as reported by the provider - `url` (str, optional): URL with more information about the model The list is typically sorted by creation date (most recent first). |

#### Note

Not all providers support this method. Some providers may raise NotImplementedError with information about where to find model listings online.

### on_request_end

``` python
Chat.on_request_end(callback)
```

Register a callback that fires after each model request.

It fires before any tool calls in the response run. Use it to track latency or cost per request, or to observe tool requests before they run.

If the request is cancelled, `turn.is_partial` is `True` and it has no token counts or cost. If the request errors, the callback doesn’t fire.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| callback | [Callable](https://docs.python.org/3/library/typing.html#typing.Callable)\[\[[AssistantTurn](https://posit-dev.github.io/chatlas/reference/AssistantTurn.html#chatlas.AssistantTurn)\[`CompletionT`\]\], None \| [Awaitable](https://docs.python.org/3/library/typing.html#typing.Awaitable)\[None\]\] | A function called with a single argument, the assistant turn just returned by the model. It may be async when used with `.chat_async()` or `.stream_async()`. | *required* |

#### Returns

| Name | Type                                                      | Description |
|------|-----------------------------------------------------------|-------------|
|      | A callable that can be used to remove the callback later. |             |

### on_request_start

``` python
Chat.on_request_start(callback)
```

Register a callback that fires before each model request.

This includes each round of the tool-calling loop. Use it to inspect the outgoing request, or to compact the conversation with `.set_turns()`.

`turns` includes the pending turn about to be sent, which is added back automatically. So compact with `chat.set_turns(compact(chat.get_turns()))` rather than passing `turns` to `.set_turns()`, which would duplicate the pending turn. When the pending turn holds tool results, keep the assistant turn that requested them, or the provider will reject the request.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| callback | [Callable](https://docs.python.org/3/library/typing.html#typing.Callable)\[\[[list](https://docs.python.org/3/builtins/stdtypes.html#list)\[[Turn](https://posit-dev.github.io/chatlas/reference/Turn.html#chatlas.Turn)\]\], None \| [Awaitable](https://docs.python.org/3/library/typing.html#typing.Awaitable)\[None\]\] | A function called with a single argument, the list of turns about to be sent. It may be async when used with `.chat_async()` or `.stream_async()`. | *required* |

#### Returns

| Name | Type                                                      | Description |
|------|-----------------------------------------------------------|-------------|
|      | A callable that can be used to remove the callback later. |             |

### on_tool_request

``` python
Chat.on_tool_request(callback)
```

Register a callback for a tool request event.

A tool request event occurs when the assistant requests a tool to be called on its behalf. Before invoking the tool, `on_tool_request` handlers are called with the relevant `ContentToolRequest` object. This is useful if you want to handle tool requests in a custom way, such as requiring logging them or requiring user approval before invoking the tool

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| callback | [Callable](https://docs.python.org/3/library/typing.html#typing.Callable)\[\[[ContentToolRequest](https://posit-dev.github.io/chatlas/reference/types.ContentToolRequest.html#chatlas.types.ContentToolRequest)\], None\] | A function to be called when a tool request event occurs. This function must have a single argument, which will be the tool request (i.e., a `ContentToolRequest` object). | *required* |

#### Returns

| Name | Type                                                      | Description |
|------|-----------------------------------------------------------|-------------|
|      | A callable that can be used to remove the callback later. |             |

### on_tool_result

``` python
Chat.on_tool_result(callback)
```

Register a callback for a tool result event.

A tool result event occurs when a tool has been invoked and the result is ready to be provided to the assistant. After the tool has been invoked, `on_tool_result` handlers are called with the relevant `ContentToolResult` object. This is useful if you want to handle tool results in a custom way such as logging them.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| callback | [Callable](https://docs.python.org/3/library/typing.html#typing.Callable)\[\[[ContentToolResult](https://posit-dev.github.io/chatlas/reference/types.ContentToolResult.html#chatlas.types.ContentToolResult)\], None\] | A function to be called when a tool result event occurs. This function must have a single argument, which will be the tool result (i.e., a `ContentToolResult` object). | *required* |

#### Returns

| Name | Type                                                      | Description |
|------|-----------------------------------------------------------|-------------|
|      | A callable that can be used to remove the callback later. |             |

### register_mcp_tools

``` python
Chat.register_mcp_tools(
    url=None,
    command=None,
    args=None,
    env=None,
    cwd=None,
    headers=None,
    http_client=None,
    config=None,
    servers=None,
    name=None,
    include_tools=(),
    exclude_tools=(),
    namespace=None,
)
```

Register tools from an MCP server.

Connects to a server already running at a `url`, or launches one with a `command`. A launched server runs until you call `.close()` (or exit the chat’s `with` block).

In async code (e.g., a Shiny app), use `.register_mcp_tools_async()`.

#### Pre-requisites

> **NOTE:**
>
> Requires the `mcp` package to be installed. Install it with:
>
> ``` bash
> pip install 'chatlas[mcp]'
> ```

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| url | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | URL of a running MCP server (e.g., `http://localhost:8000/mcp`). Provide one of `url`, `command`, or `config`. | `None` |
| command | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | System command that starts a local (stdio) MCP server (e.g., `python`). Provide one of `url`, `command`, or `config`. | `None` |
| args | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[list](https://docs.python.org/3/builtins/stdtypes.html#list)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\]\] | Arguments to pass to `command` (e.g., `["my_mcp_server.py"]`). | `None` |
| env | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[dict](https://docs.python.org/3/builtins/stdtypes.html#dict)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [str](https://docs.python.org/3/builtins/stdtypes.html#str)\]\] | Environment variables for `command` (e.g., `{"API_KEY": key}`). Your own environment variables aren’t passed along automatically. | `None` |
| cwd | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str) \| [Path](https://docs.python.org/3/library/pathlib.html#pathlib.Path)\] | Directory to run `command` in. Defaults to the current one. | `None` |
| headers | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[dict](https://docs.python.org/3/builtins/stdtypes.html#dict)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [str](https://docs.python.org/3/builtins/stdtypes.html#str)\]\] | HTTP headers to send to `url` (e.g., `{"Authorization": f"Bearer {token}"}`). | `None` |
| http_client | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[Callable](https://docs.python.org/3/library/typing.html#typing.Callable)\[\[\], `httpx2`.`AsyncClient`\]\] | A function that returns a new `httpx2.AsyncClient` for connecting to `url`, for anything `headers` can’t do (e.g., OAuth or a proxy). Set a generous read timeout, since tools can be slow to respond. | `None` |
| config | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str) \| [Path](https://docs.python.org/3/library/pathlib.html#pathlib.Path)\] | Path to a JSON file of MCP servers, in the `mcpServers` format used by Claude, Cursor, etc. Use `${VAR}` in the file to refer to an environment variable. | `None` |
| servers | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str) \| [Sequence](https://docs.python.org/3/library/typing.html#typing.Sequence)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\]\] | Names of the servers in `config` to use. By default, all of them. Select just one to use `include_tools`, `exclude_tools`, or `namespace`. | `None` |
| name | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | A unique name for this MCP server, for use with `.unregister_mcp_tools()`. Defaults to the name the server reports. Not for use with `config`, where servers already have names. | `None` |
| include_tools | [Sequence](https://docs.python.org/3/library/typing.html#typing.Sequence)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | Names of the tools to register. By default, all are registered. | `()` |
| exclude_tools | [Sequence](https://docs.python.org/3/library/typing.html#typing.Sequence)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | Names of tools not to register. Mutually exclusive with `include_tools`. | `()` |
| namespace | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | A prefix for tool names (i.e., `namespace_tool_name`), to avoid collisions with other tools. The LLM sees it, so make it meaningful. | `None` |

#### Returns

| Name | Type | Description |
|------|------|-------------|
|      | None |             |

#### See Also

- `.register_mcp_tools_async()` : Register tools from an MCP server from async code.
- `.unregister_mcp_tools()` : Remove registered MCP tools, and close any connections to their servers.

#### Examples

Assuming you have a Python script `my_mcp_server.py` that implements an MCP server like so:

``` python
from mcp.server.mcpserver import MCPServer

app = MCPServer("my_server")


@app.tool(description="Add two numbers.")
def add(x: int, y: int) -> int:
    return x + y


app.run(transport="stdio")
```

You can register its tools with the chat as follows:

``` python
from chatlas import ChatOpenAI

with ChatOpenAI() as chat:
    chat.register_mcp_tools(command="python", args=["my_mcp_server.py"])
    chat.chat("What is 2 + 3?")
```

Or, if the server is already running over HTTP (e.g., with `app.run(transport="streamable-http")`):

``` python
chat.register_mcp_tools(url="http://localhost:8000/mcp")
```

Or, if you have a JSON file of MCP servers:

``` python
chat.register_mcp_tools(config="mcp.json")
```

### register_mcp_tools_async

``` python
Chat.register_mcp_tools_async(
    url=None,
    command=None,
    args=None,
    env=None,
    cwd=None,
    headers=None,
    http_client=None,
    config=None,
    servers=None,
    name=None,
    include_tools=(),
    exclude_tools=(),
    namespace=None,
)
```

Register tools from an MCP server (async).

The async counterpart of `.register_mcp_tools()`, for async code (e.g., a Shiny app). It takes the same parameters.

#### See Also

- `.register_mcp_tools()` : The same, for synchronous code, with a description of each parameter.
- `.unregister_mcp_tools_async()` : Remove registered MCP tools, and close any connections to their servers.

#### Examples

Launch a stdio MCP server (here, the [MCP Fetch server](https://github.com/modelcontextprotocol/servers/tree/main/src/fetch)) and use its tools:

``` python
import asyncio
from chatlas import ChatOpenAI


async def main():
    async with ChatOpenAI() as chat:
        await chat.register_mcp_tools_async(
            command="uvx",
            args=["mcp-server-fetch"],
        )
        await chat.chat_async(
            "Summarize the content at https://www.python.org"
        )


asyncio.run(main())
```

Or connect to an MCP server that’s already running over HTTP:

``` python
await chat.register_mcp_tools_async(url="http://localhost:8000/mcp")
```

### register_mcp_tools_http_stream_async

``` python
Chat.register_mcp_tools_http_stream_async(
    url,
    include_tools=(),
    exclude_tools=(),
    name=None,
    namespace=None,
    transport_kwargs=None,
)
```

Register tools from an MCP server using streamable HTTP transport.

> **WARNING:**
>
> Deprecated: use `.register_mcp_tools_async()` (or, from synchronous code, `.register_mcp_tools()`) instead.

Connects to an MCP server (that communicates over a streamable HTTP transport) and registers the available tools. This is useful for utilizing tools provided by an MCP server running on a remote server (or locally) over HTTP.

#### Pre-requisites

> **NOTE:**
>
> Requires the `mcp` package to be installed. Install it with:
>
> ``` bash
> pip install 'chatlas[mcp]'
> ```

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| url | [str](https://docs.python.org/3/builtins/stdtypes.html#str) | URL endpoint where the Streamable HTTP server is mounted (e.g., `http://localhost:8000/mcp`) | *required* |
| name | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | A unique name for the MCP server session. If not provided, the name is derived from the MCP server information. This name is primarily useful for cleanup purposes (i.e., to close a particular MCP session). | `None` |
| include_tools | [Sequence](https://docs.python.org/3/library/typing.html#typing.Sequence)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | List of tool names to include. By default, all available tools are included. | `()` |
| exclude_tools | [Sequence](https://docs.python.org/3/library/typing.html#typing.Sequence)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | List of tool names to exclude. This parameter and `include_tools` are mutually exclusive. | `()` |
| namespace | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | A namespace to prepend to tool names (i.e., `namespace_tool_name`) from this MCP server. This is primarily useful to avoid name collisions with other tools already registered with the chat. This namespace applies when tools are advertised to the LLM, so try to use a meaningful name that describes the server and/or the tools it provides. For example, if you have a server that provides tools for mathematical operations, you might use `math` as the namespace. | `None` |
| transport_kwargs | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[dict](https://docs.python.org/3/builtins/stdtypes.html#dict)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Any](https://docs.python.org/3/library/typing.html#typing.Any)\]\] | Additional keyword arguments for the transport layer (i.e., `mcp.client.streamable_http.streamable_http_client`). | `None` |

#### Returns

| Name | Type | Description |
|------|------|-------------|
|      | None |             |

#### See Also

- `.unregister_mcp_tools_async()` : Remove registered MCP tools.
- `.register_mcp_tools_stdio_async()` : Register tools from an MCP server using stdio transport.

#### Note

Unlike the `.register_mcp_tools_stdio_async()` method, this method does not launch an MCP server. Instead, it assumes an HTTP server is already running at the specified URL. This is useful for connecting to an existing MCP server that is already running and serving tools.

#### Examples

Assuming you have a Python script `my_mcp_server.py` that implements an MCP server like so:

``` python
from mcp.server.mcpserver import MCPServer

app = MCPServer("my_server")

@app.tool(description="Add two numbers.")
def add(x: int, y: int) -> int:
    return x + y

app.run(transport="streamable-http")
```

You can launch this server like so:

``` bash
python my_mcp_server.py
```

Then, you can register this server with the chat as follows:

``` python
await chat.register_mcp_tools_http_stream_async(
    url="http://localhost:8080/mcp"
)
```

### register_mcp_tools_stdio_async

``` python
Chat.register_mcp_tools_stdio_async(
    command,
    args,
    name=None,
    include_tools=(),
    exclude_tools=(),
    namespace=None,
    transport_kwargs=None,
)
```

Register tools from a MCP server using stdio (standard input/output) transport.

> **WARNING:**
>
> Deprecated: use `.register_mcp_tools_async()` (or, from synchronous code, `.register_mcp_tools()`) instead.

Useful for launching an MCP server and registering its tools with the chat – all from the same Python process.

In more detail, this method:

1.  Executes the given `command` with the provided `args`.
    - This should start an MCP server that communicates via stdio.
2.  Establishes a client connection to the MCP server using the `mcp` package.
3.  Registers the available tools from the MCP server with the chat.
4.  Returns a cleanup callback to close the MCP session and remove the tools.

#### Pre-requisites

> **NOTE:**
>
> Requires the `mcp` package to be installed. Install it with:
>
> ``` bash
> pip install 'chatlas[mcp]'
> ```

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| command | [str](https://docs.python.org/3/builtins/stdtypes.html#str) | System command to execute to start the MCP server (e.g., `python`). | *required* |
| args | [list](https://docs.python.org/3/builtins/stdtypes.html#list)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | Arguments to pass to the system command (e.g., `["-m", "my_mcp_server"]`). | *required* |
| name | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | A unique name for the MCP server session. If not provided, the name is derived from the MCP server information. This name is primarily useful for cleanup purposes (i.e., to close a particular MCP session). | `None` |
| include_tools | [Sequence](https://docs.python.org/3/library/typing.html#typing.Sequence)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | List of tool names to include. By default, all available tools are included. | `()` |
| exclude_tools | [Sequence](https://docs.python.org/3/library/typing.html#typing.Sequence)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | List of tool names to exclude. This parameter and `include_tools` are mutually exclusive. | `()` |
| namespace | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | A namespace to prepend to tool names (i.e., `namespace_tool_name`) from this MCP server. This is primarily useful to avoid name collisions with other tools already registered with the chat. This namespace applies when tools are advertised to the LLM, so try to use a meaningful name that describes the server and/or the tools it provides. For example, if you have a server that provides tools for mathematical operations, you might use `math` as the namespace. | `None` |
| transport_kwargs | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[dict](https://docs.python.org/3/builtins/stdtypes.html#dict)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Any](https://docs.python.org/3/library/typing.html#typing.Any)\]\] | Additional keyword arguments for the stdio server’s parameters (i.e., `mcp.StdioServerParameters`, e.g. `env` or `cwd`). | `None` |

#### Returns

| Name | Type | Description |
|------|------|-------------|
|      | None |             |

#### See Also

- `.unregister_mcp_tools_async()` : Remove registered MCP tools.
- `.register_mcp_tools_http_stream_async()` : Register tools from an MCP server using streamable HTTP transport.

#### Examples

Assuming you have a Python script `my_mcp_server.py` that implements an MCP server like so

``` python
from mcp.server.mcpserver import MCPServer

app = MCPServer("my_server")

@app.tool(description="Add two numbers.")
def add(y: int, z: int) -> int:
    return y - z

app.run(transport="stdio")
```

You can register this server with the chat as follows:

``` python
from chatlas import ChatOpenAI

chat = ChatOpenAI()

await chat.register_mcp_tools_stdio_async(
    command="python",
    args=["-m", "my_mcp_server"],
)
```

### register_tool

``` python
Chat.register_tool(
    func,
    *,
    force=False,
    name=None,
    model=None,
    annotations=None,
)
```

Register a tool (function) with the chat.

The function will always be invoked in the current Python process.

#### Examples

If your tool has straightforward input parameters, you can just register the function directly (type hints and a docstring explaning both what the function does and what the parameters are for is strongly recommended):

``` python
from chatlas import ChatOpenAI


def add(a: int, b: int) -> int:
    '''
    Add two numbers together.

####     Parameters {.doc-section .doc-section-----parameters}

    a : int
        The first number to add.
    b : int
        The second number to add.
    '''
    return a + b


chat = ChatOpenAI()
chat.register_tool(add)
chat.chat("What is 2 + 2?")
```

If your tool has more complex input parameters, you can provide a Pydantic model that corresponds to the input parameters for the function, This way, you can have fields that hold other model(s) (for more complex input parameters), and also more directly document the input parameters:

``` python
from chatlas import ChatOpenAI
from pydantic import BaseModel, Field


class AddParams(BaseModel):
    '''Add two numbers together.'''

    a: int = Field(description="The first number to add.")

    b: int = Field(description="The second number to add.")


def add(a: int, b: int) -> int:
    return a + b


chat = ChatOpenAI()
chat.register_tool(add, model=AddParams)
chat.chat("What is 2 + 2?")
```

## Parameters

func The function to be invoked when the tool is called. A generator function may yield more than once to report progress: each result is surfaced for display as it arrives, and they are combined into the single result the model receives. force If `True`, overwrite any existing tool with the same name. If `False` (the default), raise an error if a tool with the same name already exists. name The name of the tool. If not provided, the name will be inferred from the `func`’s name (or the `model`’s name, if provided). model A Pydantic model that describes the input parameters for the function. If not provided, the model will be inferred from the function’s type hints. The primary reason why you might want to provide a model in Note that the name and docstring of the model takes precedence over the name and docstring of the function. annotations Additional properties that describe the tool and its behavior.

## Raises

ValueError If a tool with the same name already exists and `force` is `False`, or if `func` is a built-in tool (e.g. `tool_web_search()`) that this chat’s provider can’t run.

### set_echo_options

``` python
Chat.set_echo_options(
    rich_markdown=None,
    rich_console=None,
    css_styles=None,
    tool_result_max_lines=MISSING,
    tool_result_max_height=MISSING,
    thinking_max_lines=MISSING,
    web_activity_max_sources=MISSING,
    image_max_lines=MISSING,
)
```

Set echo styling options for the chat.

Note that each call replaces *all* of the options: anything not passed reverts to its default rather than keeping a previously set value.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| rich_markdown | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[dict](https://docs.python.org/3/builtins/stdtypes.html#dict)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Any](https://docs.python.org/3/library/typing.html#typing.Any)\]\] | A dictionary of options to pass to `rich.markdown.Markdown()`. This is only relevant when outputting to the console. | `None` |
| rich_console | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[dict](https://docs.python.org/3/builtins/stdtypes.html#dict)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Any](https://docs.python.org/3/library/typing.html#typing.Any)\]\] | A dictionary of options to pass to `rich.console.Console()`. This is only relevant when outputting to the console. | `None` |
| css_styles | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[dict](https://docs.python.org/3/builtins/stdtypes.html#dict)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [str](https://docs.python.org/3/builtins/stdtypes.html#str)\]\] | A dictionary of CSS styles to apply to `IPython.display.Markdown()`. This is only relevant when outputing to the browser. | `None` |
| tool_result_max_lines | [int](https://docs.python.org/3/builtins/functions.html#int) \| None \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | Truncate an echoed tool result to this many lines, noting how many were dropped. The full value remains available on the turn. Pass `None` to echo it in full. This is only relevant when outputting to the console. | `MISSING` |
| tool_result_max_height | [str](https://docs.python.org/3/builtins/stdtypes.html#str) \| None \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | A CSS length (e.g. `"400px"`) bounding the height of an echoed tool result, which scrolls internally beyond it. Pass `None` to let it grow. This is only relevant when outputting to the browser. | `MISSING` |
| thinking_max_lines | [int](https://docs.python.org/3/builtins/functions.html#int) \| None \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | Cap echoed reasoning at this many lines, keeping the most recent and noting how many earlier ones were dropped. Pass `None` to echo it in full. This is only relevant when outputting to the console; in the browser, reasoning collapses on its own once it’s complete. | `MISSING` |
| web_activity_max_sources | [int](https://docs.python.org/3/builtins/functions.html#int) \| None \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | Cap the source list of an echoed web-activity panel at this many entries, noting how many were dropped. Pass `None` to echo them all. This is only relevant when outputting to the console; in the browser the panel is collapsed and scrolls internally, so every source is listed. | `MISSING` |
| image_max_lines | [int](https://docs.python.org/3/builtins/functions.html#int) \| None \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | Cap a console image thumbnail at this many rows. Pass `None` to remove the height cap. This is only relevant when outputting to the console; browser output uses the original image. | `MISSING` |

### set_model_params

``` python
Chat.set_model_params(
    temperature=MISSING,
    top_p=MISSING,
    top_k=MISSING,
    frequency_penalty=MISSING,
    presence_penalty=MISSING,
    seed=MISSING,
    max_tokens=MISSING,
    log_probs=MISSING,
    stop_sequences=MISSING,
)
```

Set common model parameters for the chat.

A unified interface for setting common model parameters across different providers. This method is useful for setting parameters that are commonly supported by most providers, such as temperature, top_p, etc.

By default, if the parameter is not set (i.e., set to `MISSING`), the provider’s default value is used. If you want to reset a parameter to its default value, set it to `None`.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| temperature | [float](https://docs.python.org/3/builtins/functions.html#float) \| None \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | Temperature of the sampling distribution. | `MISSING` |
| top_p | [float](https://docs.python.org/3/builtins/functions.html#float) \| None \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | The cumulative probability for token selection. | `MISSING` |
| top_k | [int](https://docs.python.org/3/builtins/functions.html#int) \| None \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | The number of highest probability vocabulary tokens to keep. | `MISSING` |
| frequency_penalty | [float](https://docs.python.org/3/builtins/functions.html#float) \| None \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | Frequency penalty for generated tokens. | `MISSING` |
| presence_penalty | [float](https://docs.python.org/3/builtins/functions.html#float) \| None \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | Presence penalty for generated tokens. | `MISSING` |
| seed | [int](https://docs.python.org/3/builtins/functions.html#int) \| None \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | Seed for random number generator. | `MISSING` |
| max_tokens | [int](https://docs.python.org/3/builtins/functions.html#int) \| None \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | Maximum number of tokens to generate. | `MISSING` |
| log_probs | [bool](https://docs.python.org/3/builtins/functions.html#bool) \| None \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | Include the log probabilities in the output? | `MISSING` |
| stop_sequences | [list](https://docs.python.org/3/builtins/stdtypes.html#list)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] \| None \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | A character vector of tokens to stop generation on. | `MISSING` |

### set_tools

``` python
Chat.set_tools(tools)
```

Set the tools for the chat.

This replaces any previously registered tools with the provided list of tools. This is for advanced usage – typically, you would use `.register_tool()` to register individual tools as needed.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| tools | [list](https://docs.python.org/3/builtins/stdtypes.html#list)\[[Callable](https://docs.python.org/3/library/typing.html#typing.Callable)\[…, [Any](https://docs.python.org/3/library/typing.html#typing.Any)\] \| [Callable](https://docs.python.org/3/library/typing.html#typing.Callable)\[…, [Awaitable](https://docs.python.org/3/library/typing.html#typing.Awaitable)\[[Any](https://docs.python.org/3/library/typing.html#typing.Any)\]\] \| [Tool](https://posit-dev.github.io/chatlas/reference/Tool.html#chatlas.Tool) \| `ToolBuiltIn`\] | A list of `Tool` instances to set as the chat’s tools. | *required* |

### set_turns

``` python
Chat.set_turns(turns)
```

Set the turns of the chat.

Replaces the current chat history state (i.e., turns) with the provided turns. This can be useful for: \* Clearing (or trimming) the chat history (i.e., `.set_turns([])`). \* Restoring context from a previous chat.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| turns | [Sequence](https://docs.python.org/3/library/typing.html#typing.Sequence)\[[Turn](https://posit-dev.github.io/chatlas/reference/Turn.html#chatlas.Turn)\] | The turns to set. Turns with the role “system” are not allowed. | *required* |

### stream

``` python
Chat.stream(
    *args,
    content='text',
    echo='none',
    data_model=None,
    kwargs=None,
    controller=None,
)
```

Generate a response from the chat in a streaming fashion.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| args | `ContentInput` | The user input(s) to generate a response from. Each may be a string, a `Content` object, or any object implementing `.to_content()` (e.g. `FileMetadata` from `chat.files.get()`). | `()` |
| content | [Literal](https://docs.python.org/3/library/typing.html#typing.Literal)\['text', 'all'\] | Whether to yield just text content or include rich content objects (e.g., tool calls) when relevant. | `'text'` |
| echo | `EchoOptions` | One of the following (default is “none”): - `"text"`: Echo just the text content of the response. - `"output"`: Echo text and tool call content. - `"all"`: Echo both the assistant and user turn. - `"none"`: Do not echo any content. | `'none'` |
| data_model | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[type](https://docs.python.org/3/builtins/functions.html#type)\[[BaseModel](https://docs.pydantic.dev/latest/api/pydantic/base_model/#pydantic.BaseModel)\]\] | A Pydantic model describing the structure of the data to extract. When provided, the response will be constrained to match this structure. The streamed chunks will be JSON text that, when concatenated, forms a valid JSON object matching the model. After consuming the stream, use `data_model.model_validate_json("".join(chunks))` to parse the result. | `None` |
| kwargs | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[SubmitInputArgsT](https://posit-dev.github.io/chatlas/reference/types.SubmitInputArgsT.html#chatlas.types.SubmitInputArgsT)\] | Additional keyword arguments to pass to the method used for requesting the response. | `None` |
| controller | `StreamController` \| None | A `StreamController` for cooperative stream cancellation. When provided, calling `controller.cancel()` stops the stream after the current chunk and preserves the partial response in conversation history. This is useful for building UIs (e.g., a “stop generating” button) where you want to interrupt a response without losing what’s been generated so far. The same controller can be reused across multiple streams by calling `controller.reset()` before starting a new stream. | `None` |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | [Generator](https://docs.python.org/3/library/typing.html#typing.Generator) | An (unconsumed) response from the chat. Iterate over this object to consume the response. |

#### Examples

``` python
from chatlas import ChatOpenAI
from pydantic import BaseModel


class Person(BaseModel):
    name: str
    age: int


chat = ChatOpenAI()
chunks = list(chat.stream("John is 25 years old", data_model=Person))
person = Person.model_validate_json("".join(chunks))
```

### stream_async

``` python
Chat.stream_async(
    *args,
    content='text',
    echo='none',
    data_model=None,
    kwargs=None,
    controller=None,
)
```

Generate a response from the chat in a streaming fashion asynchronously.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| args | `ContentInput` | The user input(s) to generate a response from. Each may be a string, a `Content` object, or any object implementing `.to_content()` (e.g. `FileMetadata` from `chat.files.get()`). | `()` |
| content | [Literal](https://docs.python.org/3/library/typing.html#typing.Literal)\['text', 'all'\] | Whether to yield just text content or include rich content objects (e.g., tool calls) when relevant. | `'text'` |
| echo | `EchoOptions` | One of the following (default is “none”): - `"text"`: Echo just the text content of the response. - `"output"`: Echo text and tool call content. - `"all"`: Echo both the assistant and user turn. - `"none"`: Do not echo any content. | `'none'` |
| data_model | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[type](https://docs.python.org/3/builtins/functions.html#type)\[[BaseModel](https://docs.pydantic.dev/latest/api/pydantic/base_model/#pydantic.BaseModel)\]\] | A Pydantic model describing the structure of the data to extract. When provided, the response will be constrained to match this structure. The streamed chunks will be JSON text that, when concatenated, forms a valid JSON object matching the model. After consuming the stream, use `data_model.model_validate_json("".join(chunks))` to parse the result. | `None` |
| kwargs | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[SubmitInputArgsT](https://posit-dev.github.io/chatlas/reference/types.SubmitInputArgsT.html#chatlas.types.SubmitInputArgsT)\] | Additional keyword arguments to pass to the method used for requesting the response. | `None` |
| controller | `StreamController` \| None | A `StreamController` for cooperative stream cancellation. When provided, calling `controller.cancel()` stops the stream after the current chunk and preserves the partial response in conversation history. This is useful for building UIs (e.g., a “stop generating” button) where you want to interrupt a response without losing what’s been generated so far. The same controller can be reused across multiple streams by calling `controller.reset()` before starting a new stream. | `None` |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | [AsyncGenerator](https://docs.python.org/3/library/typing.html#typing.AsyncGenerator) | An (unconsumed) response from the chat. Iterate over this object to consume the response. |

#### Examples

``` python
from chatlas import ChatOpenAI
from pydantic import BaseModel


class Person(BaseModel):
    name: str
    age: int


chat = ChatOpenAI()
chunks = [
    chunk
    async for chunk in await chat.stream_async(
        "John is 25 years old", data_model=Person
    )
]
person = Person.model_validate_json("".join(chunks))
```

### to_solver

``` python
Chat.to_solver(
    include_system_prompt=False,
    include_turns=False,
    data_model=None,
)
```

Create an InspectAI solver from this chat.

Translates this Chat instance into an InspectAI solver function that can be used with InspectAI’s evaluation framework. This solver will capture (and translate) important state from the chat, including the model, system prompt, previous turns, registered tools, model parameters, etc.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| data_model | [type](https://docs.python.org/3/builtins/functions.html#type)\[[BaseModel](https://docs.pydantic.dev/latest/api/pydantic/base_model/#pydantic.BaseModel)\] \| None | A Pydantic model describing the structure of the data to extract. When provided, the solver will use `.chat_structured()` instead of `.chat()` to generate responses, and the output completion will be JSON serialized from the model instance. | `None` |
| include_system_prompt | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether to include the system prompt in the solver’s starting messages. | `False` |
| include_turns | [bool](https://docs.python.org/3/builtins/functions.html#bool) | Whether to include the chat’s existing turns in the solver’s starting messages. | `False` |

#### Note

Both `include_system_prompt` and `include_turns` default to `False` since `.export_eval()` captures this information already. Therefore, including them here would lead to duplication of context in the evaluation. However, in some cases you may want to include them, for example if you are manually constructing an evaluation dataset that does not include this information. Or, if you want to always have the same starting context regardless of the evaluation dataset.

#### Returns

| Name | Type | Description |
|----|----|----|
|  | An \[InspectAI solver\](https://inspect.ai-safety-institute.org.uk/solvers.html) |  |
|  | function that can be used with InspectAI's evaluation framework. |  |

#### Examples

First, put this code in a python script, perhaps named `eval_chat.py`

``` python
from chatlas import ChatOpenAI
from inspect_ai import Task, task
from inspect_ai.dataset import csv_dataset
from inspect_ai.scorer import model_graded_qa

chat = ChatOpenAI(system_prompt="You are a helpful assistant.")

@task
def my_eval(grader_model: str = "openai/gpt-4o"):
    return Task(
        dataset=csv_dataset("my_eval_dataset.csv"),
        solver=chat.to_solver(),
        scorer=model_graded_qa(model=grader_model)
    )
```

Then run the evaluation with InspectAI’s CLI:

``` bash
inspect eval eval_chat.py -T --grader-model openai/gpt-4o
```

#### Note

Learn more about this method and InspectAI’s evaluation framework in the [Chatlas documentation](https://posit-dev.github.io/chatlas/misc/evals.html).

### token_count

``` python
Chat.token_count(*args, include='new', data_model=None)
```

Get an estimated token count for the given input.

Estimate the token size of input content. This can help determine whether input(s) and/or conversation history (i.e., `.get_turns()`) should be reduced in size before sending it to the model.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| args | `ContentInput` | The input to get a token count for. | `()` |
| include | [Literal](https://docs.python.org/3/library/typing.html#typing.Literal)\['new', 'complete'\] | What to include in the count. `"new"` (default) counts only the content in `args` plus any registered tools. `"complete"` estimates the total input tokens for the next request, adding the system prompt and conversation history (`.get_turns()`). Exactly what each mode counts is provider-dependent; see the Note below. | `'new'` |
| data_model | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[type](https://docs.python.org/3/builtins/functions.html#type)\[[BaseModel](https://docs.pydantic.dev/latest/api/pydantic/base_model/#pydantic.BaseModel)\]\] | If the input is meant for data extraction (i.e., `.chat_structured()`), then this should be the Pydantic model that describes the structure of the data to extract. | `None` |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | [int](https://docs.python.org/3/builtins/functions.html#int) | The token count for the input. |

#### Note

The token count is an estimate, and what it accounts for depends on the provider:

- `ChatOpenAI()` (Responses API) and `ChatAnthropic()` use the provider’s token-counting endpoint and account for registered tools (and, with `include="complete"`, the system prompt and conversation history).
- `ChatGoogle()` uses Google’s token-counting endpoint but counts only the message contents: it does not account for registered tools or the system prompt (a limitation of the `google-genai` SDK’s `count_tokens` on the Gemini Developer API). With `include="complete"` the count reflects conversation history but not the system prompt.
- `ChatOpenAICompletions()` and other OpenAI-compatible providers fall back to a local `tiktoken` estimate that does not account for tools.

#### Examples

``` python
from chatlas import ChatAnthropic

chat = ChatAnthropic()
# Estimate the token count before sending the input
print(chat.token_count("What is 2 + 2?"))

# Once input is sent, you can get the actual input and output
# token counts from the chat object
chat.chat("What is 2 + 2?", echo="none")
print(chat.token_usage())
```

### token_count_async

``` python
Chat.token_count_async(*args, include='new', data_model=None)
```

Get an estimated token count for the given input asynchronously.

Estimate the token size of input content. This can help determine whether input(s) and/or conversation history (i.e., `.get_turns()`) should be reduced in size before sending it to the model.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| args | `ContentInput` | The input to get a token count for. | `()` |
| include | [Literal](https://docs.python.org/3/library/typing.html#typing.Literal)\['new', 'complete'\] | What to include in the count. `"new"` (default) counts only the content in `args` plus any registered tools. `"complete"` estimates the total input tokens for the next request, adding the system prompt and conversation history (`.get_turns()`). Exactly what each mode counts is provider-dependent; see the Note below. | `'new'` |
| data_model | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[type](https://docs.python.org/3/builtins/functions.html#type)\[[BaseModel](https://docs.pydantic.dev/latest/api/pydantic/base_model/#pydantic.BaseModel)\]\] | If this input is meant for data extraction (i.e., `.chat_structured_async()`), then this should be the Pydantic model that describes the structure of the data to extract. | `None` |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | [int](https://docs.python.org/3/builtins/functions.html#int) | The token count for the input. |

#### Note

The token count is an estimate, and what it accounts for depends on the provider:

- `ChatOpenAI()` (Responses API) and `ChatAnthropic()` use the provider’s token-counting endpoint and account for registered tools (and, with `include="complete"`, the system prompt and conversation history).
- `ChatGoogle()` uses Google’s token-counting endpoint but counts only the message contents: it does not account for registered tools or the system prompt (a limitation of the `google-genai` SDK’s `count_tokens` on the Gemini Developer API). With `include="complete"` the count reflects conversation history but not the system prompt.
- `ChatOpenAICompletions()` and other OpenAI-compatible providers fall back to a local `tiktoken` estimate that does not account for tools.

### unregister_mcp_tools

``` python
Chat.unregister_mcp_tools(names=None)
```

Remove tools registered from MCP servers, and disconnect from the servers.

The chat itself stays usable. When you’re done with it altogether, use `.close()` instead.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| names | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str) \| [Sequence](https://docs.python.org/3/library/typing.html#typing.Sequence)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\]\] | The `name`(s) of the MCP servers to remove. By default, all of them. | `None` |

#### Examples

``` python
chat.register_mcp_tools(url="http://localhost:8000/mcp", name="my_server")
chat.unregister_mcp_tools("my_server")
```

#### See Also

- `.unregister_mcp_tools_async()` : The same, for async code.

### unregister_mcp_tools_async

``` python
Chat.unregister_mcp_tools_async(names=None)
```

Remove tools registered from MCP servers, and disconnect from the servers (async).

The async counterpart of `.unregister_mcp_tools()`, for async code (e.g., a Shiny app).

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| names | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str) \| [Sequence](https://docs.python.org/3/library/typing.html#typing.Sequence)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\]\] | The `name`(s) of the MCP servers to remove. By default, all of them. | `None` |
