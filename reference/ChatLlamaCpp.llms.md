# ChatLlamaCpp

``` python
ChatLlamaCpp(
    model=None,
    *,
    system_prompt=None,
    base_url=None,
    api_key=None,
    seed=MISSING,
    kwargs=None,
)
```

Chat with a local llama.cpp server.

[llama.cpp](https://github.com/ggml-org/llama.cpp) is a highly optimized C/C++ library for running GGUF models locally. Start the server with a model file, then connect with `ChatLlamaCpp()`:

``` bash
llama-server -m /path/to/model.gguf --alias my-model
```

The server names the model after its file path unless you set `--alias`.

## Prerequisites

> **NOTE:**
>
> `ChatLlamaCpp` requires [llama.cpp](https://github.com/ggml-org/llama.cpp) to be installed, with its server running and a model loaded.

## Examples

``` python
from chatlas import ChatLlamaCpp

chat = ChatLlamaCpp()
chat.chat("Tell me three jokes about statisticians")
```

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| model | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str) \| [Model](https://posit-dev.github.io/chatlas/reference/types.Model.html#chatlas.types.Model)\] | The model to use for the chat. If `None` (the default), uses the first model the server lists, which is the loaded model unless you’ve set the server up to serve several. Use `.list_models()` to see all options. | `None` |
| system_prompt | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | A system prompt to set the behavior of the assistant. | `None` |
| base_url | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | The base URL to the endpoint; the default is the `LLAMACPP_BASE_URL` environment variable if set, and `"http://localhost:8080"` otherwise. | `None` |
| api_key | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str) \| [Callable](https://docs.python.org/3/library/typing.html#typing.Callable)\[\[\], [str](https://docs.python.org/3/builtins/stdtypes.html#str)\]\] | llama.cpp doesn’t require credentials for local usage, so you generally don’t need to supply this. If you’re accessing a llama.cpp instance hosted behind a reverse proxy or secured endpoint that enforces bearer-token authentication, set the `LLAMACPP_API_KEY` environment variable or provide a value here. Can also be a function that returns the key, which is called before each request (useful for tokens that expire). | `None` |
| seed | [int](https://docs.python.org/3/builtins/functions.html#int) \| None \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | Optional integer seed that helps to make output more reproducible. | `MISSING` |
| kwargs | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\['ChatClientArgs'\] | Additional arguments to pass to the `openai.OpenAI()` client constructor. | `None` |

## Note

This function is a lightweight wrapper around [`ChatOpenAICompletions`](https://posit-dev.github.io/chatlas/reference/ChatOpenAICompletions.html#chatlas.ChatOpenAICompletions) with the defaults tweaked for llama.cpp.

## Limitations

Tool calling support depends on the model.
