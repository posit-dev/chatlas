# ChatOllama

``` python
ChatOllama(
    model=None,
    *,
    system_prompt=None,
    base_url=None,
    reasoning_effort=None,
    seed=MISSING,
    kwargs=None,
)
```

Chat with a local Ollama model.

[Ollama](https://ollama.com) makes it easy to run a wide-variety of open-source models locally, making it a great choice for privacy and security.

## Prerequisites

> **NOTE:**
>
> `ChatOllama` requires the [ollama](https://ollama.com/download) executable to be installed and running on your machine.

> **NOTE:**
>
> Once ollama is running locally, download a model from the command line (e.g. `ollama pull llama3.2`).

## Examples

``` python
from chatlas import ChatOllama

chat = ChatOllama(model="llama3.2")
chat.chat("What is the capital of France?")
```

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| model | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str) \| [Model](https://posit-dev.github.io/chatlas/reference/types.Model.html#chatlas.types.Model)\] | The model to use for the chat. If `None`, the returned chat can list the available models (with `.list_models()`), but sending a message raises an error that names them. | `None` |
| system_prompt | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | A system prompt to set the behavior of the assistant. | `None` |
| base_url | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\[[str](https://docs.python.org/3/builtins/stdtypes.html#str)\] | The base URL to the endpoint; the default is the `OLLAMA_BASE_URL` environment variable if set, and `"http://localhost:11434"` otherwise. Set this (or the environment variable) to use ollama running on another machine. | `None` |
| reasoning_effort | 'ReasoningEffort' | Enables extended “thinking” for models that support it (e.g. qwen3, gpt-oss). Which values are accepted is model-dependent – qwen3 only distinguishes `"none"` from any other value (thinking on), while gpt-oss accepts `"low"`, `"medium"`, or `"high"` but ignores `"none"`. See <https://docs.ollama.com/capabilities/thinking> for details. | `None` |
| seed | [int](https://docs.python.org/3/builtins/functions.html#int) \| None \| [MISSING_TYPE](https://posit-dev.github.io/chatlas/reference/types.MISSING_TYPE.html#chatlas.types.MISSING_TYPE) | Optional integer seed that helps to make output more reproducible. | `MISSING` |
| kwargs | [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)\['ChatClientArgs'\] | Additional arguments to pass to the `openai.OpenAI()` client constructor. | `None` |

## Note

This function is a lightweight wrapper around [`ChatOpenAICompletions`](https://posit-dev.github.io/chatlas/reference/ChatOpenAICompletions.html#chatlas.ChatOpenAICompletions) with the defaults tweaked for ollama.

## Context window

The size of the context window is a setting on the ollama server, not something `ChatOllama` can set per chat. To change it, start ollama with the `OLLAMA_CONTEXT_LENGTH` environment variable (e.g. `OLLAMA_CONTEXT_LENGTH=64000 ollama serve`), or [create a model](https://docs.ollama.com/modelfile) with a different `num_ctx`. Run `ollama ps` to see the size currently in use.

## Limitations

`ChatOllama` currently doesn’t work with streaming tools, and tool calling more generally doesn’t seem to work very well with currently available models.
