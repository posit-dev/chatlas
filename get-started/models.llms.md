# Model choice

Below is a table of model providers that come pre-packaged with chatlas.

> **NOTE:**
>
> Each model provider has its own set of pre-requisites. For example, OpenAI requires an API key, while Ollama requires you to install the Ollama CLI and download models. To see the pre-requisites for a given provider, visit the relevant usage page in the table below.

| Name | Usage | Enterprise? |
|----|----|----|
| Anthropic (Claude) | [`ChatAnthropic()`](../reference/ChatAnthropic.llms.md) |  |
| AWS Bedrock | [`ChatBedrock()`](../reference/ChatBedrock.llms.md), [`ChatBedrockAnthropic()`](../reference/ChatBedrockAnthropic.llms.md) | ✅ |
| OpenAI | [`ChatOpenAI()`](../reference/ChatOpenAI.llms.md) |  |
| Azure OpenAI | [`ChatAzureOpenAI()`](../reference/ChatAzureOpenAI.llms.md) | ✅ |
| Google (Gemini) | [`ChatGoogle()`](../reference/ChatGoogle.llms.md) |  |
| Google (Vertex) | [`ChatVertex()`](../reference/ChatVertex.llms.md) | ✅ |
| Ollama (local models) | [`ChatOllama()`](../reference/ChatOllama.llms.md) |  |
| LM Studio (local models) | [`ChatLMStudio()`](../reference/ChatLMStudio.llms.md) |  |
| llama.cpp (local models) | [`ChatLlamaCpp()`](../reference/ChatLlamaCpp.llms.md) |  |
| Open Router | [`ChatOpenRouter()`](../reference/ChatOpenRouter.llms.md) |  |
| DeepSeek | [`ChatDeepSeek()`](../reference/ChatDeepSeek.llms.md) |  |
| Hugging Face | [`ChatHuggingFace()`](../reference/ChatHuggingFace.llms.md) |  |
| Databricks | [`ChatDatabricks()`](../reference/ChatDatabricks.llms.md) | ✅ |
| Snowflake Cortex | [`ChatSnowflake()`](../reference/ChatSnowflake.llms.md) | ✅ |
| Mistral | [`ChatMistral()`](../reference/ChatMistral.llms.md) | ✅ |
| Groq | [`ChatGroq()`](../reference/ChatGroq.llms.md) |  |
| perplexity.ai | [`ChatPerplexity()`](../reference/ChatPerplexity.llms.md) |  |
| Cloudflare | [`ChatCloudflare()`](../reference/ChatCloudflare.llms.md) |  |
| Portkey | [`ChatPortkey()`](../reference/ChatPortkey.llms.md) | ✅ |
| Posit AI | [`ChatPosit()`](../reference/ChatPosit.llms.md) | ✅ |

> **TIP:**
>
> To use chatlas with a provider not listed in the table above, you have two options:
>
> 1.  If the model provider is “OpenAI compatible” (i.e., it supports the `/v1/chat/completions` endpoint), use [`ChatOpenAICompletions()`](../reference/ChatOpenAICompletions.llms.md) with the appropriate `base_url` and `api_key`. This is the right choice for backends like vLLM, LiteLLM, and any other OpenAI-compatible inference engine. Note that `ChatOpenAI()` uses OpenAI’s [Responses API](https://platform.openai.com/docs/api-reference/responses), so only use it with backends that support `/responses` (some gateways, such as LiteLLM, do, though some only for certain upstream providers). For Bedrock, use [`ChatBedrock()`](../reference/ChatBedrock.llms.md).
> 2.  If you’re motivated, implement a new provider by subclassing [`Provider`](https://github.com/posit-dev/chatlas/blob/main/chatlas/_provider.py) and implementing the required methods.

> **WARNING:**
>
> Some providers may have a limited amount of support for things like tool calling, structured data extraction, images, etc. In this case, the provider’s reference page should include a known limitations section describing the limitations.

### Model choice

In addition to choosing a model provider, you also need to choose a specific model from that provider. This is important because different models have different capabilities and performance characteristics. For example, some models are faster and cheaper, while others are more accurate and capable of handling more complex tasks.

If you’re using `chatlas` inside your organisation, you’ll be limited to what your org allows, which is likely to be one provided by a big cloud provider (e.g. `ChatAzureOpenAI()` or `ChatBedrock()`). If you’re using `chatlas` for your own personal exploration, you have a lot more freedom so we have a few recommendations to help you get started:

- `ChatOpenAI()` or `ChatAnthropic()` are both good places to start. `ChatOpenAI()` defaults to **GPT-5.6-terra**, but you can use `model = "gpt-5.6-luna"` for a cheaper lower-quality model, or `model = "gpt-5.6-sol"` (optionally combined with a higher [reasoning](../get-started/reasoning.llms.md) effort) for more complex tasks. `ChatAnthropic()` is similarly good; it defaults to **Claude Sonnet 5**, which we have found to be particularly good at writing code and is a solid choice for everyday use. If you need a more capable model, step up to `model = "claude-opus-5"`, or `model = "claude-fable-5"` for the most demanding tasks.

- `ChatGoogle()` is a strong model with generous free tier (with the downside that [your data is used](https://ai.google.dev/gemini-api/terms#unpaid-services) to improve the model), making it a great place to start if you don’t want to spend any money.

- `ChatOllama()`, which uses [Ollama](https://ollama.com), allows you to run models on your own computer. The biggest models you can run locally aren’t as good as the state of the art hosted models, but they also don’t share your data and and are effectively free.

### Model type hints

Some providers like `ChatOpenAI()` and `ChatAnthropic()` provide type hints for the `model` parameter. This makes it quick and easy to find the right model id – just enter `model=""` and you’ll get a list of available models to choose from (assuming your IDE supports type hints).

[![Screenshot of model autocompletion](../images/model-type-hints.png)](../images/model-type-hints.png "Screenshot of model autocompletion")

Screenshot of model autocompletion

> **TIP:**
>
> If the provider doesn’t provide these type hints, try using the `.list_models()` method (mentioned below) to find available models.

### Model settings

`model` also accepts a [`Model`](../reference/types.Model.llms.md) object, which pairs the model’s name with its settings. This is handy for settings that have no argument of their own in the `Chat*()` function:

``` python
from chatlas import ChatAnthropic
from chatlas.types import Model

chat = ChatAnthropic(
    model=Model(name="claude-sonnet-5-5", params={"temperature": 0})
)
```

### Auto provider

[`ChatAuto()`](../reference/ChatAuto.llms.md) provides access to any provider/model combination through one simple string. This makes for a nice interactive/prototyping experience, where you can quickly switch between different models and providers, and leverage `chatlas`’ smart defaults:

``` python
from chatlas import ChatAuto

# Default provider (OpenAI) & model
chat = ChatAuto()
print(chat.provider.name)
print(chat.model)

# Different provider (Anthropic) & default model
chat = ChatAuto("anthropic")

# Choose specific provider/model (Claude Sonnet 4)
chat = ChatAuto("anthropic/claude-sonnet-4-0")
```

### Listing model info

Most providers support the `.list_models()` method, which returns detailed information about all available models, including model IDs, pricing, and metadata. This is particularly useful for:

- Discovering what models are available (ordered by most recent).
- Comparing model pricing and characteristics.
- Finding exactly the right model ID to pass to the `Chat` constructor.

``` python
from chatlas import ChatOpenAI
import pandas as pd

chat = ChatOpenAI()
models = chat.list_models()

pd.DataFrame(models)
```

                            id         owned_by  input  output  cached_input  created_at
    0               gpt-5-nano           system   0.05     0.4         0.005  2025-08-05
    1                    gpt-5           system   1.25    10.0         0.125  2025-08-05
    2    gpt-5-mini-2025-08-07           system   0.25     2.0         0.025  2025-08-05
    3               gpt-5-mini           system   0.25     2.0         0.025  2025-08-05
    4    gpt-5-nano-2025-08-07           system   0.05     0.4         0.005  2025-08-05
    ..                     ...              ...    ...     ...           ...         ...
    83       gpt-3.5-turbo-16k  openai-internal   3.00     4.0           NaN  2023-05-10
    84                   tts-1  openai-internal    NaN     NaN           NaN  2023-04-19
    85           gpt-3.5-turbo           openai   1.50     2.0           NaN  2023-02-28
    86               whisper-1  openai-internal    NaN     NaN           NaN  2023-02-27
    87  text-embedding-ada-002  openai-internal   0.10     0.0           NaN  2022-12-16

Different providers may include different metadata fields in the model information, but they all generally include the following key details:

- **`id`**: Model identifier to use with the `Chat` constructor
- **`input`/`output`/`cached_input`**: Token pricing in USD per million tokens. If a newly released model has no pricing yet, call `chatlas.update_model_prices()` to download the latest.
- **`max_context_length`**: The model’s maximum context length in tokens, when the provider reports one

For the `Chat` you’re currently using, [`.get_max_context_length()`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.get_max_context_length) looks up this value for the current model, so you can compare it against [`.token_count(include="complete")`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.token_count) to see how much of the context window a conversation has used:

``` python
from chatlas import ChatAnthropic

chat = ChatAnthropic()
chat.chat("What is 1 + 1?")
used = chat.token_count(include="complete")
print(f"{used} / {chat.get_max_context_length()}")
```
