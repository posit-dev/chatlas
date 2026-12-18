# Monitor

Once a chatlas app reaches production, new questions start to matter: Why is it slow for some users? Which model calls or tool executions dominate latency? Where are errors coming from? What sort of prompts are users entering and [are they getting good responses](../misc/evals.llms.md)?

This is what [OpenTelemetry](https://opentelemetry.io/) (OTel) is designed for. OTel is a vendor-neutral, open standard for collecting telemetry data (traces, metrics, and logs) from an application. Because it’s a standard, you instrument your app once and can then view the resulting data in whatever observability backend you prefer — [Logfire](https://logfire.pydantic.dev/), [Datadog](https://www.datadoghq.com/), [Honeycomb](https://www.honeycomb.io/), [Jaeger](https://www.jaegertracing.io/), and many others all speak OTel. (We’ve been using Logfire internally at Posit while developing this integration.)

Chatlas is instrumented with OTel out of the box, so you don’t have to write any tracing code yourself — you just choose where to send the data.

## Framework-Level Tracing

### What is a trace?

Two concepts cover most of what you need to know:

- A **span** is a single timed unit of work — one model API call, one tool execution — with a name, a start/end time, and key/value **attributes** (token counts, model name, errors, and so on).
- A **trace** is a tree of spans showing the full path of one request through your app, with each span nested under the one that triggered it.

Chatlas emits spans that capture the structure of a multi-turn conversation, including tool execution. A single `chat()` that calls a tool produces a trace shaped like this:

    invoke_agent                      # wraps the full chat loop
    ├── chat gpt-4o                   # each model API call
    ├── execute_tool get_weather      # each tool invocation
    ├── chat gpt-4o                   # follow-up model call
    └── ...

These spans, along with [metrics](#metrics), are always emitted, but they go nowhere until you configure a backend to receive them. That’s because chatlas depends only on the lightweight `opentelemetry-api` package, which defines telemetry without recording it. To actually capture and export it, you install the OpenTelemetry **SDK** and point it at a destination — which is exactly what the next section does.

### Quick Start: Console Output

The simplest way to see chatlas telemetry is to print it to the console. Install the OTel SDK and its `opentelemetry-instrument` command via the `otel` extra:

``` bash
pip install "chatlas[otel]"
```

Then run your app (say, `app.py`) with `opentelemetry-instrument`, which configures the SDK before your code starts:

``` bash
opentelemetry-instrument \
  --traces_exporter console \
  --metrics_exporter console \
  --logs_exporter none \
  python app.py
```

That’s it — no setup code in your app. Chatlas will automatically emit spans for every `chat()`, `stream()`, and tool invocation, and metrics are printed periodically and at shutdown.

### A worked example

Here’s a small travel assistant with a `get_weather` tool. The tool opens its own span (`fetch_forecast`) to represent the work it does, and we instrument [`httpx`](https://github.com/encode/httpx) — the HTTP library the provider SDKs use — so the underlying API request shows up too. `opentelemetry-instrument` turns on any installed instrumentor, so that only takes an install:

``` bash
pip install opentelemetry-instrumentation-httpx
```

Save the code below as `app.py` and run it with the command above:

``` python
import time
from opentelemetry import trace
from chatlas import ChatOpenAI

tracer = trace.get_tracer("travel_assistant")

def get_weather(city: str) -> str:
    "Get the current weather forecast for a city."
    with tracer.start_as_current_span("fetch_forecast"):
        time.sleep(0.3)  # stand-in for a real forecast lookup
        return f"{city}: 14°C, light rain, breezy this weekend."

chat = ChatOpenAI(
    model="gpt-4o",
    system_prompt=(
        "You are a concise travel assistant. "
        "Always call get_weather before advising what to pack."
    ),
)
chat.register_tool(get_weather)
chat.chat("I'm headed to Tokyo this weekend — what should I pack?")
```

Sent to a backend with a timeline view, the resulting trace looks like this:

[![OpenTelemetry trace waterfall for a chatlas conversation with a tool call](../images/otel-trace.svg)](../images/otel-trace.svg "A trace waterfall showing the invoke_agent span over the full request, two chat gpt-4o spans for the model calls, an execute_tool get_weather span, and the nested POST and fetch_forecast spans underneath them.")

A trace waterfall showing the `invoke_agent` span over the full request, two `chat gpt-4o` spans for the model calls, an `execute_tool get_weather` span, and the nested `POST` and `fetch_forecast` spans underneath them.

Read top to bottom, this is the whole agent loop in one connected trace: the model decides to call the tool, the tool runs (with its own `fetch_forecast` work nested inside `execute_tool`), and a follow-up model call produces the answer. The two `POST` rows are the real HTTP requests, nested under their `chat` spans because chatlas keeps each span active while the provider call is in flight. Without the `httpx` instrumentor you’d still get the `invoke_agent`, `chat`, and `execute_tool` spans — just without the HTTP detail.

By default the trace captures this *structure* but not the *message text* — the prompts and responses are omitted unless you opt in (see [Content Capture](#content-capture)). Instrumenting `httpx` is the simplest way to add lower-level HTTP detail; [Lower-level instrumentation](#lower-level-instrumentation) covers the full range of options.

### Production: Logfire

For production observability, we recommend [Pydantic Logfire](https://logfire.pydantic.dev/), which provides a dashboard for exploring traces with minimal setup:

``` bash
pip install logfire
logfire auth
```

``` python
import logfire

logfire.configure()
```

This sets up both traces and metrics, so there’s nothing else to configure.

Other OpenTelemetry-compatible backends (Datadog, Honeycomb, Jaeger, etc.) work too — see [Environment-based configuration](#environment-based-configuration) below.

### Configuration Module Pattern

For apps (especially Shiny apps), extract OTel setup into a dedicated module that runs before any other imports:

``` python
# otel_config.py
import logfire
logfire.configure()
```

``` python
# app.py
import otel_config  # noqa: F401 — side-effect import
from chatlas import ChatOpenAI
# ...
```

### Environment-based configuration

`opentelemetry-instrument` can read its exporter settings from [standard environment variables](https://opentelemetry.io/docs/specs/otel/configuration/sdk-environment-variables/), so you can point chatlas’s telemetry at a backend without changing code — and without hard-coding the endpoint or its credentials in your app. For example, to send traces and metrics to an OTLP-compatible collector or backend:

``` bash
pip install "opentelemetry-distro[otlp]"

export OTEL_TRACES_EXPORTER=otlp
export OTEL_METRICS_EXPORTER=otlp
export OTEL_LOGS_EXPORTER=none
export OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf
export OTEL_EXPORTER_OTLP_ENDPOINT="http://localhost:4318"
export OTEL_SERVICE_NAME="my-chatlas-app"

opentelemetry-instrument python app.py
```

Replace the endpoint with your backend’s address, and set `OTEL_EXPORTER_OTLP_HEADERS` if it requires authentication. These variables only take effect when the app runs under `opentelemetry-instrument`; a plain `python app.py` ignores them.

The same app can then run locally and in production with only its environment changed. Most hosting platforms let you set these per deployment; on [Posit Connect](https://posit.co/products/enterprise/connect/), for instance, you set them as [content environment variables](https://docs.posit.co/connect/user/content-settings/#setting-env-vars).

Some platforms also emit their own OpenTelemetry data. Posit Connect (2026.02.0+) traces the *platform* — request latency, job queues, content execution and deployment — which administrators can export to the same backend. That’s separate from the spans your app emits (Connect doesn’t collect your application’s traces for you), but sending both to one tool puts your chatlas traces alongside the platform activity around them. See Connect’s [OpenTelemetry guide](https://docs.posit.co/connect/admin/opentelemetry/).

### What’s Captured

Chatlas follows the [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/), so attribute names (`gen_ai.*`) are consistent with other GenAI-instrumented libraries and are understood by OTel-aware backends out of the box. The lists below are representative rather than exhaustive — see the spec for the full set.

The **agent span** (`invoke_agent`) brackets the whole chat loop and records:

- Provider and requested model (`gen_ai.provider.name`, `gen_ai.request.model`)
- How the invocation went: end-to-end duration, inference call and tool call counts (`gen_ai.invoke_agent.duration`, `gen_ai.invoke_agent.inference_calls`, `gen_ai.invoke_agent.tool_calls`), and total token usage (`gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`)
- An error status and `error.type` if the invocation failed, was cancelled, or was interrupted

Each **chat span** (one per model API call) records:

- Provider and requested model (`gen_ai.provider.name`, `gen_ai.request.model`)
- Server address and port (`server.address`, `server.port`)
- Request parameters that were actually sent (`gen_ai.request.max_tokens`, `gen_ai.request.temperature`, `gen_ai.request.reasoning.level`, etc.), plus `gen_ai.request.stream` for streamed requests and `gen_ai.output.type` when structured output is requested
- Token usage (`gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`), including cache-read and reasoning tokens when the provider reports them (`gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.reasoning.output_tokens`)
- Response model and ID (`gen_ai.response.model`, `gen_ai.response.id`), plus the finish reason (`gen_ai.response.finish_reasons`)
- For streamed responses, time to first non-empty text or thinking token (`gen_ai.response.time_to_first_chunk`)
- Tool definitions sent with the request (`gen_ai.tool.definitions`, when content capture is enabled)
- An error status and `error.type` for failed (`RuntimeError`, etc.), `cancelled`, and `interrupted` requests. Successful requests leave the status unset, as the OpenTelemetry spec asks of instrumentation libraries.
- Optionally, the message content itself (system prompt, input messages, output messages) — see [Content Capture](#content-capture) below

Each **tool span** (`execute_tool`, one per tool invocation) records:

- Tool name, description, and call ID (`gen_ai.tool.name`, `gen_ai.tool.description`, `gen_ai.tool.call.id`)
- Errors, if the tool raises (`error.type`, plus the exception is recorded on the span)

### Metrics

Chatlas emits metrics defined by the [GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-metrics/). The OpenTelemetry SDK aggregates these measurements and exports them to your backend.

All of the setups above export metrics alongside traces. Metrics are exported periodically (every 60 seconds by default) and at shutdown; to export more often, set `OTEL_METRIC_EXPORT_INTERVAL` (in milliseconds) before starting the app:

``` bash
export OTEL_METRIC_EXPORT_INTERVAL=5000
```

For each model API call:

- `gen_ai.client.inference.duration` (histogram) — end-to-end request duration, tagged with `error.type` for failed, `cancelled`, or `interrupted` requests
- `gen_ai.client.inference.operation.input_tokens` / `gen_ai.client.inference.operation.output_tokens` (histograms) — token usage per call
- `gen_ai.client.inference.usage.input_tokens` / `gen_ai.client.inference.usage.output_tokens` / `gen_ai.client.inference.usage.cache_read.input_tokens` / `gen_ai.client.inference.usage.reasoning.output_tokens` (counters) — cumulative token usage, broken down by `gen_ai.token.modality` (currently always `unknown`, since providers only report totals)
- For streamed responses, `gen_ai.client.inference.time_to_first_chunk` and `gen_ai.client.inference.time_per_output_chunk` (histograms)

For each tool invocation, `gen_ai.execute_tool.duration` (histogram), tagged with `error.type` when the tool fails or is interrupted.

For each agent-loop invocation (one `chat()`/`stream()` call), `gen_ai.invoke_agent.duration`, `gen_ai.invoke_agent.inference_calls`, and `gen_ai.invoke_agent.tool_calls` (histograms).

Model and agent metrics carry `gen_ai.provider.name`, `gen_ai.request.model`, `server.address`, and `server.port`, so you can group measurements by model or endpoint. Tool metrics carry `gen_ai.tool.name` and `gen_ai.tool.type`.

### Content Capture

Message content is **not** captured by default (it may contain sensitive data). To enable:

``` bash
export OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true
```

## Request callbacks

For quick, in-process tracking that doesn’t need a tracing backend, [`.on_request_start()`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.on_request_start) and [`.on_request_end()`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.on_request_end) run before and after each request to the model, including each round of a tool-calling loop. For example, to print the latency and cost of each request:

``` python
import time
from chatlas import ChatAnthropic

chat = ChatAnthropic()
start = 0.0

def on_start(turns):
    global start
    start = time.monotonic()

def on_end(turn):
    print(f"{time.monotonic() - start:.2f}s, ${turn.cost}")

chat.on_request_start(on_start)
chat.on_request_end(on_end)
```

## Lower-Level Instrumentation

Chatlas’s framework spans describe the *shape* of a conversation — the agent loop, each model call, each tool. To also capture what happens *inside* each step (the raw HTTP request, SDK-level retries, full request/response payloads), you add a lower-level instrumentor.

You don’t have to do anything special to connect these to chatlas. Because chatlas keeps each span active while the call is in flight, spans created by other libraries nest underneath automatically:

- A transport- or SDK-level **HTTP span** appears under the relevant `chat` span.
- Any spans your **tools** emit (e.g. a database query or outbound request) appear under that tool’s `execute_tool` span.

The result is one connected trace spanning the agent loop, each model call, each tool execution, and the underlying detail — exactly the trace shown in [the worked example](#a-worked-example) above.

The options range from most general to most provider-aware:

- **Transport level — `httpx`.** What the worked example used. It’s the simplest, lowest-dependency option and works with every provider, since all of chatlas’s provider SDKs make their requests through [`httpx`](https://github.com/encode/httpx). The tradeoff is that the spans are generic HTTP (method, URL, status) with no GenAI-specific attributes.
- **Model-agnostic, SDK level — OpenLLMetry.** One library that adds GenAI-aware spans across many providers at once.
- **Official, per-provider libraries.** One instrumentor per SDK, matched to the provider you’re using.

The SDK-level options are covered below.

### OpenLLMetry

The most convenient way to get GenAI-aware spans across many providers at once is [openllmetry](https://github.com/traceloop/openllmetry), which can be as easy as adding the following code to your app:

``` bash
pip install traceloop-sdk
```

``` python
from traceloop.sdk import Traceloop

Traceloop.init(
  app_name="my app name",
  disable_batch=True,
  telemetry_enabled=False
)
```

From here, a quick and easy way to get started visualizing your app’s telemetry data is to sign up for a (free) [Traceloop](https://traceloop.com/) account. Openllmetry does, however, [integrate with many other observability platforms](https://www.traceloop.com/docs/openllmetry/integrations/introduction). If you want to avoid the Traceloop Python SDK, you can also use these OTel instrumentation libraries from the openllmetry project more directly (e.g., [openai](https://github.com/traceloop/openllmetry/tree/main/packages/opentelemetry-instrumentation-openai) and [anthropic](https://github.com/traceloop/openllmetry/tree/main/packages/opentelemetry-instrumentation-anthropic)).

### Official OpenTelemetry Libraries

Alternatively, the OpenTelemetry project (and its contributors) maintain instrumentation packages for individual provider SDKs. These give you more direct control than OpenLLMetry, at the cost of installing and enabling one package per SDK you use. Since each chatlas provider wraps a specific SDK, pick the instrumentor that matches the SDK behind your provider, as described below.

### OpenAI

More than a handful of chatlas’ [model providers](../get-started/models.llms.md) use the [openai](https://pypi.org/project/openai/) Python SDK under the hood (e.g., `ChatOpenAI`, `ChatOllama`, etc).

> **TIP:**
>
> To be sure a particular provider uses the `openai` SDK, make sure the class of the `.provider` attribute is `OpenAIProvider`:
>
> ``` python
> from chatlas import ChatOpenAI
> chat = ChatOpenAI()
> chat.provider
> # <chatlas._openai.OpenAIProvider object at 0x103d2fdd0>
> ```

As a result, you can use the [opentelemetry-instrumentation-openai-v2](https://github.com/open-telemetry/opentelemetry-python-contrib/tree/main/instrumentation-genai/opentelemetry-instrumentation-openai-v2) package to add OTel instrumentation your app. It even provides a way to add instrumentation without modifying your code (i.e., zero-code). To tweak [the zero-code example](https://github.com/open-telemetry/opentelemetry-python-contrib/tree/main/instrumentation-genai/opentelemetry-instrumentation-openai-v2/examples/zero-code) to work with chatlas, just change the `requirements.txt` and `main.py` files to use chatlas instead of openai directly:

`main.py`

``` python
from chatlas import ChatOpenAI
chat = ChatOpenAI()
chat.chat("Hello world!")
```

You may also want to tweak the environment variables in `.env` to target the relevant OTel collector and service name.

### Anthropic

Both the `ChatAnthropic()` and `ChatBedrockAnthropic()` providers use the [anthropic](https://pypi.org/project/anthropic/) Python SDK under the hood. As a result, you can use the [opentelemetry-instrumentation-anthropic](https://github.com/traceloop/openllmetry/tree/main/packages/opentelemetry-instrumentation-anthropic) package to add OTel instrumentation your app.

To do this, you’ll need to install the package:

``` bash
pip install opentelemetry-instrumentation-anthropic
```

Then run your app with `opentelemetry-instrument`, as in the [Quick Start](#quick-start-console-output), which turns the instrumentor on automatically.

### Google

Both the `ChatGoogle()` and `ChatVertex()` providers use the [google-genai](https://pypi.org/project/google-genai/) Python SDK under the hood. As a result, you can use the [opentelemetry-instrumentation-google-genai](https://github.com/open-telemetry/opentelemetry-python-contrib/tree/main/instrumentation-genai/opentelemetry-instrumentation-google-genai) package to add OTel instrumentation your app. It even provides a way to add instrumentation without modifying your code (i.e., zero-code). To tweak [the zero-code example](https://github.com/open-telemetry/opentelemetry-python-contrib/tree/main/instrumentation-genai/opentelemetry-instrumentation-google-genai/examples/zero-code) to work with chatlas, just change the `requirements.txt` and `main.py` files to use chatlas instead of google-genai directly:

`main.py`

``` python
from chatlas import ChatGoogle
chat = ChatGoogle()
chat.chat("Hello world!")
```

As with the OpenAI example, you may also want to tweak the environment variables in `.env` to target the relevant OTel collector and service name.
