from __future__ import annotations

import os
import time
from contextlib import AbstractContextManager, nullcontext
from types import TracebackType
from typing import TYPE_CHECKING, Any, Mapping, Optional
from urllib.parse import urlparse

import orjson
from opentelemetry import metrics, trace
from opentelemetry.trace import SpanKind, StatusCode

from ._content import Content, ContentText, ContentToolRequest, ContentToolResult
from ._tools import Tool
from ._turn import AssistantTurn, StructuredOutputError, SystemTurn, UserTurn

if TYPE_CHECKING:
    from opentelemetry.trace import Span
    from pydantic import BaseModel

    from ._model import Model
    from ._provider import Provider, StandardModelParams
    from ._turn import Turn


tracer = trace.get_tracer("co.posit.python-package.chatlas")
meter = metrics.get_meter("co.posit.python-package.chatlas")


class AgentOtel:
    """
    The invoke_agent span and metrics for one `chat()`/`stream()` call. Used as
    a context manager around the whole agent loop; an unwind that isn't an
    exception (e.g. an abandoned stream) is recorded as interrupted.
    """

    def __init__(
        self,
        provider: Provider[Any, Any, Any, Any],
        model_name: str,
        conversation_id: Optional[str],
    ) -> None:
        self.provider = provider
        self.model_name = model_name
        self.span = start_agent_span(provider, model_name, conversation_id)
        self.start = time.monotonic()
        self.inference_calls = 0
        self.tool_calls = 0
        self.tokens = [0, 0, 0]
        self.cancelled = False

    def __enter__(self) -> AgentOtel:
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        if self.cancelled:
            error_type = "cancelled"
        elif exc is None:
            error_type = None
        elif isinstance(exc, Exception):
            error_type = type(exc).__name__
        else:
            error_type = "interrupted"
        record_agent_otel(self, error_type)
        end_span(self.span)

    # Counted when the request starts, so failed requests are included.
    def note_request(self) -> None:
        self.inference_calls += 1

    def note_turn(self, turn: AssistantTurn[Any]) -> None:
        if turn.tokens is not None:
            for i in range(3):
                self.tokens[i] += turn.tokens[i]

    # Counted when a tool invocation starts (not when it's merely requested
    # in the turn), so a request whose stream is abandoned before the tool
    # runs isn't counted as a call.
    def note_tool_call(self) -> None:
        self.tool_calls += 1


class ChatOtel:
    """
    The chat span and metrics for one model request. Used as a context manager
    around the whole request path: an exception is recorded as an error, and
    any other unwind before `record_completed()` (e.g. a keyboard interrupt or
    an abandoned stream) as interrupted.
    """

    def __init__(
        self,
        provider: Provider[Any, Any, Any, Any],
        model: Model,
        turns: list[Turn],
        parent: Optional[Span],
        conversation_id: Optional[str],
        *,
        stream: bool,
        data_model: Optional[type[BaseModel]],
        tools: Mapping[str, Any],
    ) -> None:
        self.provider = provider
        self.model_name = model.name
        self.parent = parent
        self.span = start_chat_span(
            provider,
            model,
            turns,
            parent,
            conversation_id,
            stream=stream,
            data_model=data_model,
            tools=tools,
        )
        self.start = time.monotonic()
        self.last_chunk_time: Optional[float] = None
        self.ttft_recorded = False
        self.completed = False
        self.result: Any = None

    def __enter__(self) -> ChatOtel:
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        if isinstance(exc, Exception):
            start = None if self.completed else self.start
            record_chat_span_error(
                self.span,
                self.provider,
                self.model_name,
                exc,
                start,
                result=self.result,
            )
        elif not self.completed:
            record_chat_span_interrupted(
                self.span, self.provider, self.model_name, self.start
            )
        end_span(self.span)

    def record_request_params(
        self, params: StandardModelParams, kwargs: Mapping[str, Any]
    ) -> None:
        for span in (self.span, self.parent):
            record_request_params(span, self.provider, params, kwargs)

    # The interval between chunks includes any time the consumer spends
    # between pulls.
    def record_chunk(self) -> None:
        if self.last_chunk_time is None:
            record_chat_ttft(self.provider, self.model_name, self.start)
        else:
            record_chat_chunk(self.provider, self.model_name, self.last_chunk_time)
        self.last_chunk_time = time.monotonic()

    def record_text(self) -> None:
        if not self.ttft_recorded:
            record_chat_ttft_attr(self.span, self.start)
            self.ttft_recorded = True

    def record_response(self, result: Any) -> None:
        self.result = result
        record_chat_span_response(self.span, self.provider, self.model_name, result)

    def record_output(self, turn: Turn) -> None:
        record_chat_span_output(self.span, turn)

    # Call once the whole request path (turn assembly, structured-output
    # parsing, response cleanup) has succeeded, so a late failure is recorded
    # as that error rather than as a success.
    def record_completed(self, result: Any, *, cancelled: bool = False) -> None:
        error_type = "cancelled" if cancelled else None
        record_chat_duration(
            self.provider,
            self.model_name,
            self.start,
            error_type=error_type,
            result=result,
        )
        record_chat_span_status(self.span, error_type)
        self.completed = True


class ToolOtel:
    """
    The execute_tool span and duration metric for one tool invocation. Used as
    a context manager; an exception that escapes before `record_result()` is
    recorded as an error, and any other unwind (e.g. an abandoned stream) as
    interrupted.
    """

    def __init__(self, request: ContentToolRequest, parent: Optional[Span]) -> None:
        self.request = request
        self.span = start_tool_span(request, parent)
        self.start = time.monotonic()
        self.recorded = False

    def __enter__(self) -> ToolOtel:
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        if self.recorded:
            pass
        elif isinstance(exc, Exception):
            record_error(self.span, exc)
            record_tool_otel_duration(self.request, self.start, type(exc).__name__)
        else:
            record_tool_otel_interrupted(self.span, self.request, self.start)
        end_span(self.span)

    def record_error(self, error: Exception) -> None:
        record_error(self.span, error)

    def record_result(self, result: Optional[ContentToolResult]) -> None:
        record_tool_otel_result(self.request, self.start, result)
        self.recorded = True


def capture_content() -> bool:
    return os.environ.get(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", ""
    ).lower() in ("true", "1")


def start_agent_span(
    provider: Provider[Any, Any, Any, Any],
    model_name: str,
    conversation_id: Optional[str] = None,
) -> Span:
    attributes: dict[str, Any] = {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.provider.name": otel_provider_name(provider),
        "gen_ai.request.model": model_name,
    }
    if conversation_id is not None:
        attributes["gen_ai.conversation.id"] = conversation_id
    return tracer.start_span(
        "invoke_agent",
        # The agent loop runs in-process: semconv's `invoke_agent.internal`.
        kind=SpanKind.INTERNAL,
        attributes=attributes,
    )


def start_chat_span(
    provider: Provider[Any, Any, Any, Any],
    model: Model,
    turns: list[Turn],
    parent: Optional[Span],
    conversation_id: Optional[str] = None,
    *,
    stream: bool = False,
    data_model: Optional[type[BaseModel]] = None,
    tools: Optional[Mapping[str, Any]] = None,
) -> Span:
    ctx = trace.set_span_in_context(parent) if parent is not None else None
    attributes: dict[str, Any] = {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": otel_provider_name(provider),
        "gen_ai.request.model": model.name,
        **otel_server_attributes(provider),
    }
    if conversation_id is not None:
        # Per the GenAI semantic conventions, only set when a conversation
        # identifier is readily available; never invent a fallback value.
        attributes["gen_ai.conversation.id"] = conversation_id
    if stream:
        # Semconv reads an unset value as non-streaming.
        attributes["gen_ai.request.stream"] = True
    if data_model is not None:
        attributes["gen_ai.output.type"] = "json"
    span = tracer.start_span(
        f"chat {model.name}",
        kind=SpanKind.CLIENT,
        attributes=attributes,
        context=ctx,
    )

    if capture_content() and span.is_recording():
        definitions = otel_tool_definitions(provider, model, tools, data_model)
        if definitions:
            span.set_attribute("gen_ai.tool.definitions", to_json(definitions))

        # Separate the system turn (recorded as system_instructions) from the
        # rest of the conversation (recorded as input.messages), per the GenAI
        # semantic conventions.
        system_turn = turns[0] if turns and isinstance(turns[0], SystemTurn) else None
        messages = turns[1:] if system_turn is not None else turns
        record_input_content(span, messages, system_turn)

    return span


def otel_tool_definitions(
    provider: Provider[Any, Any, Any, Any],
    model: Model,
    tools: Optional[Mapping[str, Any]],
    data_model: Optional[type[BaseModel]] = None,
) -> list[dict[str, Any]]:
    # Built-in tools have no argument schema, and some providers add a private
    # structured-output tool to the request.
    definitions = [
        as_otel_tool_definition(tool)
        for tool in (tools or {}).values()
        if isinstance(tool, Tool)
    ]
    if data_model is not None:
        structured_tool = provider.structured_output_tool(data_model, model)
        if structured_tool is not None:
            definitions.append(as_otel_tool_definition(structured_tool))
    return definitions


def as_otel_tool_definition(tool: Tool) -> dict[str, Any]:
    function = tool.schema["function"]
    parameters = function.get("parameters")
    definition: dict[str, Any] = {
        "type": "function",
        "name": tool.name,
        "description": function.get("description"),
        "parameters": parameters if isinstance(parameters, dict) and parameters else None,
    }
    return drop_none(definition)


def start_tool_span(
    request: ContentToolRequest,
    parent: Optional[Span],
) -> Span:
    ctx = trace.set_span_in_context(parent) if parent is not None else None

    attrs: dict[str, Any] = {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": request.name,
        "gen_ai.tool.call.id": request.id,
    }
    if request.tool is not None and request.tool.description:
        attrs["gen_ai.tool.description"] = request.tool.description

    return tracer.start_span(
        f"execute_tool {request.name}",
        attributes=attrs,
        context=ctx,
    )


# Measured to the first non-empty text or thinking token, unlike the
# `time_to_first_chunk` metric (see `record_chat_ttft()`).
def record_chat_ttft_attr(span: Span, start: float) -> None:
    if not span.is_recording():
        return
    span.set_attribute(
        "gen_ai.response.time_to_first_chunk",
        time.monotonic() - start,
    )


# Unlike ellmer, chatlas drops provider-unsupported params when they're set on
# the Chat, so everything in `params` is sent.
def record_request_params(
    span: Optional[Span],
    provider: Provider[Any, Any, Any, Any],
    params: StandardModelParams,
    kwargs: Mapping[str, Any],
) -> None:
    if span is None or not span.is_recording():
        return
    for name, value in otel_request_attributes(provider, params, kwargs).items():
        span.set_attribute(name, value)


# `kwargs` are the final request arguments: the reasoning level is read from
# them, since semconv asks for the exact value sent to the provider.
def otel_request_attributes(
    provider: Provider[Any, Any, Any, Any],
    params: StandardModelParams,
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    return drop_none(
        {
            "gen_ai.request.temperature": params.get("temperature"),
            "gen_ai.request.top_p": params.get("top_p"),
            "gen_ai.request.top_k": params.get("top_k"),
            "gen_ai.request.frequency_penalty": params.get("frequency_penalty"),
            "gen_ai.request.presence_penalty": params.get("presence_penalty"),
            "gen_ai.request.seed": params.get("seed"),
            "gen_ai.request.max_tokens": params.get("max_tokens"),
            "gen_ai.request.stop_sequences": params.get("stop_sequences"),
            "gen_ai.request.reasoning.level": safe_value_reasoning_level(
                provider, kwargs
            ),
        }
    )


# Runs before the response is parsed: the tokens were spent even if parsing
# then fails.
def record_chat_span_response(
    span: Span,
    provider: Provider[Any, Any, Any, Any],
    model_name: str,
    result: Any,
) -> None:
    attributes = otel_metric_attributes(provider, model_name, result)
    tokens = safe_value_tokens(provider, result)
    reasoning = safe_value_reasoning_tokens(provider, result) or 0
    input_tokens = output_tokens = cached_input = 0
    if tokens is not None:
        input_tokens, output_tokens, cached_input = tokens
        input_tokens += cached_input

    if input_tokens > 0 or output_tokens > 0:
        record_histogram(
            "gen_ai.client.inference.operation.input_tokens",
            input_tokens,
            attributes,
        )
        record_histogram(
            "gen_ai.client.inference.operation.output_tokens",
            output_tokens,
            attributes,
        )
        usage = {
            "gen_ai.client.inference.usage.input_tokens": input_tokens,
            "gen_ai.client.inference.usage.output_tokens": output_tokens,
            "gen_ai.client.inference.usage.cache_read.input_tokens": cached_input,
            "gen_ai.client.inference.usage.reasoning.output_tokens": reasoning,
        }
        usage_attributes = {**attributes, "gen_ai.token.modality": "unknown"}
        for name, value in usage.items():
            if value > 0:
                record_counter(name, value, usage_attributes)

    if not span.is_recording():
        return

    model = otel_response_model(result)
    if model is not None:
        span.set_attribute("gen_ai.response.model", str(model))
    response_id = otel_response_id(result)
    if response_id is not None:
        span.set_attribute("gen_ai.response.id", str(response_id))
    if input_tokens > 0 or output_tokens > 0:
        span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
    if cached_input > 0:
        span.set_attribute("gen_ai.usage.cache_read.input_tokens", cached_input)
    if reasoning > 0:
        span.set_attribute("gen_ai.usage.reasoning.output_tokens", reasoning)


def record_chat_duration(
    provider: Provider[Any, Any, Any, Any],
    model_name: str,
    start: float,
    *,
    error_type: Optional[str] = None,
    result: Any = None,
) -> None:
    record_histogram(
        "gen_ai.client.inference.duration",
        time.monotonic() - start,
        {
            **otel_metric_attributes(provider, model_name, result),
            "error.type": error_type,
        },
    )


# A successful span is left UNSET rather than marked OK: per the OTel spec,
# instrumentation libraries leave success UNSET and only the application may
# mark a span OK (unlike ellmer, which marks it OK).
# https://opentelemetry.io/docs/specs/semconv/general/recording-errors/#recording-errors-on-spans
def record_chat_span_status(span: Span, error_type: Optional[str] = None) -> None:
    if error_type is None or not span.is_recording():
        return
    span.set_status(StatusCode.ERROR)
    span.set_attribute("error.type", error_type)


def record_chat_span_output(span: Span, turn: Turn) -> None:
    if not span.is_recording():
        return
    if not isinstance(turn, AssistantTurn):
        return
    # A turn is only partial here when the stream was cancelled.
    if turn.is_partial:
        span.set_attribute("gen_ai.response.finish_reasons", ["cancelled"])
    elif turn.finish_reason is not None:
        span.set_attribute("gen_ai.response.finish_reasons", [turn.finish_reason])
    if not capture_content():
        return
    try:
        msg = as_otel_message(turn)
        span.set_attribute("gen_ai.output.messages", to_json([msg]))
    except Exception:
        pass


# `start` is None when the duration was already recorded for this request.
def record_chat_span_error(
    span: Span,
    provider: Provider[Any, Any, Any, Any],
    model_name: str,
    error: Exception,
    start: Optional[float],
    *,
    result: Any = None,
) -> None:
    if start is not None:
        record_chat_duration(
            provider,
            model_name,
            start,
            error_type=type(error).__name__,
            result=result,
        )
    record_error(span, error)
    if span.is_recording():
        span.set_attribute("gen_ai.response.finish_reasons", ["error"])


def record_chat_span_interrupted(
    span: Span,
    provider: Provider[Any, Any, Any, Any],
    model_name: str,
    start: float,
) -> None:
    record_chat_duration(provider, model_name, start, error_type="interrupted")
    if not span.is_recording():
        return
    span.set_status(StatusCode.ERROR)
    span.set_attribute("error.type", "interrupted")
    span.set_attribute("gen_ai.response.finish_reasons", ["interrupted"])


# Per the client inference conventions, measured to the first chunk received,
# whether or not it contains model output.
def record_chat_ttft(
    provider: Provider[Any, Any, Any, Any],
    model_name: str,
    start: float,
) -> None:
    record_histogram(
        "gen_ai.client.inference.time_to_first_chunk",
        time.monotonic() - start,
        otel_metric_attributes(provider, model_name),
    )


def record_chat_chunk(
    provider: Provider[Any, Any, Any, Any],
    model_name: str,
    previous_chunk_time: float,
) -> None:
    record_histogram(
        "gen_ai.client.inference.time_per_output_chunk",
        time.monotonic() - previous_chunk_time,
        otel_metric_attributes(provider, model_name),
    )


def record_agent_otel(agent: AgentOtel, error_type: Optional[str]) -> None:
    attributes = otel_metric_attributes(agent.provider, agent.model_name)
    attributes["gen_ai.operation.name"] = "invoke_agent"

    duration = time.monotonic() - agent.start
    # Of the agent metrics, only the duration defines `error.type`.
    record_histogram(
        "gen_ai.invoke_agent.duration",
        duration,
        {**attributes, "error.type": error_type},
    )
    record_histogram(
        "gen_ai.invoke_agent.inference_calls",
        agent.inference_calls,
        attributes,
    )
    record_histogram(
        "gen_ai.invoke_agent.tool_calls",
        agent.tool_calls,
        attributes,
    )

    span = agent.span
    if not span.is_recording():
        return
    span.set_attribute("gen_ai.invoke_agent.duration", duration)
    span.set_attribute("gen_ai.invoke_agent.inference_calls", agent.inference_calls)
    span.set_attribute("gen_ai.invoke_agent.tool_calls", agent.tool_calls)
    if error_type is not None:
        # The exception event is recorded once, on the chat or tool span where
        # it occurred.
        span.set_status(StatusCode.ERROR)
        span.set_attribute("error.type", error_type)
    input_tokens = agent.tokens[0] + agent.tokens[2]
    output_tokens = agent.tokens[1]
    if input_tokens > 0 or output_tokens > 0:
        span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", output_tokens)


def record_tool_otel_result(
    request: ContentToolRequest,
    start: float,
    result: Optional[ContentToolResult],
) -> None:
    error_type = None
    if result is not None and result.error is not None:
        error_type = tool_error_type(result.error)
    record_tool_otel_duration(request, start, error_type)


def record_tool_otel_duration(
    request: ContentToolRequest,
    start: float,
    error_type: Optional[str] = None,
) -> None:
    record_histogram(
        "gen_ai.execute_tool.duration",
        time.monotonic() - start,
        {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": request.name,
            "gen_ai.tool.type": "function",
            "error.type": error_type,
        },
    )


def tool_error_type(error: Any) -> str:
    return "error" if isinstance(error, str) else type(error).__name__


def record_tool_otel_interrupted(
    span: Span,
    request: ContentToolRequest,
    start: float,
) -> None:
    record_tool_otel_duration(request, start, "interrupted")
    if not span.is_recording():
        return
    span.set_status(StatusCode.ERROR)
    span.set_attribute("error.type", "interrupted")


# Telemetry must never break the chat: a partial (cancelled) result, or request
# arguments the user passed, may not have the shape the provider expects.
def safe_value_tokens(
    provider: Provider[Any, Any, Any, Any], result: Any
) -> Optional[tuple[int, int, int]]:
    if result is None:
        return None
    try:
        return provider.value_tokens(result)
    except Exception:
        return None


def safe_value_reasoning_level(
    provider: Provider[Any, Any, Any, Any], kwargs: Mapping[str, Any]
) -> Optional[str]:
    try:
        return provider.value_reasoning_level(kwargs)
    except Exception:
        return None


def safe_value_reasoning_tokens(
    provider: Provider[Any, Any, Any, Any], result: Any
) -> Optional[int]:
    if result is None:
        return None
    try:
        return provider.value_reasoning_tokens(result)
    except Exception:
        return None


# `gen_ai.provider.name` well-known values, keyed by the provider's display
# name. Other providers fall back to the lowercased display name.
# https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/
OTEL_PROVIDER_NAMES: dict[str, str] = {
    "Anthropic": "anthropic",
    "AWS/Bedrock": "aws.bedrock",
    "Azure/OpenAI": "azure.ai.openai",
    "DeepSeek": "deepseek",
    "Google/Gemini": "gcp.gemini",
    "Google/Vertex": "gcp.vertex_ai",
    "Groq": "groq",
    "Mistral": "mistral_ai",
    "OpenAI": "openai",
    "Perplexity": "perplexity",
}


def otel_provider_name(provider: Provider[Any, Any, Any, Any]) -> str:
    name = provider.name
    return OTEL_PROVIDER_NAMES.get(name, name.lower())


def otel_server_attributes(provider: Provider[Any, Any, Any, Any]) -> dict[str, Any]:
    base_url = provider.base_url
    if base_url is None:
        return {}
    parsed = urlparse(str(base_url))
    if not parsed.hostname:
        return {}
    attributes: dict[str, Any] = {"server.address": parsed.hostname}
    try:
        port = parsed.port
    except ValueError:
        port = None
    # Semconv requires the port whenever the address is set.
    if port is None:
        port = {"https": 443, "http": 80}.get(parsed.scheme)
    if port is not None:
        attributes["server.port"] = port
    return attributes


def otel_metric_attributes(
    provider: Provider[Any, Any, Any, Any],
    model_name: str,
    result: Any = None,
) -> dict[str, Any]:
    attributes: dict[str, Any] = {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": otel_provider_name(provider),
        "gen_ai.request.model": model_name,
        **otel_server_attributes(provider),
    }
    model = otel_response_model(result)
    if model is not None:
        attributes["gen_ai.response.model"] = str(model)
    return attributes


def otel_response_model(result: Any) -> Any:
    if result is None:
        return None
    if isinstance(result, Mapping):
        return result.get("model") or result.get("model_version")
    return getattr(result, "model", None) or getattr(result, "model_version", None)


def otel_response_id(result: Any) -> Any:
    if result is None:
        return None
    if isinstance(result, Mapping):
        return result.get("id") or result.get("response_id")
    return getattr(result, "id", None) or getattr(result, "response_id", None)


# The semconv's advised bucket boundaries, passed as advisory parameters (the
# SDK or user-configured views may still override them).
# https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-metrics/
DURATION_BUCKETS: list[float] = [
    0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64,
    1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92,
]
AGENT_DURATION_BUCKETS: list[float] = [
    0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4,
    12.8, 25.6, 51.2, 102.4, 204.8, 409.6,
]
TOKEN_BUCKETS: list[float] = [
    1, 4, 16, 64, 256, 1024, 4096, 16384,
    65536, 262144, 1048576, 4194304, 16777216, 67108864,
]
COUNT_BUCKETS: list[float] = [1, 2, 4, 8, 16, 32, 64, 128]

# name -> (description, unit, advised bucket boundaries)
OTEL_HISTOGRAM_SPECS: dict[str, tuple[str, str, list[float]]] = {
    "gen_ai.client.inference.duration": (
        "GenAI client inference operation duration",
        "s",
        DURATION_BUCKETS,
    ),
    "gen_ai.client.inference.operation.input_tokens": (
        "Number of input tokens used per inference operation",
        "{token}",
        TOKEN_BUCKETS,
    ),
    "gen_ai.client.inference.operation.output_tokens": (
        "Number of output tokens used per inference operation",
        "{token}",
        TOKEN_BUCKETS,
    ),
    "gen_ai.client.inference.time_to_first_chunk": (
        "Time to receive the first chunk of a streamed response",
        "s",
        DURATION_BUCKETS,
    ),
    "gen_ai.client.inference.time_per_output_chunk": (
        "Time per output chunk, for each chunk after the first",
        "s",
        DURATION_BUCKETS,
    ),
    "gen_ai.execute_tool.duration": (
        "The duration of a single tool execution",
        "s",
        DURATION_BUCKETS,
    ),
    "gen_ai.invoke_agent.duration": (
        "The end-to-end duration of a single agent invocation",
        "s",
        AGENT_DURATION_BUCKETS,
    ),
    "gen_ai.invoke_agent.inference_calls": (
        "The number of inference calls made during an agent invocation",
        "{inference_call}",
        COUNT_BUCKETS,
    ),
    "gen_ai.invoke_agent.tool_calls": (
        "The number of tool calls made during an agent invocation",
        "{tool_call}",
        COUNT_BUCKETS,
    ),
}

# Providers only report token totals, so every counter is recorded with
# `gen_ai.token.modality = "unknown"`.
OTEL_COUNTER_SPECS: dict[str, tuple[str, str]] = {
    "gen_ai.client.inference.usage.input_tokens": (
        "Number of input tokens used, including cached tokens",
        "{token}",
    ),
    "gen_ai.client.inference.usage.output_tokens": (
        "Number of output tokens used, including reasoning tokens",
        "{token}",
    ),
    "gen_ai.client.inference.usage.cache_read.input_tokens": (
        "Number of input tokens served from a provider-managed cache",
        "{token}",
    ),
    "gen_ai.client.inference.usage.reasoning.output_tokens": (
        "Number of output tokens used for reasoning",
        "{token}",
    ),
}

# Created lazily so they bind to whatever MeterProvider is configured when
# first used (tests swap out `meter`).
histograms: dict[str, metrics.Histogram] = {}
counters: dict[str, metrics.Counter] = {}


def record_histogram(name: str, value: float, attributes: Mapping[str, Any]) -> None:
    get_histogram(name).record(value, attributes=drop_none(attributes))


def record_counter(name: str, value: int, attributes: Mapping[str, Any]) -> None:
    get_counter(name).add(value, attributes=drop_none(attributes))


def get_histogram(name: str) -> metrics.Histogram:
    histogram = histograms.get(name)
    if histogram is None:
        description, unit, boundaries = OTEL_HISTOGRAM_SPECS[name]
        histogram = meter.create_histogram(
            name,
            description=description,
            unit=unit,
            explicit_bucket_boundaries_advisory=boundaries,
        )
        histograms[name] = histogram
    return histogram


def get_counter(name: str) -> metrics.Counter:
    counter = counters.get(name)
    if counter is None:
        description, unit = OTEL_COUNTER_SPECS[name]
        counter = meter.create_counter(name, description=description, unit=unit)
        counters[name] = counter
    return counter


def drop_none(attributes: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in attributes.items() if v is not None}


def record_error(span: Span, error: Exception) -> None:
    if not span.is_recording():
        return

    if isinstance(error, StructuredOutputError) and not capture_content():
        error = error.without_reply()
    span.record_exception(error)
    span.set_attribute("error.type", type(error).__name__)
    span.set_status(StatusCode.ERROR, str(error))


def end_span(span: Span) -> None:
    span.end()


def activate_span(span: Span) -> AbstractContextManager[Span]:
    """Make `span` the current span for the enclosing `with` block.

    Wrap the bounded provider call and tool invocation so third-party spans (a
    provider's HTTP instrumentor, or work done inside a tool) nest under ours via
    the OTel context. Not used for the agent span, which brackets the whole
    streaming loop -- staying active across a `yield` would leak the context into
    the consumer's scope.

    The span is not ended on exit (callers end it via `end_span`), and
    non-recording spans are skipped so disabled tracing never touches the context.

    Exception recording is disabled here: callers record failures explicitly via
    `record_error` so every span in the failing path gets a semconv `error.type`
    and exactly one exception event (letting `use_span` also record would double
    up for calls bounded by this context manager).
    """
    if not span.is_recording():
        return nullcontext(span)
    return trace.use_span(
        span,
        end_on_exit=False,
        record_exception=False,
        set_status_on_exception=False,
    )


def as_otel_message(turn: Turn) -> dict[str, Any]:
    is_tool_turn = (
        isinstance(turn, UserTurn)
        and len(turn.contents) > 0
        and all(isinstance(c, ContentToolResult) for c in turn.contents)
    )

    return {
        "role": "tool" if is_tool_turn else turn.role,
        "parts": [as_otel_part(c) for c in turn.contents],
    }


def as_otel_part(content: Content) -> dict[str, Any]:
    if isinstance(content, ContentText):
        return {"type": "text", "content": content.text}

    if isinstance(content, ContentToolRequest):
        return {
            "type": "tool_call",
            "id": content.id,
            "name": content.name,
            "arguments": content.arguments,
        }

    if isinstance(content, ContentToolResult):
        part: dict[str, Any] = {"type": "tool_call_response"}
        if content.request is not None:
            part["id"] = content.request.id
        if content.error is not None:
            part["response"] = str(content.error)
        else:
            part["response"] = tool_otel_response(content.value)
        return part

    return {"type": "generic", "class": type(content).__name__}


def tool_otel_response(value: Any) -> Any:
    # `Content` (e.g. an image) isn't JSON-serializable, and a list may mix it
    # with plain values (e.g. an MCP tool returning text and image parts).
    if isinstance(value, Content):
        return as_otel_part(value)
    if isinstance(value, (list, tuple)):
        return [
            as_otel_part(v) if isinstance(v, Content) else json_safe(v) for v in value
        ]
    return json_safe(value)


def to_json(obj: Any) -> str:
    return orjson.dumps(obj).decode("utf-8")


def json_safe(value: Any) -> Any:
    """Return `value` unchanged if it is JSON-serializable, else its `str()`.

    Keeps structured tool-result values structured so they nest inside the
    enclosing `gen_ai.*.messages` JSON, rather than being embedded as a quoted
    (double-encoded) JSON string.
    """
    try:
        orjson.dumps(value)
    except Exception:
        return str(value)
    return value


def record_input_content(
    span: Span,
    turns: list[Turn],
    system_turn: Optional[SystemTurn],
) -> None:
    try:
        if system_turn is not None:
            parts = [as_otel_part(c) for c in system_turn.contents]
            span.set_attribute("gen_ai.system_instructions", to_json(parts))

        msgs = [as_otel_message(t) for t in turns]
        span.set_attribute("gen_ai.input.messages", to_json(msgs))
    except Exception:
        pass
