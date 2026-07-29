from __future__ import annotations

import base64
import warnings
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, cast
from urllib.parse import urlparse

import orjson
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionAssistantMessageParam,
    ChatCompletionChunk,
    ChatCompletionMessageToolCallParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion_content_part_image_param import ImageURL
from openai.types.completion_usage import CompletionUsage
from pydantic import BaseModel

from ._chat import Chat
from ._connect import connect_viewer_headers
from ._content import (
    Content,
    ContentDocument,
    ContentAudio,
    ContentImageInline,
    ContentImageRemote,
    ContentJson,
    ContentPDF,
    ContentText,
    ContentThinking,
    ContentThinkingDelta,
    ContentToolRequest,
    ContentToolResult,
    ContentUploaded,
    check_image_content_type_supported,
)
from ._content_file import ensure_bytes
from ._merge import merge_dicts
from ._model import Model, as_model
from ._provider import StandardModelParamNames, StandardModelParams
from ._provider_openai_generic import (
    OpenAIAbstractProvider,
    batch_result_body,
    resolve_openai_base_url,
)
from ._tools import Tool, ToolBuiltIn, basemodel_to_param_schema
from ._turn import (
    AssistantTurn,
    FinishReason,
    SystemTurn,
    Turn,
    UserTurn,
    check_finish_reason,
    parse_structured_json,
)
from ._utils import MISSING, MISSING_TYPE, is_testing

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionMessageParam
    from openai.types.chat.chat_completion_assistant_message_param import (
        ContentArrayOfContentPart,
    )
    from openai.types.chat.chat_completion_content_part_param import (
        ChatCompletionContentPartParam,
    )
    from openai.types.chat_model import ChatModel
    from openai.types.shared_params.response_format_json_schema import JSONSchema

    from .types.openai import ChatClientArgs, SubmitInputArgs


# The dictionary form of ChatCompletion (TODO: stronger typing)?
ChatCompletionDict = dict[str, Any]


def ChatOpenAICompletions(
    *,
    base_url: Optional[str] = None,
    system_prompt: Optional[str] = None,
    model: "Optional[ChatModel | str | Model]" = None,
    api_key: Optional[str | Callable[[], str]] = None,
    seed: int | None | MISSING_TYPE = MISSING,
    preserve_thinking: bool = False,
    strict: Optional[bool] = None,
    kwargs: Optional["ChatClientArgs"] = None,
) -> Chat["SubmitInputArgs", ChatCompletion]:
    """
    Chat with an OpenAI-compatible model (via the Chat Completions API).

    Use this function to connect to any OpenAI-compatible backend, including
    third-party inference engines like vLLM, Ollama, LiteLLM, and others.
    The Chat Completions API (`/v1/chat/completions`) is the universally
    adopted standard across the open-source ecosystem.

    For the OpenAI-specific Responses API, use [](`~chatlas.ChatOpenAI`)
    instead.

    Parameters
    ----------
    base_url
        The base URL to the endpoint; the default is the `OPENAI_BASE_URL`
        environment variable if set, and OpenAI's API otherwise. Set this to
        your server's URL for third-party backends (e.g.,
        ``"http://localhost:8000/v1"`` for a local vLLM server).
    system_prompt
        A system prompt to set the behavior of the assistant.
    model
        The model to use for the chat.
    api_key
        The API key to use for authentication. You generally should not supply
        this directly, but instead set the `OPENAI_API_KEY` environment
        variable. Can also be a function that returns the key, which is called
        before each request (useful for tokens that expire).
    seed
        Optional seed for reproducible output.
    preserve_thinking
        If True, reasoning content returned by the model is included when
        sending conversation history back to the API. If False (the default),
        reasoning content is still captured in the turn but dropped from
        subsequent requests. Set to True if your provider requires or benefits
        from seeing prior reasoning in multi-turn conversations.
    strict
        Whether to use OpenAI's strict mode for structured outputs
        (`response_format`). Strict mode guarantees the response adheres to
        the supplied JSON schema, but it's an OpenAI implementation detail
        that many OpenAI-compatible backends don't support. If `None` (the
        default), strict mode is enabled when `base_url` points at OpenAI's
        API and disabled otherwise.
    """
    if isinstance(seed, MISSING_TYPE):
        seed = 1014 if is_testing() else None

    base_url, _ = resolve_openai_base_url(base_url, kwargs)

    model = as_model(model, default="gpt-6.1-terra")

    if strict is None:
        strict = urlparse(base_url).hostname == "api.openai.com"

    return Chat(
        provider=OpenAICompletionsProvider(
            api_key=api_key,
            base_url=base_url,
            seed=seed,
            preserve_thinking=preserve_thinking,
            strict=strict,
            kwargs=kwargs,
        ),
        model=model,
        system_prompt=system_prompt,
    )


# https://platform.openai.com/docs/api-reference/chat/create
_OPENAI_COMPLETIONS_FINISH_REASON_MAP: dict[str, FinishReason] = {
    "stop": "success",
    "tool_calls": "tool_use",
    "length": "max_tokens",
    "content_filter": "content_filter",
    # Mistral: the request ran into the model's context length
    # https://docs.mistral.ai/api/endpoint/chat
    "model_length": "context_window",
}


def normalize_finish_reason(reason: str | None) -> str | None:
    if reason is None:
        return None
    return _OPENAI_COMPLETIONS_FINISH_REASON_MAP.get(reason, reason)


def completions_file_part(
    content: "ContentPDF | ContentDocument", mime_type: str
) -> "ChatCompletionContentPartParam":
    """Build a `file` content part.

    Unlike the Responses API, Chat Completions has no `file_url` -- only
    `file_data`/`file_id` -- so a URL-only `ContentPDF`/`ContentDocument` is
    downloaded here (and cached back onto `content`) rather than sent as-is.

    `mime_type` is passed through rather than validated: OpenAI's own endpoint
    only accepts `application/pdf` here, but this provider is also the base for
    a dozen OpenAI-compatible backends (Ollama, LMStudio, OpenRouter, ...) whose
    file support differs and changes independently. Let the backend refuse it.
    """
    data = ensure_bytes(content, "file")
    return {
        "type": "file",
        "file": {
            "filename": content.filename,
            "file_data": f"data:{mime_type};base64,{base64.b64encode(data).decode('utf-8')}",
        },
    }


# https://platform.openai.com/docs/guides/audio -- Chat Completions' input_audio
# part only accepts these two formats (unlike Gemini's six).
_OPENAI_COMPLETIONS_AUDIO_FORMATS: dict[str, Literal["wav", "mp3"]] = {
    "audio/wav": "wav",
    "audio/mp3": "mp3",
}


def openai_completions_audio_format(mime_type: str) -> Literal["wav", "mp3"]:
    fmt = _OPENAI_COMPLETIONS_AUDIO_FORMATS.get(mime_type)
    if fmt is None:
        raise ValueError(
            "The OpenAI Chat Completions API only accepts wav or mp3 audio "
            f"input, but got mime_type={mime_type!r}. Use content_audio_file() "
            "with a .wav or .mp3 file."
        )
    return fmt


class OpenAICompletionsProvider(
    OpenAIAbstractProvider[
        ChatCompletion,
        ChatCompletionChunk,
        ChatCompletionDict,
        "SubmitInputArgs",
    ]
):
    # The Chat Completions API has no server-side tools, so `supported_builtin_tools`
    # stays empty here and for the OpenAI-compatible providers that subclass this.
    unsupported_builtin_tool_hint = (
        "The Chat Completions API has no concept of provider-run tools."
    )

    def __init__(
        self,
        *,
        api_key: Optional[str | Callable[[], str]] = None,
        base_url: str = "https://api.openai.com/v1",
        name: str = "OpenAI",
        seed: int | None = None,
        preserve_thinking: bool = False,
        strict: bool = False,
        kwargs: Optional["ChatClientArgs"] = None,
    ):
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            name=name,
            kwargs=kwargs,
        )
        self._seed = seed
        self._preserve_thinking = preserve_thinking
        self._strict = strict

    def chat_perform(
        self,
        *,
        model: Model,
        stream: bool,
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional["SubmitInputArgs"] = None,
    ):
        kwargs = self._chat_perform_args(
            stream, turns, tools, data_model, kwargs, model=model
        )
        return self._client.chat.completions.create(**kwargs)  # type: ignore

    async def chat_perform_async(
        self,
        *,
        model: Model,
        stream: bool,
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional["SubmitInputArgs"] = None,
    ):
        kwargs = self._chat_perform_args(
            stream, turns, tools, data_model, kwargs, model=model
        )
        return await self._async_client.chat.completions.create(**kwargs)  # type: ignore

    def _strict_flag(self, model: Model) -> bool | None:
        """The structured-output `strict` flag to send, or None to omit it."""
        return True if self._strict else None

    def _chat_perform_args(
        self,
        stream: bool,
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional["SubmitInputArgs"] = None,
        *,
        model: Model,
    ) -> "SubmitInputArgs":
        tool_schemas = []
        for tool in tools.values():
            if isinstance(tool, ToolBuiltIn):
                self.check_builtin_tool_support(tool)
                tool_schemas.append(tool.definition)
            else:
                tool_schemas.append(tool.schema)

        kwargs_full: "SubmitInputArgs" = {
            "stream": stream,
            "messages": self._turns_as_inputs(turns),
            "model": model.name,
            **(kwargs or {}),
        }

        if self._seed is not None and "seed" not in kwargs_full:
            kwargs_full["seed"] = self._seed

        if tool_schemas:
            kwargs_full["tools"] = tool_schemas

        if data_model is not None:
            params = basemodel_to_param_schema(data_model)
            params = cast(dict, params)
            params["additionalProperties"] = False
            json_schema = cast(
                "JSONSchema",
                {
                    "name": "structured_data",
                    "description": params.get("description", ""),
                    "schema": params,
                },
            )
            # Strict mode (constrained decoding) is an OpenAI implementation
            # detail, not part of JSON Schema; only opt in for backends that
            # actually enforce it.
            strict = self._strict_flag(model)
            if strict is not None:
                json_schema["strict"] = strict
            kwargs_full["response_format"] = {
                "type": "json_schema",
                "json_schema": json_schema,
            }

        if stream and "stream_options" not in kwargs_full:
            kwargs_full["stream_options"] = {"include_usage": True}

        viewer_headers = connect_viewer_headers(str(self._client.base_url))
        if viewer_headers:
            headers = dict(kwargs_full.get("extra_headers") or {})
            headers.update(viewer_headers)
            kwargs_full["extra_headers"] = headers

        return kwargs_full

    def stream_content(self, chunk, completion, turns=()) -> list[Content]:
        if not chunk.choices:
            return []
        delta = chunk.choices[0].delta

        # Some OpenAI-compatible providers (e.g. Ollama with qwen3) return
        # thinking in a `reasoning` field rather than `reasoning_content`.
        reasoning = getattr(delta, "reasoning", None) or getattr(
            delta, "reasoning_content", None
        )
        if reasoning:
            return [ContentThinkingDelta(thinking=reasoning)]

        text = delta.content
        # A refused request streams its text as `refusal` instead of `content`
        refusal = getattr(delta, "refusal", None)
        if refusal and not text:
            return [ContentText.model_construct(text=refusal)]
        if text is None:
            return []
        return [ContentText.model_construct(text=text)]

    def stream_merge_chunks(self, completion, chunk):
        chunkd = chunk.model_dump()
        if completion is None:
            return chunkd
        return merge_dicts(completion, chunkd)

    def stream_turn(self, completion, has_data_model, turns=()):
        delta = completion["choices"][0].pop("delta")
        completion["choices"][0]["message"] = delta
        completion = ChatCompletion.construct(**completion)
        return self._response_as_turn(completion, has_data_model)

    def value_turn(self, completion, has_data_model, turns=()):
        return self._response_as_turn(completion, has_data_model)

    def value_tokens(self, completion):
        usage, x_groq_usage = self._usage_and_x_groq_usage(completion)
        if usage is None:
            # For some reason ChatGroq() includes tokens under completion.x_groq.
            # Groq does support prompt caching today, but x_groq's usage dict
            # has no cached-token field, so cached_tokens is 0 here.
            if x_groq_usage is not None:
                return (
                    x_groq_usage["prompt_tokens"],
                    x_groq_usage["completion_tokens"],
                    0,
                )
            else:
                return None

        if usage.prompt_tokens_details is not None:
            cached_tokens = (
                usage.prompt_tokens_details.cached_tokens
                if usage.prompt_tokens_details.cached_tokens
                else 0
            )
        else:
            cached_tokens = 0

        return (
            usage.prompt_tokens - cached_tokens,
            usage.completion_tokens,
            cached_tokens,
        )

    def value_reasoning_tokens(self, completion):
        usage, _ = self._usage_and_x_groq_usage(completion)
        if usage is None:
            return None
        details = getattr(usage, "completion_tokens_details", None)
        if details is None:
            return None
        return getattr(details, "reasoning_tokens", None)

    def value_reasoning_level(self, kwargs):
        effort = kwargs.get("reasoning_effort")
        return effort if isinstance(effort, str) else None

    @staticmethod
    def _usage_and_x_groq_usage(
        completion: Any,
    ) -> tuple[Optional[CompletionUsage], Optional[dict]]:
        # Telemetry also reads usage from the raw dict a streamed response
        # accumulates into, before it's parsed into a `ChatCompletion`.
        if isinstance(completion, dict):
            usage_raw = completion.get("usage")
            usage = CompletionUsage.model_validate(usage_raw) if usage_raw else None
            x_groq = completion.get("x_groq")
        else:
            usage = completion.usage
            x_groq = getattr(completion, "x_groq", None)
        return usage, (x_groq.get("usage") if x_groq else None)

    def _turns_as_inputs(self, turns: list[Turn]) -> list["ChatCompletionMessageParam"]:
        res: list["ChatCompletionMessageParam"] = []
        for turn in turns:
            if isinstance(turn, SystemTurn):
                res.append(
                    ChatCompletionSystemMessageParam(content=turn.text, role="system")
                )
            elif isinstance(turn, AssistantTurn):
                content_parts: list["ContentArrayOfContentPart"] = []
                tool_calls: list["ChatCompletionMessageToolCallParam"] = []
                reasoning_content: str | None = None
                for x in turn.contents:
                    if isinstance(x, ContentThinking):
                        if self._preserve_thinking:
                            reasoning_content = (reasoning_content or "") + x.thinking
                    elif isinstance(x, ContentText):
                        if x.text:
                            content_parts.append({"type": "text", "text": x.text})
                    elif isinstance(x, ContentJson):
                        text = orjson.dumps(x.value).decode("utf-8")
                        content_parts.append({"type": "text", "text": text})
                    elif isinstance(x, ContentToolRequest):
                        tool_calls.append(
                            {
                                "id": x.id,
                                "function": {
                                    "name": x.name,
                                    "arguments": orjson.dumps(x.arguments).decode(
                                        "utf-8"
                                    ),
                                },
                                "type": "function",
                            }
                        )
                    else:
                        raise ValueError(
                            f"Don't know how to handle content type {type(x)} for role='assistant'."
                        )

                # Some OpenAI-compatible models (e.g., Groq) don't work nicely with empty content
                args: dict[str, Any] = {
                    "role": "assistant",
                    "content": content_parts,
                    "tool_calls": tool_calls,
                }
                if reasoning_content is not None:
                    args["reasoning_content"] = reasoning_content
                if not content_parts:
                    del args["content"]
                if not tool_calls:
                    del args["tool_calls"]

                res.append(ChatCompletionAssistantMessageParam(**args))

            elif isinstance(turn, UserTurn):
                contents: list["ChatCompletionContentPartParam"] = []
                tool_results: list["ChatCompletionToolMessageParam"] = []
                for x in turn.contents:
                    if isinstance(x, ContentText):
                        contents.append({"type": "text", "text": x.text})
                    elif isinstance(x, ContentJson):
                        text = orjson.dumps(x.value).decode("utf-8")
                        contents.append({"type": "text", "text": text})
                    elif isinstance(x, ContentPDF):
                        contents.append(completions_file_part(x, "application/pdf"))
                    elif isinstance(x, ContentDocument):
                        contents.append(completions_file_part(x, x.mime_type))
                    elif isinstance(x, ContentImageRemote):
                        contents.append(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": x.url,
                                    "detail": x.detail,
                                },
                            }
                        )
                    elif isinstance(x, ContentImageInline):
                        check_image_content_type_supported(
                            "The Chat Completions API", x.image_content_type
                        )
                        image_url = ImageURL(
                            url=f"data:{x.image_content_type};base64,{x.data}"
                        )
                        # "auto" is the API default; omit it from the request
                        if x.detail != "auto":
                            image_url["detail"] = x.detail
                        contents.append({"type": "image_url", "image_url": image_url})
                    elif isinstance(x, ContentAudio):
                        contents.append(
                            {
                                "type": "input_audio",
                                "input_audio": {
                                    "data": base64.b64encode(x.data).decode("utf-8"),
                                    "format": openai_completions_audio_format(
                                        x.mime_type
                                    ),
                                },
                            }
                        )
                    elif isinstance(x, ContentUploaded):
                        if x.provider != "openai":
                            raise ValueError(
                                f"This file was uploaded to provider '{x.provider}', "
                                "but is being used with an OpenAI-compatible chat. "
                                "Re-upload it with a ChatOpenAI() chat."
                            )
                        if x.mime_type.startswith("image/"):
                            raise ValueError(
                                "Referencing an uploaded image by id isn't supported "
                                "by the Chat Completions API. Use ChatOpenAI (Responses "
                                "API), or pass the image inline via content_image_file()."
                            )
                        contents.append({"type": "file", "file": {"file_id": x.id}})
                    elif isinstance(x, ContentToolResult):
                        tool_results.append(
                            ChatCompletionToolMessageParam(
                                # Currently, OpenAI only allows for text content in tool results
                                content=cast(str, x.get_model_value()),
                                tool_call_id=x.id,
                                role="tool",
                            )
                        )
                    else:
                        raise ValueError(
                            f"Don't know how to handle content type {type(x)} for role='user'."
                        )

                # Tool messages must directly follow the assistant message that
                # requested them, so they go ahead of any other user content.
                res.extend(tool_results)
                if contents:
                    res.append(
                        ChatCompletionUserMessageParam(content=contents, role="user")
                    )

            else:
                raise ValueError(f"Unknown role: {turn.role}")

        return res

    @staticmethod
    def _response_as_turn(
        completion: "ChatCompletion", has_data_model: bool
    ) -> AssistantTurn[ChatCompletion]:
        finish_reason = normalize_finish_reason(completion.choices[0].finish_reason)
        message = completion.choices[0].message

        # A refused request ends with "stop", has no content, and carries its text
        # in `refusal`.
        refusal = getattr(message, "refusal", None)
        if not isinstance(refusal, str):
            refusal = None
        if refusal and not message.content and finish_reason == "success":
            finish_reason = "content_filter"

        if has_data_model:
            # Must precede the JSON parse below; see check_finish_reason().
            check_finish_reason(finish_reason, "error")

        contents: list[Content] = []

        reasoning = getattr(message, "reasoning", None) or getattr(
            message, "reasoning_content", None
        )
        if reasoning:
            contents.append(ContentThinking(thinking=reasoning))

        # Text sent alongside a tool call is a preamble ("Let me check..."),
        # not the structured data, which arrives after the tool loop.
        has_tool_call = any(x.type == "function" for x in message.tool_calls or [])
        parse_json = has_data_model and not has_tool_call

        if message.content:
            if parse_json:
                # Some providers (e.g., Cloudflare) may already provide a dict
                contents.append(parse_structured_json(message.content))
            else:
                contents.append(ContentText(text=message.content))
        elif refusal:
            contents.append(ContentText(text=refusal))

        # `modalities=["text", "audio"]` (gpt-audio) returns spoken output in
        # message.audio.data, but ChatCompletionAudio carries no format/mime
        # type -- only the request-side `audio` param specifies that, and
        # chatlas doesn't yet expose it (see CHANGELOG). Representing the
        # audio bytes needs that request-side plumbing, but the transcript is
        # plain text with no such ambiguity, so surface at least that rather
        # than returning a silently empty turn.
        if message.audio is not None and message.audio.transcript:
            contents.append(ContentText(text=message.audio.transcript))

        tool_calls = message.tool_calls

        if tool_calls is not None:
            for call in tool_calls:
                if call.type != "function":
                    continue
                func = call.function
                if func is None:
                    continue
                args = load_tool_request_args(func.arguments, func.name)
                contents.append(
                    ContentToolRequest(
                        id=call.id,
                        name=func.name,
                        arguments=args,
                    )
                )

        return AssistantTurn(
            contents,
            finish_reason=finish_reason,
            completion=completion,
        )

    def translate_model_params(self, params: StandardModelParams) -> "SubmitInputArgs":
        res: "SubmitInputArgs" = {}
        if "temperature" in params:
            res["temperature"] = params["temperature"]

        if "top_p" in params:
            res["top_p"] = params["top_p"]

        if "frequency_penalty" in params:
            res["frequency_penalty"] = params["frequency_penalty"]

        if "presence_penalty" in params:
            res["presence_penalty"] = params["presence_penalty"]

        if "seed" in params:
            res["seed"] = params["seed"]

        if "max_tokens" in params:
            res["max_tokens"] = params["max_tokens"]

        if "log_probs" in params:
            res["logprobs"] = params["log_probs"]

        if "stop_sequences" in params:
            res["stop"] = params["stop_sequences"]

        return res

    def supported_model_params(self) -> set[StandardModelParamNames]:
        return {
            "temperature",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "max_tokens",
            "log_probs",
            "stop_sequences",
        }

    def batch_result_turn(self, result, has_data_model: bool = False):
        body = batch_result_body(result)
        if body is None:
            return None

        completion = ChatCompletion.construct(**body)
        return self._response_as_turn(completion, has_data_model)

    @staticmethod
    def _batch_endpoint():
        return "/v1/chat/completions"


def load_tool_request_args(args: str, name: str) -> dict[str, Any]:
    """Load tool request arguments from a JSON string."""
    res = {}
    try:
        res = orjson.loads(args) if args else {}
    except orjson.JSONDecodeError:
        raise ValueError(
            f"The model's completion included a tool request ({name}) "
            f"with invalid JSON for input arguments: '{args}'. "
            "This can happen if the model hallucinates parameters not defined by "
            "your function schema. Try revising your tool description and system "
            "prompt to be more specific about the expected input arguments to this function."
        )
    return res
