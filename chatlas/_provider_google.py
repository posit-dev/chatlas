from __future__ import annotations

import asyncio
import base64
import re
import time
import warnings
from typing import TYPE_CHECKING, Any, Literal, Optional, cast, get_args, overload

import orjson
from pydantic import BaseModel

from ._chat import Chat
from ._content import (
    BINARY_DOCUMENT_MIME_TYPES,
    PROVIDER_ANNOTATION_TYPES,
    Content,
    ContentCitation,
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
    ContentToolRequestFetch,
    ContentToolRequestSearch,
    ContentToolResponseFetch,
    ContentToolResponseSearch,
    ContentToolResult,
    ContentUploaded,
    WebSource,
    ImageContentTypes,
)
from ._content_file import ensure_bytes
from ._files import FileMetadata, maybe_write
from ._merge import merge_dicts
from ._model import Model, as_model
from ._provider import (
    BatchStatus,
    ModelInfo,
    Provider,
    StandardModelParamNames,
    StandardModelParams,
)
from ._tokens import get_price_info
from ._tools import Tool, ToolBuiltIn
from ._tools_builtin import ToolWebFetch, ToolWebSearch
from ._turn import (
    AssistantTurn,
    FinishReason,
    SystemTurn,
    Turn,
    UserTurn,
    check_finish_reason,
    parse_structured_json,
)

if TYPE_CHECKING:
    import io
    import os
    from typing import IO

    from google.genai.types import Content as GoogleContent
    from google.genai.types import File as GoogleFile
    from google.genai.types import (
        GenerateContentConfigDict,
        GenerateContentResponse,
        GenerateContentResponseDict,
        GroundingMetadataDict,
        Part,
        PartDict,
        ThinkingConfigDict,
        UploadFileConfigDict,
        UrlContextMetadataDict,
    )

    from .types.google import ChatClientArgs, SubmitInputArgs
else:
    GenerateContentResponse = object


ReasoningEffort = Literal["minimal", "low", "medium", "high"]


def ChatGoogle(
    *,
    system_prompt: Optional[str] = None,
    model: Optional[str | Model] = None,
    reasoning: Optional["int | ReasoningEffort | ThinkingConfigDict"] = None,
    api_key: Optional[str] = None,
    kwargs: Optional["ChatClientArgs"] = None,
) -> Chat["SubmitInputArgs", GenerateContentResponse]:
    """
    Chat with a Google Gemini model.

    Prerequisites
    -------------

    ::: {.callout-note}
    ## Authentication

    The simplest way to authenticate is with an API key. Sign up for an account
    and [get an API key](https://ai.google.dev/gemini-api/docs/get-started/tutorial?lang=python),
    then pass it via `api_key` or set the `GOOGLE_API_KEY` environment variable.

    For OAuth, service accounts, or Application Default Credentials, pass a
    `google.auth.credentials.Credentials` object via `kwargs`:

    ```python
    import google.auth

    credentials, _ = google.auth.default()
    chat = ChatGoogle(kwargs={"credentials": credentials})
    ```
    :::

    ::: {.callout-note}
    ## Python requirements

    `ChatGoogle` requires the `google-genai` package: `pip install "chatlas[google]"`.
    :::

    Examples
    --------

    ```python
    import os
    from chatlas import ChatGoogle

    chat = ChatGoogle(api_key=os.getenv("GOOGLE_API_KEY"))
    chat.chat("What is the capital of France?")
    ```

    Parameters
    ----------
    system_prompt
        A system prompt to set the behavior of the assistant.
    model
        The model to use for the chat. The default, None, will pick a reasonable
        default, and warn you about it. We strongly recommend explicitly choosing
        a model for all but the most casual use.
    reasoning
        If provided, enables reasoning (a.k.a. "thoughts") in the model's
        responses. This can be an integer number of tokens to use for reasoning
        (a thinking budget), a string thinking level (`"minimal"`, `"low"`,
        `"medium"`, or `"high"`), or a full `ThinkingConfigDict` to customize
        the reasoning behavior.
    api_key
        The API key to use for authentication. You generally should not supply
        this directly, but instead set the `GOOGLE_API_KEY` environment variable.
    kwargs
        Additional arguments to pass to the `genai.Client` constructor.

    Returns
    -------
    Chat
        A Chat object.

    Note
    ----
    Pasting an API key into a chat constructor (e.g., `ChatGoogle(api_key="...")`)
    is the simplest way to get started, and is fine for interactive use, but is
    problematic for code that may be shared with others.

    Instead, consider using environment variables or a configuration file to manage
    your credentials. One popular way to manage credentials is to use a `.env` file
    to store your credentials, and then use the `python-dotenv` package to load them
    into your environment.

    ```shell
    pip install python-dotenv
    ```

    ```shell
    # .env
    GOOGLE_API_KEY=...
    ```

    ```python
    from chatlas import ChatGoogle
    from dotenv import load_dotenv

    load_dotenv()
    chat = ChatGoogle()
    chat.console()
    ```

    Another, more general, solution is to load your environment variables into the shell
    before starting Python (maybe in a `.bashrc`, `.zshrc`, etc. file):

    ```shell
    export GOOGLE_API_KEY=...
    ```
    """

    model = as_model(model, default="gemini-3.8-flash")

    kwargs_chat: "SubmitInputArgs" = {}
    if reasoning is not None:
        thinking_config: "ThinkingConfigDict"
        if isinstance(reasoning, int):
            thinking_config = {
                "thinking_budget": reasoning,
                "include_thoughts": True,
            }
        elif isinstance(reasoning, str):
            from google.genai.types import ThinkingLevel

            thinking_config = {
                "thinking_level": ThinkingLevel(reasoning.upper()),
                "include_thoughts": True,
            }
        else:
            thinking_config = reasoning
        kwargs_chat["config"] = {"thinking_config": thinking_config}

    return Chat(
        provider=GoogleProvider(
            api_key=api_key,
            kwargs=kwargs,
        ),
        model=model,
        system_prompt=system_prompt,
        kwargs_chat=kwargs_chat,
    )


# https://ai.google.dev/api/generate-content
_GOOGLE_FINISH_REASON_MAP: dict[str, FinishReason] = {
    "STOP": "success",
    "MAX_TOKENS": "max_tokens",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
    "IMAGE_SAFETY": "content_filter",
    "IMAGE_PROHIBITED_CONTENT": "content_filter",
    "IMAGE_RECITATION": "content_filter",
    "LANGUAGE": "content_filter",
}


def normalize_finish_reason(reason: str | None) -> str | None:
    if reason is None:
        return None
    return _GOOGLE_FINISH_REASON_MAP.get(reason, reason)


class GoogleProvider(
    Provider[
        GenerateContentResponse,
        GenerateContentResponse,
        "GenerateContentResponseDict",
        "SubmitInputArgs",
    ]
):
    supported_builtin_tools = (ToolWebSearch, ToolWebFetch)

    def __init__(
        self,
        *,
        api_key: str | None,
        name: str = "Google/Gemini",
        kwargs: Optional["ChatClientArgs"],
    ):
        try:
            from google import genai
        except ImportError:
            raise ImportError(
                f"The {self.__class__.__name__} class requires the `google-genai` package. "
                "Install it with `pip install google-genai`."
            )
        super().__init__(name=name)

        if callable(api_key):
            raise TypeError(
                "`api_key` must be a string. Unlike other providers, Google's client "
                "can't refresh an API key, so a function isn't supported."
            )

        kwargs_full: "ChatClientArgs" = {
            "api_key": api_key,
            **(kwargs or {}),
        }

        self._client = genai.Client(**kwargs_full)

        # The resolved endpoint (Gemini API or Vertex) lives in the client's
        # private HTTP options; best-effort, for telemetry.
        api_client = getattr(self._client, "_api_client", None)
        http_options = getattr(api_client, "_http_options", None)
        if isinstance(http_options, dict):
            self._base_url = http_options.get("base_url")
        else:
            self._base_url = getattr(http_options, "base_url", None)

    def close(self) -> None:
        self._client.close()

    async def close_async(self) -> None:
        self.close()
        await self._client.aio.aclose()

    def list_models(self):
        models = self._client.models.list()

        res: list[ModelInfo] = []
        for m in models:
            name = m.name or "[unknown]"
            pricing = get_price_info(self.name, name) or {}
            info: ModelInfo = {
                "id": name,
                "name": m.display_name or "[unknown]",
                "input": pricing.get("input"),
                "output": pricing.get("output"),
                "cached_input": pricing.get("cached_input"),
                "max_context_length": m.input_token_limit,
            }
            res.append(info)

        # Sort list by created_by field (more recent first)
        res.sort(
            key=lambda x: x.get("created", 0),
            reverse=True,
        )

        return res

    @overload
    def chat_perform(
        self,
        *,
        model: Model,
        stream: Literal[False],
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional["SubmitInputArgs"] = None,
    ): ...

    @overload
    def chat_perform(
        self,
        *,
        model: Model,
        stream: Literal[True],
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional["SubmitInputArgs"] = None,
    ): ...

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
        kwargs = self._chat_perform_args(turns, tools, data_model, kwargs, model=model)
        if stream:
            return self._client.models.generate_content_stream(**kwargs)
        else:
            return self._client.models.generate_content(**kwargs)

    @overload
    async def chat_perform_async(
        self,
        *,
        model: Model,
        stream: Literal[False],
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional["SubmitInputArgs"] = None,
    ): ...

    @overload
    async def chat_perform_async(
        self,
        *,
        model: Model,
        stream: Literal[True],
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional["SubmitInputArgs"] = None,
    ): ...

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
        kwargs = self._chat_perform_args(turns, tools, data_model, kwargs, model=model)
        if stream:
            return await self._client.aio.models.generate_content_stream(**kwargs)
        else:
            return await self._client.aio.models.generate_content(**kwargs)

    def _chat_perform_args(
        self,
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional["SubmitInputArgs"] = None,
        *,
        model: Model,
    ) -> "SubmitInputArgs":
        from google.genai.types import (
            FunctionDeclaration,
            GenerateContentConfig,
            Schema,
            ToolConfig,
            ToolListUnion,
        )
        from google.genai.types import Tool as GoogleTool

        kwargs_full: "SubmitInputArgs" = {
            "model": model.name,
            "contents": cast("GoogleContent", self._google_contents(turns)),
            **(kwargs or {}),
        }

        config = kwargs_full.get("config")
        if config is None:
            config = GenerateContentConfig()
        elif isinstance(config, dict):
            config = GenerateContentConfig.model_construct(**config)
        else:
            # Copy so that tools/schema set below don't stick to a config the
            # caller reuses across requests. `tools` is copied shallowly
            # because it may hold a live MCP ClientSession, which can't be
            # deep-copied (mirrors the SDK's `deep_copy_config_except_tools`).
            caller_tools = config.tools
            config = config.model_copy(update={"tools": None}).model_copy(deep=True)
            if caller_tools is not None:
                config.tools = list(caller_tools)

        if config.system_instruction is None:
            if len(turns) > 0 and isinstance(turns[0], SystemTurn):
                config.system_instruction = turns[0].text

        if data_model:
            config.response_schema = data_model
            config.response_mime_type = "application/json"

        if tools:
            google_tools: ToolListUnion = []
            has_builtin_tool = False
            has_custom_tool = False
            for tool in tools.values():
                if isinstance(tool, ToolBuiltIn):
                    self.check_builtin_tool_support(tool)
                    has_builtin_tool = True
                else:
                    has_custom_tool = True

                if isinstance(tool, ToolWebSearch):
                    gtool = GoogleTool(google_search=tool.get_definition("google"))
                    google_tools.append(gtool)
                elif isinstance(tool, ToolWebFetch):
                    gtool = GoogleTool(url_context=tool.get_definition("google"))
                    google_tools.append(gtool)
                elif isinstance(tool, ToolBuiltIn):
                    gtool = GoogleTool.model_validate(tool.definition)
                    google_tools.append(gtool)
                else:
                    func = tool.schema["function"]
                    params = func.get("parameters")
                    gtool = GoogleTool(
                        function_declarations=[
                            FunctionDeclaration(
                                name=func["name"],
                                description=func.get("description"),
                                parameters=Schema.model_validate(
                                    _strip_additional_properties(params)
                                )
                                if params
                                else None,
                            )
                        ]
                    )
                    google_tools.append(gtool)

            if google_tools:
                config.tools = google_tools

            # Mixing built-in and custom tools requires an explicit opt-in on
            # Gemini 3+ models. `include_server_side_tool_invocations` is only
            # valid for the Gemini Developer API, not Vertex AI, which raises
            # a client-side error if it's set at all.
            if (
                has_builtin_tool
                and has_custom_tool
                and self.name == "Google/Gemini"
                and google_supports_mixed_tools(model.name)
            ):
                if config.tool_config is None:
                    config.tool_config = ToolConfig(
                        include_server_side_tool_invocations=True
                    )
                else:
                    config.tool_config.include_server_side_tool_invocations = True

        kwargs_full["config"] = config

        return kwargs_full

    def stream_content(self, chunk, completion, turns=()) -> list[Content]:
        candidates = getattr(chunk, "candidates", None)
        if not candidates:
            return []
        candidate = candidates[0]
        content = candidate.content
        part_contents: list[Content] = []
        if content is not None:
            parts = content.parts
            if parts:
                part = parts[0]
                text = getattr(part, "text", None)
                if text is not None:
                    if getattr(part, "thought", None):
                        part_contents.append(ContentThinkingDelta(thinking=text))
                    else:
                        part_contents.append(ContentText.model_construct(text=text))

        if not any(
            getattr(candidate, "finish_reason", None) is not None
            for candidate in candidates
        ):
            return part_contents
        if completion is None:
            return part_contents

        activity_contents: list[Content] = []
        citation_contents: list[Content] = []

        # URL context can arrive before later answer text. Rebuild annotations
        # from the merged completion so they cannot split a grounded span.
        for merged_candidate in completion.get("candidates") or []:
            grounding_metadata = merged_candidate.get("grounding_metadata")
            if grounding_metadata:
                citation_contents.extend(google_grounding_citations(grounding_metadata))
                activity_contents.extend(google_search_contents(grounding_metadata))
            url_context_metadata = merged_candidate.get("url_context_metadata")
            if url_context_metadata:
                activity_contents.extend(
                    google_url_context_contents(url_context_metadata)
                )

        return part_contents + citation_contents + activity_contents

    def stream_merge_chunks(self, completion, chunk):
        chunkd = chunk.model_dump()
        if completion is None:
            return cast("GenerateContentResponseDict", chunkd)
        return cast(
            "GenerateContentResponseDict",
            merge_dicts(completion, chunkd),  # type: ignore
        )

    def stream_turn(self, completion, has_data_model, turns=()):
        return self._as_turn(
            completion,
            has_data_model,
        )

    def value_turn(self, completion, has_data_model, turns=()):
        completion = cast("GenerateContentResponseDict", completion.model_dump())
        return self._as_turn(completion, has_data_model)

    def _usage_metadata(self, completion):
        if isinstance(completion, dict):
            # Currently value_turn() attached a dict completion
            from google.genai.types import GenerateContentResponseUsageMetadata

            return GenerateContentResponseUsageMetadata.model_validate(
                completion.get("usage_metadata") or {}
            )
        return completion.usage_metadata

    def value_tokens(self, completion):
        usage = self._usage_metadata(completion)
        if usage is None:
            return None
        cached = usage.cached_content_token_count or 0
        # Content fetched by built-in tools (URL context, search, ...) is
        # counted as input tokens, but reported separately from the prompt.
        return (
            (usage.prompt_token_count or 0)
            + (usage.tool_use_prompt_token_count or 0)
            - cached,
            (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0),
            usage.cached_content_token_count or 0,
        )

    def value_reasoning_tokens(self, completion):
        usage = self._usage_metadata(completion)
        if usage is None:
            return None
        return usage.thoughts_token_count

    def value_reasoning_level(self, kwargs):
        from google.genai.types import ThinkingConfig

        config = kwargs.get("config")
        if isinstance(config, dict):
            thinking = config.get("thinking_config")
        else:
            thinking = getattr(config, "thinking_config", None)
        if thinking is None:
            return None
        # Validating normalizes the level as the SDK does when sending it
        # (e.g. "low" is sent as "LOW").
        level = ThinkingConfig.model_validate(thinking).thinking_level
        return level.value if level is not None else None

    def token_count(
        self,
        turns: list[Turn],
        *,
        model: Model,
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
    ) -> int:
        kwargs = self._token_count_args(
            turns, model=model, tools=tools, data_model=data_model
        )
        res = self._client.models.count_tokens(**kwargs)
        return res.total_tokens or 0

    async def token_count_async(
        self,
        turns: list[Turn],
        *,
        model: Model,
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
    ) -> int:
        kwargs = self._token_count_args(
            turns, model=model, tools=tools, data_model=data_model
        )
        res = await self._client.aio.models.count_tokens(**kwargs)
        return res.total_tokens or 0

    def _token_count_args(
        self,
        turns: list[Turn],
        *,
        model: Model,
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
    ) -> dict[str, Any]:
        kwargs = self._chat_perform_args(
            turns=turns,
            tools=tools,
            data_model=data_model,
            model=model,
        )
        args_to_keep = ["model", "contents"]
        return {arg: kwargs[arg] for arg in args_to_keep if arg in kwargs}

    def _google_contents(self, turns: list[Turn]) -> list["GoogleContent"]:
        from google.genai.types import Content as GoogleContent

        contents: list["GoogleContent"] = []
        for turn in turns:
            if isinstance(turn, SystemTurn):
                continue  # System messages are handled separately
            elif isinstance(turn, UserTurn):
                parts = [self._as_part_type(c) for c in turn.contents]
                contents.append(GoogleContent(role=turn.role, parts=parts))
            elif isinstance(turn, AssistantTurn):
                # Google's grounding/url-context metadata has no corresponding
                # Part to send back, so none of it is replayable here.
                sendable = [
                    c
                    for c in turn.contents
                    if not isinstance(c, PROVIDER_ANNOTATION_TYPES)
                ]
                parts = [self._as_part_type(c) for c in sendable]
                contents.append(GoogleContent(role="model", parts=parts))
            else:
                raise ValueError(f"Unknown role {turn.role}")
        return contents

    def _as_part_type(self, content: Content) -> "Part":
        from google.genai.types import FunctionCall, FunctionResponse, Part

        if isinstance(content, ContentText):
            return Part.from_text(text=content.text)
        elif isinstance(content, ContentThinking):
            # Replay the thought (with its signature, if any) so multi-turn
            # conversations with thinking models don't 400 (#403).
            return Part(
                text=content.thinking,
                thought=True,
                thought_signature=(content.extra or {}).get("thought_signature"),  # type: ignore
            )
        elif isinstance(content, ContentJson):
            text = orjson.dumps(content.value).decode("utf-8")
            return Part.from_text(text=text)
        elif isinstance(content, ContentPDF):
            from google.genai.types import Blob

            data = ensure_bytes(content, "PDF")
            return Part(
                inline_data=Blob(
                    data=data,
                    mime_type="application/pdf",
                    # Not supported?
                    # display_name=content.filename,
                )
            )
        elif isinstance(content, ContentDocument):
            from google.genai.types import Blob

            if content.mime_type in BINARY_DOCUMENT_MIME_TYPES:
                raise ValueError(
                    f"Google (Gemini) doesn't support document content type "
                    f"'{content.mime_type}'. Convert the file to plain text "
                    "or PDF first (see content_pdf_file())."
                )
            data = ensure_bytes(content, "document")
            return Part(inline_data=Blob(data=data, mime_type=content.mime_type))
        elif isinstance(content, ContentImageInline) and content.data:
            return Part.from_bytes(
                data=base64.b64decode(content.data),
                mime_type=content.image_content_type,
            )
        elif isinstance(content, ContentAudio):
            from google.genai.types import Blob

            return Part(
                inline_data=Blob(
                    data=content.data,
                    mime_type=content.mime_type,
                )
            )
        elif isinstance(content, ContentImageRemote):
            raise NotImplementedError(
                "Remote images aren't supported by Google (Gemini). "
                "Consider downloading the image and using content_image_file() instead."
            )
        elif isinstance(content, ContentToolRequest):
            return Part(
                function_call=FunctionCall(
                    id=content.id if content.name != content.id else None,
                    name=content.name,
                    # Goes in a dict, so should come out as a dict
                    args=cast(dict[str, Any], content.arguments),
                ),
                thought_signature=content.extra.get("thought_signature"),  # type: ignore
            )
        elif isinstance(content, ContentToolResult):
            if content.error:
                resp = {"error": content.error}
            else:
                resp = {"result": content.get_model_value()}
            return Part(
                # TODO: seems function response parts might need role='tool'???
                # https://github.com/googleapis/python-genai/blame/c8cfef85c/README.md#L344
                function_response=FunctionResponse(
                    id=content.id if content.name != content.id else None,
                    name=content.name,
                    response=resp,
                )
            )
        elif isinstance(content, ContentUploaded):
            if content.provider != "google":
                raise ValueError(
                    f"This file was uploaded to provider '{content.provider}', "
                    "but is being used with Google. Re-upload it with a "
                    "ChatGoogle() chat."
                )
            return Part.from_uri(file_uri=content.id, mime_type=content.mime_type)
        raise ValueError(f"Unknown content type: {type(content)}")

    def _as_turn(
        self,
        message: "GenerateContentResponseDict",
        has_data_model: bool,
    ) -> AssistantTurn:
        from google.genai.types import FinishReason

        candidates = message.get("candidates")
        if not candidates:
            # A blocked prompt has no candidates; the reason is in prompt_feedback
            feedback = message.get("prompt_feedback")
            if not feedback or not feedback.get("block_reason"):
                return AssistantTurn("")
            if has_data_model:
                check_finish_reason("content_filter", "error")
            return AssistantTurn("", finish_reason="content_filter", completion=message)

        parts: list["PartDict"] = []
        finish_reason = None
        # Verified live (gemini-2.5-flash, gemini-3-flash-preview): a streamed
        # response carries grounding metadata on exactly one chunk -- the last --
        # with segment offsets absolute into the whole answer, and every candidate
        # carries `index=0`, so `merge_lists` collapses them into one candidate.
        # Collect per candidate anyway rather than first-wins, so a response that
        # doesn't follow that shape loses nothing.
        grounding_metadatas: list["GroundingMetadataDict"] = []
        url_context_metadatas: list["UrlContextMetadataDict"] = []
        for candidate in candidates:
            content = candidate.get("content")
            if content:
                parts.extend(content.get("parts") or {})
            finish = candidate.get("finish_reason")
            if finish:
                finish_reason = finish
            grounding_metadata = candidate.get("grounding_metadata")
            if grounding_metadata:
                grounding_metadatas.append(grounding_metadata)
            url_context_metadata = candidate.get("url_context_metadata")
            if url_context_metadata:
                url_context_metadatas.append(url_context_metadata)

        if isinstance(finish_reason, FinishReason):
            finish_reason = finish_reason.name
        finish_reason = normalize_finish_reason(finish_reason)
        if has_data_model:
            # Must precede the JSON parse below; see check_finish_reason().
            check_finish_reason(finish_reason, "error")

        # Text sent alongside a tool call is a preamble ("Let me check..."),
        # not the structured data, which arrives after the tool loop.
        has_tool_call = any(part.get("function_call") for part in parts)
        parse_json = has_data_model and not has_tool_call

        contents: list[Content] = []
        for part in parts:
            text = part.get("text")
            if text:
                if part.get("thought"):
                    thinking_extra: dict[str, object] = {}
                    thought_signature = part.get("thought_signature")
                    if thought_signature is not None:
                        thinking_extra["thought_signature"] = thought_signature
                    contents.append(
                        ContentThinking(thinking=text, extra=thinking_extra)
                    )
                elif parse_json:
                    contents.append(parse_structured_json(text))
                else:
                    contents.append(ContentText(text=text))
            function_call = part.get("function_call")
            if function_call:
                # Seems name is required but id is optional?
                name = function_call.get("name")
                if name:
                    extra: dict[str, object] = {}
                    thought_signature = part.get("thought_signature")
                    if thought_signature is not None:
                        extra["thought_signature"] = thought_signature
                    contents.append(
                        ContentToolRequest(
                            id=function_call.get("id") or name,
                            name=name,
                            arguments=function_call.get("args"),
                            extra=extra,
                        )
                    )
            function_response = part.get("function_response")
            if function_response:
                # Seems name is required but id is optional?
                name = function_response.get("name")
                if name:
                    contents.append(
                        ContentToolResult(
                            value=function_response.get("response"),
                            request=ContentToolRequest(
                                id=function_response.get("id") or name,
                                name=name,
                                # TODO: how to get the arguments?
                                arguments={},
                            ),
                        )
                    )
            inline_data = part.get("inline_data")
            if inline_data:
                mime_type = inline_data.get("mime_type")
                data = inline_data.get("data")
                if mime_type and data and mime_type in get_args(ImageContentTypes):
                    contents.append(
                        ContentImageInline(
                            data=data.decode("utf-8"),
                            image_content_type=cast(ImageContentTypes, mime_type),
                        )
                    )
                elif mime_type and data and mime_type.startswith("audio/"):
                    # TTS/native-audio output (e.g. "audio/pcm;rate=24000") --
                    # not one of the six formats content_audio_file() validates
                    # for input, but ContentAudio.mime_type is a plain str for
                    # exactly this reason.
                    contents.append(
                        ContentAudio(data=base64.b64decode(data), mime_type=mime_type)
                    )
                # Any other inline_data mime type (e.g. video) isn't modeled
                # yet -- skip it rather than mislabeling it as an image.

        search_contents = [
            c for gm in grounding_metadatas for c in google_search_contents(gm)
        ]
        citations = [
            c for gm in grounding_metadatas for c in google_grounding_citations(gm)
        ]
        url_ctx_contents = [
            c for uc in url_context_metadatas for c in google_url_context_contents(uc)
        ]
        # search request/results precede the text; citations follow it.
        contents = search_contents + contents + citations + url_ctx_contents

        if finish_reason == "success" and any(
            isinstance(x, ContentToolRequest) for x in contents
        ):
            finish_reason = "tool_use"

        return AssistantTurn(
            contents,
            finish_reason=finish_reason,
            completion=message,
        )

    def translate_model_params(self, params: StandardModelParams) -> "SubmitInputArgs":
        config: "GenerateContentConfigDict" = {}
        if "temperature" in params:
            config["temperature"] = params["temperature"]

        if "top_p" in params:
            config["top_p"] = params["top_p"]

        if "top_k" in params:
            config["top_k"] = params["top_k"]

        if "frequency_penalty" in params:
            config["frequency_penalty"] = params["frequency_penalty"]

        if "presence_penalty" in params:
            config["presence_penalty"] = params["presence_penalty"]

        if "seed" in params:
            config["seed"] = params["seed"]

        if "max_tokens" in params:
            config["max_output_tokens"] = params["max_tokens"]

        if "log_probs" in params:
            config["logprobs"] = params["log_probs"]

        if "stop_sequences" in params:
            config["stop_sequences"] = params["stop_sequences"]

        res: "SubmitInputArgs" = {"config": config}

        return res

    def supported_model_params(self) -> set[StandardModelParamNames]:
        return {
            "temperature",
            "top_p",
            "top_k",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "max_tokens",
            "log_probs",
            "stop_sequences",
        }

    def has_batch_support(self) -> bool:
        # Only the Gemini Developer API has a batch API today; Vertex AI's
        # batch API takes GCS bucket URIs instead of inline requests, which
        # is a different shape entirely.
        return self.name == "Google/Gemini"

    def batch_submit(
        self,
        conversations: list[list[Turn]],
        data_model: Optional[type[BaseModel]] = None,
        tools: Optional[dict[str, Tool | ToolBuiltIn]] = None,
        *,
        model: Model,
    ):
        from google.genai import types
        from google.genai.types import GenerateContentConfig

        requests: list["types.InlinedRequest"] = []
        for turns in conversations:
            kwargs = self._chat_perform_args(
                turns, tools or {}, data_model, model=model
            )
            contents = cast(types.ContentListUnion, kwargs.get("contents"))
            config = cast(Optional[GenerateContentConfig], kwargs.get("config"))
            requests.append(types.InlinedRequest(contents=contents, config=config))

        batch = self._client.batches.create(model=model.name, src=requests)
        # mode="json" is required, not cosmetic: reasoning-capable Gemini
        # models (e.g. gemini-3.6-flash) attach an opaque thought_signature
        # byte blob to every response part, not just tool-call parts, and
        # those bytes are not valid UTF-8. Plain model_dump() leaves them as
        # raw bytes, which crashes BatchState.model_dump_json() once this
        # dict is persisted to the batch state file. mode="json" base64-
        # encodes bytes fields, and model_validate() decodes them back
        # losslessly (verified against a real completed batch response).
        return batch.model_dump(mode="json")

    def batch_poll(self, batch):
        from google.genai import types

        batch = types.BatchJob.model_validate(batch)
        if batch.name is None:
            raise ValueError("Batch has no name")
        b = self._client.batches.get(name=batch.name)
        return b.model_dump(mode="json")

    def batch_status(self, batch) -> "BatchStatus":
        from google.genai import types

        batch = types.BatchJob.model_validate(batch)
        terminal_states = {
            types.JobState.JOB_STATE_SUCCEEDED,
            types.JobState.JOB_STATE_FAILED,
            types.JobState.JOB_STATE_CANCELLED,
            types.JobState.JOB_STATE_EXPIRED,
            types.JobState.JOB_STATE_PARTIALLY_SUCCEEDED,
        }

        stats = batch.completion_stats
        n_succeeded = (stats.successful_count or 0) if stats else 0
        n_failed = (stats.failed_count or 0) if stats else 0
        n_processing = (stats.incomplete_count or 0) if stats else 0

        return BatchStatus(
            working=batch.state not in terminal_states,
            n_processing=n_processing,
            n_succeeded=n_succeeded,
            n_failed=n_failed,
        )

    def batch_retrieve(self, batch):
        from google.genai import types

        batch = types.BatchJob.model_validate(batch)
        if batch.dest is None or batch.dest.inlined_responses is None:
            raise ValueError("Batch has no results")

        # No custom-id/index-based reordering needed here (unlike the
        # file-based batch_retrieve() in _provider_openai_generic.py and
        # _provider_anthropic.py): the SDK's inlined_responses are documented
        # to preserve input order.
        return [r.model_dump(mode="json") for r in batch.dest.inlined_responses]

    def batch_result_turn(self, result, has_data_model: bool = False):
        from google.genai import types

        result = types.InlinedResponse.model_validate(result)
        if result.error is not None:
            warnings.warn(f"Batch request failed: {result.error}")
            return None
        if result.response is None:
            warnings.warn("Batch request returned no response")
            return None

        completion = cast("GenerateContentResponseDict", result.response.model_dump())
        return self._as_turn(completion, has_data_model)

    def file_upload(
        self,
        file: "str | os.PathLike[str] | IO[bytes]",
        *,
        mime_type: Optional[str] = None,
    ) -> ContentUploaded:
        self._require_files_api()
        cfg: Optional["UploadFileConfigDict"] = (
            {"mime_type": mime_type} if mime_type else None
        )
        # google-genai types file-likes as io.IOBase; typing.IO[bytes] (our
        # public upload() contract, shared with the other providers) covers
        # the same runtime file-like objects.
        obj = self._client.files.upload(
            file=cast("str | os.PathLike[str] | io.IOBase", file), config=cfg
        )
        name = obj.name
        while name is not None and google_file_processing(obj):
            time.sleep(GOOGLE_FILE_POLL_SECONDS)
            obj = self._client.files.get(name=name)
        return google_uploaded(obj)

    async def file_upload_async(
        self,
        file: "str | os.PathLike[str] | IO[bytes]",
        *,
        mime_type: Optional[str] = None,
    ) -> ContentUploaded:
        self._require_files_api()
        cfg: Optional["UploadFileConfigDict"] = (
            {"mime_type": mime_type} if mime_type else None
        )
        obj = await self._client.aio.files.upload(
            file=cast("str | os.PathLike[str] | io.IOBase", file), config=cfg
        )
        name = obj.name
        while name is not None and google_file_processing(obj):
            await asyncio.sleep(GOOGLE_FILE_POLL_SECONDS)
            obj = await self._client.aio.files.get(name=name)
        return google_uploaded(obj)

    def file_list(self) -> list[FileMetadata]:
        self._require_files_api()
        return [google_meta(o) for o in self._client.files.list()]

    async def file_list_async(self) -> list[FileMetadata]:
        self._require_files_api()
        return [google_meta(o) async for o in await self._client.aio.files.list()]

    def file_get(self, id: str) -> FileMetadata:  # noqa: A002
        self._require_files_api()
        return google_meta(self._client.files.get(name=id))

    async def file_get_async(self, id: str) -> FileMetadata:  # noqa: A002
        self._require_files_api()
        return google_meta(await self._client.aio.files.get(name=id))

    def file_download(
        self,
        id: str,  # noqa: A002
        path: "str | os.PathLike[str] | None" = None,
    ) -> bytes:
        # Gemini's Files API only serves bytes back for model-GENERATED files
        # (e.g. Veo video output); files uploaded via file_upload() raise a
        # ClientError ("Only GENERATED files can be downloaded").
        self._require_files_api()
        return maybe_write(self._client.files.download(file=id), path)

    async def file_download_async(
        self,
        id: str,  # noqa: A002
        path: "str | os.PathLike[str] | None" = None,
    ) -> bytes:
        self._require_files_api()
        data = await self._client.aio.files.download(file=id)
        return maybe_write(data, path)

    def file_delete(self, id: str) -> None:  # noqa: A002
        self._require_files_api()
        self._client.files.delete(name=id)

    async def file_delete_async(self, id: str) -> None:  # noqa: A002
        self._require_files_api()
        await self._client.aio.files.delete(name=id)

    def _require_files_api(self) -> None:
        if getattr(self._client, "vertexai", False):
            raise NotImplementedError(
                "The Gemini Files API is not available on Vertex AI. Upload the "
                "file to a Cloud Storage bucket and reference it with "
                "ContentUploaded(id='gs://bucket/obj', mime_type=..., provider='google')."
            )


def google_search_contents(
    grounding_metadata: "GroundingMetadataDict | None",
) -> list[Content]:
    """Search requests + results from Google grounding metadata (no citations).

    One request per query: Gemini reports every query it issued in a flat
    `web_search_queries` list, so N queries means N searches happened. Results
    stay a single item because Gemini doesn't attribute grounding chunks back to
    the query that produced them.
    """
    if not grounding_metadata:
        return []
    out: list[Content] = []
    queries = grounding_metadata.get("web_search_queries") or []
    for query in queries:
        out.append(
            ContentToolRequestSearch(
                query=str(query),
                # The sibling queries are kept so a caller can tell which
                # searches were issued together.
                extra={"web_search_queries": list(queries)},
            )
        )
    display = [s for s in google_web_sources(grounding_metadata) if s is not None]
    if display:
        out.append(
            ContentToolResponseSearch(
                sources=display,
                extra={"grounding_metadata": grounding_metadata},
            )
        )
    return out


def google_web_sources(
    grounding_metadata: "GroundingMetadataDict",
) -> list[Optional[WebSource]]:
    """Sources by grounding-chunk index, `None` where a chunk has no URL.

    Positions are load-bearing: `grounding_supports` reference chunks by index.
    """
    out: list[Optional[WebSource]] = []
    for ch in grounding_metadata.get("grounding_chunks") or []:
        web = ch.get("web") or {}
        uri = web.get("uri")
        out.append(WebSource(url=uri, title=web.get("title")) if uri else None)
    return out


def google_grounding_citations(
    grounding_metadata: "GroundingMetadataDict | None",
) -> list[ContentCitation]:
    """ContentCitations (with answer-side grounded_span) from grounding metadata."""
    if not grounding_metadata:
        return []
    sources = google_web_sources(grounding_metadata)
    out: list[ContentCitation] = []
    for sup in grounding_metadata.get("grounding_supports") or []:
        grounded = (sup.get("segment") or {}).get("text")
        for idx in dict.fromkeys(sup.get("grounding_chunk_indices") or []):
            # Gemini has been observed referencing indices past the end of the
            # chunk list it sent, so the bounds check isn't just belt-and-braces.
            if not 0 <= idx < len(sources):
                continue
            src = sources[idx]
            # A chunk without a web URI (e.g. retrieved_context) still grounds
            # the span, so it becomes a citation with no `source`.
            out.append(
                ContentCitation(
                    source=src.model_copy() if src is not None else None,
                    grounded_span=grounded,
                    extra={"grounding_support": sup},
                )
            )
    return out


def google_url_context_contents(
    url_context_metadata: "UrlContextMetadataDict | None",
) -> list[Content]:
    """Build fetch request/result content from Google url_context_metadata."""
    if not url_context_metadata:
        return []
    out: list[Content] = []
    for meta in url_context_metadata.get("url_metadata") or []:
        url = meta.get("retrieved_url")
        if not url:
            continue
        out.append(ContentToolRequestFetch(url=url, extra={"url_metadata": meta}))
        out.append(
            ContentToolResponseFetch(
                url=url,
                status=normalize_retrieval_status(meta.get("url_retrieval_status")),
                # The native status (PAYWALL/UNSAFE/etc.) is preserved in `meta`.
                extra={"url_metadata": meta},
            )
        )
    return out


def normalize_retrieval_status(raw: object) -> Optional[Literal["success", "error"]]:
    """Map Google's UrlRetrievalStatus onto the normalized success/error/None.

    `UNSPECIFIED` carries no outcome, so it maps to `None`; every non-success
    status (ERROR/PAYWALL/UNSAFE) collapses to `"error"` (the finer-grained
    distinction stays in the content's `extra`).
    """
    if raw is None:
        return None
    value = getattr(raw, "value", raw)
    if value == "URL_RETRIEVAL_STATUS_SUCCESS":
        return "success"
    if value == "URL_RETRIEVAL_STATUS_UNSPECIFIED":
        return None
    return "error"


def ChatVertex(
    *,
    model: Optional[str | Model] = None,
    project: Optional[str] = None,
    location: Optional[str] = None,
    api_key: Optional[str] = None,
    system_prompt: Optional[str] = None,
    kwargs: Optional["ChatClientArgs"] = None,
) -> Chat["SubmitInputArgs", GenerateContentResponse]:
    """
    Chat with a Google Vertex AI model.

    Prerequisites
    -------------

    ::: {.callout-note}
    ## Python requirements

    `ChatGoogle` requires the `google-genai` package: `pip install "chatlas[vertex]"`.
    :::

    ::: {.callout-note}
    ## Credentials

    To use Google's models (i.e., Vertex AI), you'll need to sign up for an account
    with [Vertex AI](https://cloud.google.com/vertex-ai), then specify the appropriate
    model, project, and location.

    Vertex AI typically authenticates via Application Default Credentials (ADC).
    You can also pass a `google.auth.credentials.Credentials` object via `kwargs`:

    ```python
    import google.auth

    credentials, project = google.auth.default()
    chat = ChatVertex(
        project=project,
        location="us-central1",
        kwargs={"credentials": credentials},
    )
    ```
    :::

    Parameters
    ----------
    model
        The model to use for the chat. The default, None, will pick a reasonable
        default, and warn you about it. We strongly recommend explicitly choosing
        a model for all but the most casual use.
    project
        The Google Cloud project ID (e.g., "your-project-id"). If not provided, the
        GOOGLE_CLOUD_PROJECT environment variable will be used.
    location
        The Google Cloud location (e.g., "us-central1"). If not provided, the
        GOOGLE_CLOUD_LOCATION environment variable will be used.
    system_prompt
        A system prompt to set the behavior of the assistant.

    Returns
    -------
    Chat
        A Chat object.

    Examples
    --------

    ```python
    import os
    from chatlas import ChatVertex

    chat = ChatVertex(
        project="your-project-id",
        location="us-central1",
    )
    chat.chat("What is the capital of France?")
    ```
    """

    if kwargs is None:
        kwargs = {}

    kwargs["vertexai"] = True
    kwargs["project"] = project
    kwargs["location"] = location

    model = as_model(model, default="gemini-3.8-flash")

    return Chat(
        provider=GoogleProvider(
            api_key=api_key,
            name="Google/Vertex",
            kwargs=kwargs,
        ),
        model=model,
        system_prompt=system_prompt,
    )


GOOGLE_FILE_POLL_SECONDS = 0.5


def google_file_processing(obj: "GoogleFile") -> bool:
    return obj.state is not None and obj.state.value == "PROCESSING"


def google_uploaded(obj: "GoogleFile") -> ContentUploaded:
    if obj.state is not None and obj.state.value == "FAILED":
        detail = obj.error.message if obj.error else "no error detail given"
        raise ValueError(f"File {obj.name!r} failed to process: {detail}")

    if obj.uri is None:
        raise ValueError(
            f"File {obj.name!r} has no URI (state={obj.state}). Gemini returns a "
            "URI for every uploaded file -- including while it is still "
            "processing -- so this most likely means the upload didn't complete."
        )

    return ContentUploaded(
        id=obj.uri,
        mime_type=obj.mime_type or "application/octet-stream",
        provider="google",
        extra={
            "name": obj.name,
            "size_bytes": obj.size_bytes,
            "state": obj.state.value if obj.state else None,
        },
    )


def google_meta(obj: "GoogleFile") -> FileMetadata:
    # Prefer the full URI, since it's the only form `.chat()` accepts as a
    # reference. Fall back to the resource name so that listing still works for
    # files that never got one (e.g. a FAILED upload): `name` is a valid id for
    # the management calls, which is all such a file is good for anyway.
    id = obj.uri or obj.name  # noqa: A001
    if id is None:
        raise ValueError(f"Gemini returned a file with neither a URI nor a name: {obj}")

    return FileMetadata(
        id=id,
        filename=obj.display_name,
        mime_type=obj.mime_type,
        size_bytes=obj.size_bytes,
        created_at=obj.create_time,
        expires_at=obj.expiration_time,
        provider="google",
        extra=obj,
    )


def google_check_meta(meta: FileMetadata) -> None:
    # Raise if the file can't be referenced in a turn: Gemini only accepts an
    # ACTIVE file's full URI, not a PROCESSING/FAILED file or a `files/...`
    # resource name. Called by `FileMetadata.to_content()`.
    obj = meta.extra
    if obj is not None:
        from google.genai.types import File as GoogleFile

        if isinstance(obj, GoogleFile):
            if obj.state is not None and obj.state.value == "FAILED":
                detail = obj.error.message if obj.error else "no error detail given"
                raise ValueError(f"File {obj.name!r} failed to process: {detail}")
            if google_file_processing(obj):
                raise ValueError(
                    f"File {obj.name!r} is still PROCESSING -- Gemini only "
                    "accepts an ACTIVE file as input. Wait for processing to "
                    "finish, then re-fetch with `.files.get()`."
                )
    if not meta.id.startswith(("https://", "http://", "gs://")):
        raise ValueError(
            f"{meta.id!r} is a Files API resource name, not a file URI -- "
            "Gemini can't reference it in a turn."
        )


def google_supports_mixed_tools(model_name: str) -> bool:
    """
    Whether `model_name` supports combining custom (function-calling) tools with
    built-in (server-side) tools in the same request. Only Gemini 3+ models
    support this; older models reject the combination outright.
    """
    # `list_models()` surfaces IDs prefixed with "models/" (e.g.
    # "models/gemini-3.8-flash"), so strip that before matching.
    model_name = model_name.removeprefix("models/")
    return bool(re.match(r"^gemini-([3-9]|[0-9]{2,})", model_name))


def _strip_additional_properties(params: dict[str, Any]) -> dict[str, Any]:
    """
    Recursively remove additionalProperties from JSON schema.

    Google's API doesn't accept additionalProperties in tool schemas,
    so we strip it before passing to Schema.model_validate().
    """
    result = {k: v for k, v in params.items() if k != "additionalProperties"}

    if "properties" in result and isinstance(result["properties"], dict):
        result["properties"] = {
            k: _strip_additional_properties(v) if isinstance(v, dict) else v
            for k, v in result["properties"].items()
        }

    if "items" in result and isinstance(result["items"], dict):
        result["items"] = _strip_additional_properties(result["items"])

    return result
