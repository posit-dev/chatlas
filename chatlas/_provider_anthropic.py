from __future__ import annotations

import base64
import re
import warnings
from dataclasses import replace
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Literal,
    Optional,
    Sequence,
    TypeGuard,
    Union,
    cast,
    overload,
)

import httpx2
import orjson
from pydantic import BaseModel

from ._chat import Chat
from ._connect import connect_viewer_headers
from ._content import (
    PROVIDER_ANNOTATION_TYPES,
    Content,
    ContentCitation,
    ContentDocument,
    ContentImageInline,
    ContentImageRemote,
    ContentJson,
    ContentMCPListTools,
    ContentMCPToolRequest,
    ContentMCPToolResult,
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
    ProviderAnnotation,
    WebSource,
    check_image_content_type_supported,
    mcp_result_value,
)
from ._content_file import ensure_bytes, materialize_url_content
from ._files import FileMetadata, maybe_write, open_binary
from ._model import Model, StructuredOutputMode, as_model
from ._provider import (
    BatchStatus,
    ModelInfo,
    Provider,
    StandardModelParamNames,
    StandardModelParams,
    no_file_management,
)
from ._structured_output import (
    StructuredOutputLadder,
    fallback_instruction,
    supports_structured_outputs,
)
from ._tokens import get_price_info
from ._tools import Tool, ToolBuiltIn, basemodel_to_param_schema
from ._tools_builtin import ToolMCPConnector, ToolWebFetch, ToolWebSearch
from ._turn import (
    AssistantTurn,
    FinishReason,
    StructuredOutputError,
    SystemTurn,
    Turn,
    UserTurn,
    caller_stacklevel,
    check_finish_reason,
    parse_structured_json,
)
from ._utils import split_http_client_kwargs

if TYPE_CHECKING:
    import os
    from typing import IO

    from anthropic import APIStatusError
    from anthropic.types import (
        ContentBlock,
        Message,
        MessageParam,
        RawMessageStreamEvent,
        RedactedThinkingBlockParam,
        ServerToolUseBlock,
        TextBlock,
        ThinkingBlock,
        ThinkingBlockParam,
        ToolUnionParam,
        ToolUseBlock,
        WebFetchToolResultBlock,
        WebSearchToolResultBlock,
    )
    from anthropic.types.beta.beta_file_metadata import (
        BetaFileMetadata as AnthropicFileMetadata,
    )
    from anthropic.types.cache_control_ephemeral_param import CacheControlEphemeralParam
    from anthropic.types.document_block_param import DocumentBlockParam
    from anthropic.types.image_block_param import ImageBlockParam
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request as BatchRequest
    from anthropic.types.model_param import ModelParam
    from anthropic.types.output_config_param import OutputConfigParam
    from anthropic.types.text_block_param import TextBlockParam
    from anthropic.types.thinking_config_enabled_param import ThinkingConfigEnabledParam
    from anthropic.types.tool_result_block_param import ToolResultBlockParam
    from anthropic.types.tool_use_block_param import ToolUseBlockParam

    from .types.anthropic import ChatBedrockClientArgs, ChatClientArgs, SubmitInputArgs

    ContentBlockParam = Union[
        TextBlockParam,
        ImageBlockParam,
        ToolUseBlockParam,
        ToolResultBlockParam,
        DocumentBlockParam,
        ThinkingBlockParam,
        RedactedThinkingBlockParam,
    ]
else:
    Message = object
    RawMessageStreamEvent = object


ReasoningEffort = Literal["low", "medium", "high", "xhigh", "max"]


def reasoning_kwargs(
    reasoning: "int | ReasoningEffort | ThinkingConfigEnabledParam | None",
) -> "SubmitInputArgs":
    """Translate a `reasoning` argument into the `thinking` request arguments."""
    if isinstance(reasoning, str):
        output_config: "OutputConfigParam" = {"effort": reasoning}
        return {"thinking": {"type": "adaptive"}, "output_config": output_config}
    if isinstance(reasoning, int):
        return {"thinking": {"type": "enabled", "budget_tokens": reasoning}}
    if reasoning is not None:
        return {"thinking": reasoning}
    return {}


def ChatAnthropic(
    *,
    system_prompt: Optional[str] = None,
    model: "Optional[ModelParam | Model]" = None,
    max_tokens: int = 32000,
    reasoning: Optional["int | ReasoningEffort | ThinkingConfigEnabledParam"] = None,
    cache: Literal["5m", "1h", "none"] = "5m",
    structured_output_mode: StructuredOutputMode = "auto",
    api_key: Optional[str | Callable[[], str]] = None,
    kwargs: Optional["ChatClientArgs"] = None,
) -> Chat["SubmitInputArgs", Message]:
    """
    Chat with an Anthropic Claude model.

    [Anthropic](https://www.anthropic.com) provides a number of chat based
    models under the [Claude](https://www.anthropic.com/claude) moniker.

    Prerequisites
    -------------

    ::: {.callout-note}
    ## API key

    Note that a Claude Pro membership does not give you the ability to call
    models via the API. You will need to go to the [developer
    console](https://console.anthropic.com/account/keys) to sign up (and pay
    for) a developer account that will give you an API key that you can use with
    this package.
    :::

    ::: {.callout-note}
    ## Python requirements

    `ChatAnthropic` requires the `anthropic` package: `pip install "chatlas[anthropic]"`.
    :::

    Examples
    --------

    ```python
    import os
    from chatlas import ChatAnthropic

    chat = ChatAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    chat.chat("What is the capital of France?")
    ```

    Parameters
    ----------
    system_prompt
        A system prompt to set the behavior of the assistant.
    model
        The model to use for the chat. The default, None, will pick a reasonable
        default, and warn you about it. We strongly recommend explicitly
        choosing a model for all but the most casual use.
    max_tokens
        Maximum number of tokens to generate before stopping.
    reasoning
        Controls Claude's extended thinking. Pass a string effort level
        (`"low"`, `"medium"`, `"high"`, `"xhigh"`, or `"max"`) to enable
        adaptive thinking, where Claude decides how much to think based on the
        requested effort. Alternatively, pass an integer to set a fixed
        thinking budget (the number of tokens allocated to reasoning; must be
        ≥1024 and less than `max_tokens`). Fixed budgets are deprecated on
        Claude Opus 4.6 / Sonnet 4.6 and rejected by later models (including
        the default, Claude Sonnet 5), so use an effort level there. See [extended
        thinking](https://docs.claude.com/en/docs/build-with-claude/extended-thinking)
        for details.
    cache
        How long to cache inputs? Defaults to "5m" (five minutes).
        Set to "none" to disable caching or "1h" to cache for one hour.
        See the Caching section for details.
    structured_output_mode
        How to extract structured data (`data_model=`). `"auto"` (the default)
        uses Claude's native structured output, which streams, and falls back
        to a tool call when the model or the schema isn't supported (e.g., a
        recursive model, or many optional fields). `"native"` uses only native
        structured output; `"tool"` uses only the tool call, which doesn't
        stream.
    api_key
        The API key to use for authentication. You generally should not supply
        this directly, but instead set the `ANTHROPIC_API_KEY` environment
        variable. Can also be a function that returns the key, which is called
        before each request (useful for tokens that expire).
    kwargs
        Additional arguments to pass to the `anthropic.Anthropic()` client
        constructor. Note that the client defaults `base_url` to the
        `ANTHROPIC_BASE_URL` environment variable when it is set, so setting
        that variable is enough to route requests through a proxy or
        gateway.

    Returns
    -------
    Chat
        A Chat object.

    Note
    ----
    Pasting an API key into a chat constructor (e.g., `ChatAnthropic(api_key="...")`)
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
    ANTHROPIC_API_KEY=...
    ```

    ```python
    from chatlas import ChatAnthropic
    from dotenv import load_dotenv

    load_dotenv()
    chat = ChatAnthropic()
    chat.console()
    ```

    Another, more general, solution is to load your environment variables into the shell
    before starting Python (maybe in a `.bashrc`, `.zshrc`, etc. file):

    ```shell
    export ANTHROPIC_API_KEY=...
    ```

    Caching
    -------

    Reusing a long prompt can save money because cache reads cost less than
    ordinary input. Claude charges 1.25 times the input rate for five-minute
    cache writes and twice the input rate for one-hour writes.

    Use `chat.get_tokens()` to see cache reads and `chat.get_cost()` to
    estimate the cost. See
    [Anthropic's prompt caching guide](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
    for minimum prompt lengths and pricing.
    """

    model = as_model(model, default="claude-sonnet-5-5")
    if structured_output_mode != "auto":
        model = replace(model, structured_output_mode=structured_output_mode)

    kwargs_chat = reasoning_kwargs(reasoning)

    return Chat(
        provider=AnthropicProvider(
            api_key=api_key,
            max_tokens=max_tokens,
            cache=cache,
            kwargs=kwargs,
        ),
        model=model,
        system_prompt=system_prompt,
        kwargs_chat=kwargs_chat,
    )


# https://docs.anthropic.com/en/api/handling-stop-reasons
_ANTHROPIC_FINISH_REASON_MAP: dict[str, FinishReason] = {
    "end_turn": "success",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "model_context_window_exceeded": "context_window",
    "stop_sequence": "stop_sequence",
    "refusal": "content_filter",
}


def normalize_finish_reason(reason: str | None) -> str | None:
    if reason is None:
        return None
    return _ANTHROPIC_FINISH_REASON_MAP.get(reason, reason)


def serving_model(completion: Message) -> str:
    """
    The model that actually served the response.

    A server-side refusal fallback
    (https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback)
    can route a request to a different model than the one requested.
    `completion.model` is unreliable for a mid-response fallback in a stream
    (it keeps the requested model named at `message_start`), so prefer the
    last `fallback` content block's `to.model`.
    """
    served_model = None
    for content in completion.content:
        if getattr(content, "type", None) == "fallback":
            to = getattr(content, "to", None)
            if isinstance(to, dict) and "model" in to:
                served_model = to["model"]
    return served_model or completion.model


def error_message(e: "APIStatusError") -> str:
    # `api_message` (the API's own message) is new in anthropic 2.x.
    return getattr(e, "api_message", None) or e.message


def add_nonstreaming_timeout(
    kwargs: "SubmitInputArgs", client_timeout: float | httpx2.Timeout | None
) -> None:
    """
    The `anthropic` SDK refuses non-streaming requests whose `max_tokens` could
    exceed its 10-minute timeout (anything over ~21k, including our default).
    An explicit timeout skips that check. Streaming requests are left alone so
    they keep the SDK's idle timeout.
    """
    if kwargs.get("stream") or "timeout" in kwargs:
        return
    kwargs["timeout"] = client_timeout


class AnthropicProvider(
    Provider[Message, RawMessageStreamEvent, Message, "SubmitInputArgs"]
):
    supported_builtin_tools = (ToolWebSearch, ToolWebFetch, ToolMCPConnector)

    def __init__(
        self,
        *,
        max_tokens: int = 32000,
        api_key: Optional[str | Callable[[], str]] = None,
        name: str = "Anthropic",
        cache: Literal["5m", "1h", "none"] = "5m",
        kwargs: Optional["ChatClientArgs"] = None,
    ):
        super().__init__(name=name)
        try:
            from anthropic import Anthropic, AsyncAnthropic
            from anthropic.lib.credentials import AccessToken
        except ImportError:
            raise ImportError(
                "`ChatAnthropic()` requires the `anthropic` package. "
                "You can install it with 'pip install anthropic'."
            )
        self._max_tokens = max_tokens
        self._cache: Literal["5m", "1h", "none"] = cache
        # Unlike Converse, only Claude names known to support native output
        # start there, since an Anthropic-compatible endpoint may ignore it.
        self._structured_output = StructuredOutputLadder(
            starts_native=supports_structured_outputs
        )

        kwargs_full: "ChatClientArgs" = {
            "api_key": None if callable(api_key) else api_key,
            **(kwargs or {}),
        }

        if callable(api_key):

            def credentials(*, force_refresh: bool = False) -> AccessToken:
                # An `expires_at` of 0 makes the SDK ask again for each request.
                return AccessToken(token=api_key(), expires_at=0)

            kwargs_full["credentials"] = credentials

        sync_kwargs, async_kwargs = split_http_client_kwargs(kwargs_full)

        # TODO: worth bringing in sync types?
        self._client = Anthropic(**sync_kwargs)  # type: ignore
        self._async_client = AsyncAnthropic(**async_kwargs)
        self._base_url = str(self._client.base_url)

    def close(self) -> None:
        self._client.close()

    async def close_async(self) -> None:
        self.close()
        await self._async_client.close()

    def list_models(self):
        models = self._client.models.list()

        res: list[ModelInfo] = []
        for m in models:
            pricing = get_price_info(self.name, m.id) or {}
            info: ModelInfo = {
                "id": m.id,
                "name": m.display_name,
                "created_at": m.created_at.date(),
                "input": pricing.get("input"),
                "output": pricing.get("output"),
                "cached_input": pricing.get("cached_input"),
                "max_context_length": m.max_input_tokens,
            }
            res.append(info)

        # Sort list by created_by field (more recent first)
        res.sort(
            key=lambda x: x.get("created_at", 0),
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
        from anthropic import BadRequestError

        while True:
            rung = self._structured_output.rung(model, data_model)
            args = self._chat_perform_args(
                stream, turns, tools, data_model, kwargs, model=model
            )
            add_nonstreaming_timeout(args, self._client.timeout)
            try:
                return self._client.messages.create(**args)  # type: ignore
            except BadRequestError as e:
                if not self._structured_output.fall_back(
                    rung, model, data_model, error_message(e)
                ):
                    raise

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
        from anthropic import BadRequestError

        while True:
            rung = self._structured_output.rung(model, data_model)
            args = self._chat_perform_args(
                stream, turns, tools, data_model, kwargs, model=model
            )
            add_nonstreaming_timeout(args, self._async_client.timeout)
            try:
                return await self._async_client.messages.create(**args)  # type: ignore
            except BadRequestError as e:
                if not self._structured_output.fall_back(
                    rung, model, data_model, error_message(e)
                ):
                    raise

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
        tool_schemas = [self._anthropic_tool_schema(tool) for tool in tools.values()]

        rung = self._structured_output.rung(model, data_model)

        if data_model is not None and rung == "native":
            from anthropic import transform_schema

            output_config: "OutputConfigParam" = {
                "format": {
                    "type": "json_schema",
                    "schema": transform_schema(data_model),
                },
            }
            # Preserve adaptive-thinking effort set via the `reasoning` param,
            # since this output_config otherwise overwrites the one in kwargs.
            kwargs_output_config = (kwargs or {}).get("output_config")
            if isinstance(kwargs_output_config, dict):
                effort = kwargs_output_config.get("effort")
                if effort is not None:
                    output_config["effort"] = effort
        elif data_model is not None:
            data_model_tool = self.create_data_model_tool(data_model)
            tool_schemas.append(self._anthropic_tool_schema(data_model_tool))

        kwargs_full: "SubmitInputArgs" = {
            "stream": stream,
            "messages": self._as_message_params(turns),
            "model": model.name,
            "max_tokens": self._max_tokens,
            "tools": tool_schemas,
            **(kwargs or {}),
        }

        if data_model is not None and rung == "native":
            kwargs_full["output_config"] = output_config  # type: ignore[reportPossiblyUnbound]
        elif rung == "forced_tool":
            kwargs_full["tool_choice"] = {
                "type": "tool",
                "name": data_model_tool.name,  # type: ignore[reportPossiblyUnbound]
            }

        if "system" not in kwargs_full:
            if len(turns) > 0 and isinstance(turns[0], SystemTurn):
                sys_param: "TextBlockParam" = {
                    "type": "text",
                    "text": turns[0].text,
                }
                if self._cache_control():
                    sys_param["cache_control"] = self._cache_control()
                kwargs_full["system"] = [sys_param]

        if rung == "unforced_tool":
            kwargs_full.pop("tool_choice", None)
            system = kwargs_full.get("system") or []
            if isinstance(system, str):
                system = [cast("TextBlockParam", {"type": "text", "text": system})]
            instruction: "TextBlockParam" = {
                "type": "text",
                "text": fallback_instruction("_structured_tool_call"),
            }
            kwargs_full["system"] = [*system, instruction]

        connectors = [x for x in tools.values() if isinstance(x, ToolMCPConnector)]
        if connectors:
            extra_body = dict(
                cast("dict[str, Any]", kwargs_full.get("extra_body") or {})
            )
            extra_body["mcp_servers"] = [
                *extra_body.get("mcp_servers", []),
                *(x.anthropic_server() for x in connectors),
            ]
            kwargs_full["extra_body"] = extra_body

        betas: list[str] = []
        if has_uploaded(turns):
            betas.append("files-api-2025-04-14")
        # The header is also required to send earlier MCP calls
        if connectors or any(anthropic_mcp_call_ids(turn) for turn in turns):
            betas.append("mcp-client-2025-11-20")
        if betas:
            headers = dict(kwargs_full.get("extra_headers") or {})
            # A header on the request replaces the client's, so include both
            existing = pop_betas(dict(self._client.default_headers))
            existing.extend(pop_betas(headers))
            headers["anthropic-beta"] = join_betas(*existing, *betas)
            kwargs_full["extra_headers"] = headers

        viewer_headers = connect_viewer_headers(str(self._client.base_url))
        if viewer_headers:
            headers = dict(kwargs_full.get("extra_headers") or {})
            headers.update(viewer_headers)
            kwargs_full["extra_headers"] = headers

        return kwargs_full

    def structured_output_tool(
        self, data_model: type[BaseModel], model: Model
    ) -> "Tool | None":
        if self._structured_output.rung(model, data_model) == "native":
            return None
        return self.create_data_model_tool(data_model)

    @staticmethod
    def create_data_model_tool(
        data_model: type[BaseModel], name: str = "_structured_tool_call"
    ) -> Tool:
        def _structured_tool_call(**kwargs: Any):
            """Extract structured data"""
            pass

        data_model_tool = Tool.from_func(_structured_tool_call, name=name)

        data_model_schema = basemodel_to_param_schema(data_model)

        # Extract $defs from the nested schema and place at top level
        # JSON Schema $ref pointers like "#/$defs/..." need $defs at the root
        defs = data_model_schema.pop("$defs", None)

        params: dict[str, Any] = {
            "type": "object",
            "properties": {
                "data": data_model_schema,
            },
        }
        if defs:
            params["$defs"] = defs

        data_model_tool.schema["function"]["parameters"] = params

        return data_model_tool

    def stream_content(self, chunk, completion, turns=()) -> list[Content]:
        if chunk.type == "content_block_delta":
            if chunk.delta.type == "text_delta":
                return [ContentText.model_construct(text=chunk.delta.text)]
            if chunk.delta.type == "thinking_delta":
                return [ContentThinkingDelta(thinking=chunk.delta.thinking)]
            return []
        if chunk.type == "content_block_start":
            block = chunk.content_block
            if block.type == "web_search_tool_result":
                return [anthropic_search_result(block)]
            if block.type == "web_fetch_tool_result":
                return [anthropic_fetch_result(block)]
            return []
        if chunk.type == "content_block_stop":
            # By now `stream_merge_chunks` has accumulated this block's text,
            # citations, and (for server tool use) input JSON onto `completion`,
            # so the same helpers as the final-turn path can read it off there.
            if completion is None or chunk.index >= len(completion.content):
                return []
            block = completion.content[chunk.index]
            if block.type == "text":
                # list() widens list[ContentCitation] to the list[Content] return
                return list(
                    anthropic_citations(
                        block,
                        fetch_sources=anthropic_document_sources(
                            turns, completion.content
                        ),
                    )
                )
            if block.type == "server_tool_use":
                request = anthropic_server_tool_request(block)
                return [request] if request is not None else []
            mcp_content = anthropic_mcp_content(block, completion.content)
            return [mcp_content] if mcp_content is not None else []
        return []

    def stream_merge_chunks(self, completion, chunk):
        if chunk.type == "message_start":
            return chunk.message
        completion = cast("Message", completion)

        if chunk.type == "content_block_start":
            completion.content.append(chunk.content_block)
        elif chunk.type == "content_block_delta":
            this_content = completion.content[chunk.index]
            if chunk.delta.type == "text_delta":
                this_content = cast("TextBlock", this_content)
                this_content.text += chunk.delta.text
            elif chunk.delta.type == "input_json_delta":
                this_content = cast("ToolUseBlock", this_content)
                json_delta = chunk.delta.partial_json
                # For some reason Anthropic recently changed .input's type from
                # object to dict, but it doesn't seem to contain anything
                # useful. Maybe there is a better way to get at this streaming info,
                # but for now, we'll just accumulate the JSON string delta.
                if not isinstance(this_content.input, str):
                    this_content.input = ""  # type: ignore
                this_content.input += json_delta  # type: ignore
            elif chunk.delta.type == "thinking_delta":
                this_content = cast("ThinkingBlock", this_content)
                this_content.thinking += chunk.delta.thinking
            elif chunk.delta.type == "signature_delta":
                this_content = cast("ThinkingBlock", this_content)
                this_content.signature += chunk.delta.signature
            elif chunk.delta.type == "citations_delta":
                # https://docs.claude.com/en/docs/build-with-claude/citations#streaming-support
                # Accumulate citations on the content block. Anthropic sends
                # `citations: []` on blocks that will carry citations, but the
                # field is omitted (hence None) on plain text blocks.
                if this_content.type == "text":
                    if this_content.citations is None:
                        this_content.citations = []
                    this_content.citations.append(chunk.delta.citation)
        elif chunk.type == "content_block_stop":
            this_content = completion.content[chunk.index]
            if is_tool_use_block(this_content) and isinstance(this_content.input, str):
                # Input that doesn't parse stays a string for `_as_turn()`, which
                # first checks the finish reason (e.g. a `max_tokens` cutoff).
                try:
                    this_content.input = orjson.loads(this_content.input or "{}")
                except orjson.JSONDecodeError:
                    pass
        elif chunk.type == "message_delta":
            completion.stop_reason = chunk.delta.stop_reason
            completion.stop_sequence = chunk.delta.stop_sequence
            completion.usage.output_tokens = chunk.usage.output_tokens
            # Usage on message_delta is cumulative and, with server tools, can
            # exceed message_start's input and cache counts. Fields are omitted
            # when not applicable, in which case message_start's value stands.
            if chunk.usage.input_tokens is not None:
                completion.usage.input_tokens = chunk.usage.input_tokens
            if chunk.usage.cache_creation_input_tokens is not None:
                completion.usage.cache_creation_input_tokens = (
                    chunk.usage.cache_creation_input_tokens
                )
            if chunk.usage.cache_read_input_tokens is not None:
                completion.usage.cache_read_input_tokens = (
                    chunk.usage.cache_read_input_tokens
                )
            if chunk.usage.server_tool_use is not None:
                completion.usage.server_tool_use = chunk.usage.server_tool_use

        return completion

    def stream_turn(self, completion, has_data_model, turns=()):
        return self._as_turn(completion, has_data_model, turns)

    def value_turn(self, completion, has_data_model, turns=()):
        return self._as_turn(completion, has_data_model, turns)

    def value_tokens(self, completion):
        usage = completion.usage
        return (
            usage.input_tokens + (usage.cache_creation_input_tokens or 0),
            usage.output_tokens,
            usage.cache_read_input_tokens or 0,
        )

    def value_reasoning_level(self, kwargs):
        output_config = kwargs.get("output_config")
        if not isinstance(output_config, dict):
            return None
        return output_config.get("effort")

    def value_cost(
        self,
        completion,
        tokens: tuple[int, int, int] | None = None,
        *,
        model: Model,
    ) -> float | None:
        """
        Compute the cost for a completion, pricing a refusal fallback at the
        serving model's rate rather than the requested model's.
        """
        from ._tokens import get_token_cost

        if tokens is None:
            tokens = self.value_tokens(completion)
        if tokens is None:
            return None

        if completion is None:
            return get_token_cost(self.name, model.name, tokens)

        # Cache writes are billed at 125% of the input rate (5m TTL) or 200%
        # (1h TTL), but `tokens` counts them at 100%.
        # https://docs.claude.com/en/docs/build-with-claude/prompt-caching
        writes = completion.usage.cache_creation_input_tokens or 0
        details = completion.usage.cache_creation
        if details is not None:
            # During streaming only the total is updated. Server tools always
            # add 5-minute writes, so the initial 1-hour count still holds.
            writes_1h = details.ephemeral_1h_input_tokens
        else:
            writes_1h = writes if self._cache == "1h" else 0
        premium = writes_1h + (writes - writes_1h) * 0.25
        # Bedrock returns a bare Claude name, omitting the region and provider
        # prefixes that determine the price of the requested model.
        price_model = (
            model.name if self.name == "AWS/Bedrock" else serving_model(completion)
        )
        return get_token_cost(self.name, price_model, tokens, premium=premium)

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
        res = self._client.messages.count_tokens(**kwargs)
        return res.input_tokens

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
        res = await self._async_client.messages.count_tokens(**kwargs)
        return res.input_tokens

    def _token_count_args(
        self,
        turns: list[Turn],
        *,
        model: Model,
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
    ) -> dict[str, Any]:
        counted = {
            k: v for k, v in tools.items() if not isinstance(v, ToolMCPConnector)
        }
        if len(counted) < len(tools):
            warnings.warn(
                "Anthropic can't count the tokens used by MCP connector tools, so "
                "the count doesn't include them.",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
        kwargs = self._chat_perform_args(
            stream=False,
            turns=turns,
            tools=counted,
            data_model=data_model,
            model=model,
        )

        args_to_keep = [
            "messages",
            "model",
            "system",
            "tools",
            "tool_choice",
            "extra_headers",
        ]

        return {arg: kwargs[arg] for arg in args_to_keep if arg in kwargs}

    def translate_model_params(self, params: StandardModelParams) -> "SubmitInputArgs":
        res: "SubmitInputArgs" = {}

        # anthropic>=1.0 removed these sampling parameters from the request
        # schema; Claude 4.7 and later reject non-default values with a 400.
        # Forward them via `extra_body` so older models that still honor them
        # keep working.
        removed = [p for p in ("temperature", "top_p", "top_k") if p in params]
        if removed:
            warnings.warn(
                f"The {', '.join(removed)} sampling parameter(s) are deprecated by "
                "Anthropic: Claude 4.7 and later models return a 400 error when they "
                "are set to a non-default value, and API version 2026-10-21 removes "
                "them for every model "
                "(https://platform.claude.com/docs/en/about-claude/model-deprecations). "
                "They are forwarded via `extra_body` for older models that still "
                "honor them; this forwarding is deprecated and will be removed in a "
                "future release.",
                DeprecationWarning,
                stacklevel=2,
            )
            extra_body: dict[str, Any] = {}
            if "temperature" in params:
                extra_body["temperature"] = params["temperature"]
            if "top_p" in params:
                extra_body["top_p"] = params["top_p"]
            if "top_k" in params:
                extra_body["top_k"] = params["top_k"]
            res["extra_body"] = extra_body

        if "max_tokens" in params:
            res["max_tokens"] = params["max_tokens"]

        if "stop_sequences" in params:
            res["stop_sequences"] = params["stop_sequences"]

        return res

    def supported_model_params(self) -> set[StandardModelParamNames]:
        return {
            "temperature",
            "top_p",
            "top_k",
            "max_tokens",
            "stop_sequences",
        }

    def file_upload(
        self,
        file: "str | os.PathLike[str] | IO[bytes]",
        *,
        mime_type: Optional[str] = None,
    ) -> ContentUploaded:
        with open_binary(file) as f:
            obj = self._client.beta.files.upload(file=f)
        return anthropic_uploaded(obj, mime_type)

    async def file_upload_async(
        self,
        file: "str | os.PathLike[str] | IO[bytes]",
        *,
        mime_type: Optional[str] = None,
    ) -> ContentUploaded:
        with open_binary(file) as f:
            obj = await self._async_client.beta.files.upload(file=f)
        return anthropic_uploaded(obj, mime_type)

    def file_list(self) -> list[FileMetadata]:
        return [anthropic_meta(o) for o in self._client.beta.files.list()]

    async def file_list_async(self) -> list[FileMetadata]:
        page = await self._async_client.beta.files.list()
        return [anthropic_meta(o) async for o in page]

    def file_get(self, id: str) -> FileMetadata:  # noqa: A002
        return anthropic_meta(self._client.beta.files.retrieve_metadata(id))

    async def file_get_async(self, id: str) -> FileMetadata:  # noqa: A002
        return anthropic_meta(await self._async_client.beta.files.retrieve_metadata(id))

    def file_download(
        self,
        id: str,  # noqa: A002
        path: "str | os.PathLike[str] | None" = None,
    ) -> bytes:
        data = self._client.beta.files.download(id).read()
        return maybe_write(data, path)

    async def file_download_async(
        self,
        id: str,  # noqa: A002
        path: "str | os.PathLike[str] | None" = None,
    ) -> bytes:
        resp = await self._async_client.beta.files.download(id)
        return maybe_write(await resp.read(), path)

    def file_delete(self, id: str) -> None:  # noqa: A002
        self._client.beta.files.delete(id)

    async def file_delete_async(self, id: str) -> None:  # noqa: A002
        await self._async_client.beta.files.delete(id)

    def _as_message_params(self, turns: Sequence[Turn]) -> list["MessageParam"]:
        messages: list["MessageParam"] = []
        for i, turn in enumerate(turns):
            if isinstance(turn, SystemTurn):
                continue  # system prompt passed as separate arg
            if not isinstance(turn, (UserTurn, AssistantTurn)):
                raise ValueError(f"Unknown role {turn.role}")

            mcp_call_ids = anthropic_mcp_call_ids(turn)
            content: list[ContentBlockParam] = [
                self._as_content_block(self._as_replayable_content(c))
                for c in turn.contents
                if anthropic_sendable(c, mcp_call_ids)
            ]

            # An assistant turn with no content can't simply be dropped:
            # doing so could produce two consecutive user messages,
            # violating the API's user/assistant alternation requirement.
            # Send a placeholder instead (the API also requires all
            # messages to have non-empty content).
            if turn.role == "assistant" and len(content) == 0:
                content = [
                    cast("TextBlockParam", {"type": "text", "text": "[empty string]"})
                ]

            # Add cache control to the last content block in the last turn
            # https://docs.claude.com/en/docs/build-with-claude/prompt-caching#how-automatic-prefix-checking-works
            is_last_turn = i == len(turns) - 1
            if self._cache_control() and is_last_turn and len(content) > 0:
                # Thinking blocks (redacted or not) don't support cache_control
                if content[-1].get("type") not in ("thinking", "redacted_thinking"):
                    content[-1]["cache_control"] = self._cache_control()  # type: ignore

            role: Literal["user", "assistant"] = (
                "user" if isinstance(turn, UserTurn) else "assistant"
            )
            messages.append(cast("MessageParam", {"role": role, "content": content}))
        return messages

    @staticmethod
    def _as_replayable_content(content: Content) -> Content:
        if isinstance(content, ContentThinking):
            extra = content.extra or {}
            # Unsigned, but the API requires redacted thinking back unchanged
            if "redacted_data" in extra:
                return content
            # The API rejects unsigned thinking blocks, so replay them as text
            if not extra.get("signature"):
                return ContentText(text=str(content))
        return content

    @staticmethod
    def _as_content_block(content: Content) -> "ContentBlockParam":
        if isinstance(content, ContentText):
            return {"text": content.text, "type": "text"}
        elif isinstance(content, ContentJson):
            text = orjson.dumps(content.value).decode("utf-8")
            return {"text": text, "type": "text"}
        elif isinstance(content, ContentPDF):
            if content.url is not None:
                return {
                    "type": "document",
                    "source": {"type": "url", "url": content.url},
                }
            data = ensure_bytes(content, "PDF")
            return {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": base64.b64encode(data).decode("utf-8"),
                },
            }
        elif isinstance(content, ContentDocument):
            if not is_anthropic_text_document(content.mime_type):
                raise ValueError(
                    f"Anthropic doesn't support document content type "
                    f"'{content.mime_type}'. Convert the file to plain text "
                    "or PDF first (see content_pdf_file())."
                )
            data = ensure_bytes(content, "document")
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError as e:
                raise ValueError(
                    "Anthropic requires document content to be UTF-8 text, "
                    f"but '{content.filename}' ({content.mime_type}) could "
                    f"not be decoded: {e}. Convert the file to plain text or "
                    "PDF first (see content_pdf_file())."
                ) from e
            return {
                "type": "document",
                # Coercing to `text/plain` loses the real MIME type, so `title`
                # is the only thing left telling the model what it's looking at
                # (and how to refer to it in a multi-document prompt).
                "title": content.filename,
                "source": {
                    "type": "text",
                    "media_type": "text/plain",
                    "data": text,
                },
            }
        elif isinstance(content, ContentImageInline):
            media_type = check_image_content_type_supported(
                "Anthropic", content.image_content_type
            )
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": content.data or "",
                },
            }
        elif isinstance(content, ContentImageRemote):
            return {
                "type": "image",
                "source": {
                    "type": "url",
                    "url": content.url,
                },
            }
        elif isinstance(content, (ContentMCPToolRequest, ContentMCPToolResult)):
            # Copied since `cache_control` may be added to the block
            return cast("ContentBlockParam", dict(content.extra))
        elif isinstance(content, ContentToolRequest):
            return {
                "type": "tool_use",
                "id": content.id,
                "name": content.name,
                "input": cast(dict, content.arguments),
            }
        elif isinstance(content, ContentToolResult):
            res: ToolResultBlockParam = {
                "type": "tool_result",
                "tool_use_id": content.id,
                "is_error": content.error is not None,
                # Anthropic supports non-text contents like ImageBlockParam
                "content": content.get_model_value(),  # type: ignore
            }

            return res
        elif isinstance(content, ContentThinking):
            extra = content.extra or {}
            if "redacted_data" in extra:
                return {"type": "redacted_thinking", "data": extra["redacted_data"]}
            return {
                "type": "thinking",
                "thinking": content.thinking,
                "signature": extra.get("signature", ""),
            }
        elif isinstance(
            content,
            (
                ContentToolRequestSearch,
                ContentToolResponseSearch,
                ContentToolRequestFetch,
                ContentToolResponseFetch,
            ),
        ):
            # extra contains the full original content block param
            return cast("ContentBlockParam", content.extra)
        elif isinstance(content, ContentUploaded):
            if content.provider != "anthropic":
                raise ValueError(
                    f"This file was uploaded to provider '{content.provider}', "
                    "but is being used with Anthropic. Re-upload it with a "
                    "ChatAnthropic() chat."
                )
            # The stable ImageBlockParam/DocumentBlockParam types don't yet
            # model a file-reference source (only the beta types do), but the
            # standard /v1/messages endpoint accepts this shape when the
            # `anthropic-beta: files-api-2025-04-14` header is set (verified
            # against the live API).
            source = {"type": "file", "file_id": content.id}
            if content.mime_type.startswith("image/"):
                return cast("ContentBlockParam", {"type": "image", "source": source})
            return cast("ContentBlockParam", {"type": "document", "source": source})

        raise ValueError(f"Unknown content type: {type(content)}")

    def _anthropic_tool_schema(self, tool: "Tool | ToolBuiltIn") -> "ToolUnionParam":
        if isinstance(tool, ToolBuiltIn):
            self.check_builtin_tool_support(tool)

        if isinstance(tool, ToolWebSearch):
            return tool.get_definition("anthropic")
        if isinstance(tool, ToolWebFetch):
            # N.B. seems the return type here (BetaWebFetchTool20250910Param) is
            # not a member of ToolUnionParam since it's still in beta?
            return tool.get_definition("anthropic")  # type: ignore
        if isinstance(tool, ToolMCPConnector):
            # Also in beta, so not a member of ToolUnionParam
            return cast("ToolUnionParam", tool.get_definition("anthropic"))
        if isinstance(tool, ToolBuiltIn):
            return tool.definition  # type: ignore

        fn = tool.schema["function"]
        name = fn["name"]

        res: "ToolUnionParam" = {
            "name": name,
            "input_schema": {
                "type": "object",
            },
        }

        if "description" in fn:
            res["description"] = fn["description"]

        if "parameters" in fn:
            res["input_schema"] = {
                "type": "object",
                **fn["parameters"],
            }

        return res

    def _as_turn(
        self,
        completion: Message,
        has_data_model=False,
        turns: Sequence[Turn] = (),
    ) -> AssistantTurn:
        finish_reason = normalize_finish_reason(completion.stop_reason)
        if has_data_model:
            # Must precede the JSON parse below; see check_finish_reason().
            check_finish_reason(finish_reason, "error")

        contents = []
        fetch_sources = anthropic_document_sources(turns, completion.content)

        # Detect which structured output approach was used:
        # - Old approach: has a _structured_tool_call tool_use block
        # - New approach: has_data_model=True but no _structured_tool_call (JSON in text)
        uses_old_tool_approach = has_data_model and any(
            c.type == "tool_use" and c.name == "_structured_tool_call"
            for c in completion.content
        )
        # Text sent alongside a tool call is a preamble ("Let me check..."),
        # not the structured data, which arrives after the tool loop.
        has_tool_call = any(c.type == "tool_use" for c in completion.content)
        uses_new_output_format = (
            has_data_model and not uses_old_tool_approach and not has_tool_call
        )

        for content in completion.content:
            if content.type == "text":
                if uses_new_output_format:
                    contents.append(parse_structured_json(content.text))
                else:
                    contents.append(ContentText(text=content.text))
                    contents.extend(anthropic_citations(content, fetch_sources))
            elif content.type == "tool_use":
                # Typed as a dict, but `stream_merge_chunks()` can leave a string.
                raw_input = cast(object, content.input)
                is_extraction = (
                    uses_old_tool_approach and content.name == "_structured_tool_call"
                )
                if isinstance(raw_input, str):
                    if is_extraction:
                        raise StructuredOutputError(
                            "The model didn't return data in the expected shape.",
                            reply=raw_input[:200],
                        )
                    raise ValueError(f"Invalid JSON input: {raw_input[:200]!r}")
                if is_extraction:
                    if not isinstance(content.input, dict):
                        raise StructuredOutputError(
                            "Expected data extraction tool to return a dictionary."
                        )
                    if "data" not in content.input:
                        raise StructuredOutputError(
                            "Expected data extraction tool to return a 'data' field."
                        )
                    else:
                        d = content.input["data"]
                        if not isinstance(d, dict):
                            # Checked here because parse_structured_json()
                            # would decode a JSON-encoded string.
                            raise StructuredOutputError(
                                "Expected data extraction tool to return a "
                                "dictionary for 'data'."
                            )
                        contents.append(parse_structured_json(d))
                else:
                    contents.append(
                        ContentToolRequest(
                            id=content.id,
                            name=content.name,
                            arguments=content.input,
                        )
                    )
            elif content.type == "thinking":
                contents.append(
                    ContentThinking(
                        thinking=content.thinking,
                        extra={"signature": content.signature},
                    )
                )
            elif content.type == "redacted_thinking":
                # https://platform.claude.com/docs/en/build-with-claude/thinking#redacted-thinking-blocks
                contents.append(
                    ContentThinking(thinking="", extra={"redacted_data": content.data})
                )
            elif content.type == "server_tool_use":
                request = anthropic_server_tool_request(content)
                if request is None:
                    raise ValueError(f"Unknown server tool: {content.name}")
                contents.append(request)
            elif content.type == "web_search_tool_result":
                contents.append(anthropic_search_result(content))
            elif content.type == "web_fetch_tool_result":
                contents.append(anthropic_fetch_result(content))
            elif content.type == "fallback":
                # https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
                pass
            else:
                mcp_content = anthropic_mcp_content(content, completion.content)
                if mcp_content is not None:
                    contents.append(mcp_content)

        return AssistantTurn(
            contents,
            finish_reason=finish_reason,
            completion=completion,
        )

    def has_batch_support(self) -> bool:
        return True

    def batch_submit(
        self,
        conversations: list[list[Turn]],
        data_model: Optional[type[BaseModel]] = None,
        tools: Optional[dict[str, Tool | ToolBuiltIn]] = None,
        *,
        model: Model,
    ):
        from anthropic import NotGiven

        requests: list["BatchRequest"] = []
        extra_headers: dict[str, str] = {}

        for i, turns in enumerate(conversations):
            kwargs = self._chat_perform_args(
                stream=False,
                turns=turns,
                tools=tools or {},
                data_model=data_model,
                model=model,
            )

            params: "MessageCreateParamsNonStreaming" = {
                "messages": kwargs.get("messages", {}),
                "model": model.name,
                "max_tokens": kwargs.get("max_tokens", self._max_tokens),
            }

            tool_params = kwargs.get("tools")
            tool_choice = kwargs.get("tool_choice")
            output_config = kwargs.get("output_config")
            system = kwargs.get("system")
            if system and not isinstance(system, NotGiven):
                params["system"] = system
            if tool_params and not isinstance(tool_params, NotGiven):
                params["tools"] = tool_params
            if tool_choice and not isinstance(tool_choice, NotGiven):
                params["tool_choice"] = tool_choice
            if output_config and not isinstance(output_config, NotGiven):
                params["output_config"] = output_config
            extra_body = cast("dict[str, Any]", kwargs.get("extra_body") or {})
            if "mcp_servers" in extra_body:
                # In beta, so not in MessageCreateParamsNonStreaming
                cast("dict[str, Any]", params)["mcp_servers"] = extra_body[
                    "mcp_servers"
                ]

            requests.append({"custom_id": f"request-{i}", "params": params})

            # The beta header applies to the batch-create HTTP request as a
            # whole (not to individual requests within the batch), so union
            # it across conversations rather than keeping only the last one.
            headers = kwargs.get("extra_headers")
            if headers:
                for k, v in headers.items():
                    if isinstance(v, str):
                        extra_headers[k] = (
                            join_betas(extra_headers.get(k, ""), v)
                            if k == "anthropic-beta"
                            else v
                        )

        if extra_headers:
            batch = self._client.messages.batches.create(
                requests=requests, extra_headers=extra_headers
            )
        else:
            batch = self._client.messages.batches.create(requests=requests)
        return batch.model_dump()

    def batch_poll(self, batch):
        from anthropic.types.messages import MessageBatch

        batch = MessageBatch.model_validate(batch)
        b = self._client.messages.batches.retrieve(batch.id)
        return b.model_dump()

    def batch_status(self, batch) -> "BatchStatus":
        from anthropic.types.messages import MessageBatch

        batch = MessageBatch.model_validate(batch)
        status = batch.processing_status
        counts = batch.request_counts

        return BatchStatus(
            working=status != "ended",
            n_processing=counts.processing,
            n_succeeded=counts.succeeded,
            n_failed=counts.errored + counts.canceled + counts.expired,
        )

    # https://docs.anthropic.com/en/api/retrieving-message-batch-results
    def batch_retrieve(self, batch):
        from anthropic.types.messages import MessageBatch

        batch = MessageBatch.model_validate(batch)
        if batch.results_url is None:
            raise ValueError("Batch has no results URL")

        results: list[dict[str, Any]] = []
        for res in self._client.messages.batches.results(batch.id):
            # Pydantic warns about beta blocks (e.g. `mcp_tool_use`), but keeps them
            results.append(res.model_dump(warnings=False))

        # Sort by custom_id to maintain order
        def extract_id(x: str):
            match = re.search(r"-(\d+)$", x)
            return int(match.group(1)) if match else 0

        results.sort(key=lambda x: extract_id(x.get("custom_id", "")))

        return results

    def batch_result_turn(self, result, has_data_model: bool = False):
        from anthropic.types.messages.message_batch_individual_response import (
            MessageBatchIndividualResponse,
        )

        # Not `model_validate()`, which rejects beta blocks (e.g. `mcp_tool_use`)
        result = MessageBatchIndividualResponse.construct(**result)
        if result.result.type != "succeeded":
            # TODO: offer advice on what to do?
            warnings.warn(f"Batch request didn't succeed: {result.result}")
            return None

        message = result.result.message
        return self._as_turn(message, has_data_model)

    def _cache_control(self) -> "Optional[CacheControlEphemeralParam]":
        if self._cache == "none":
            return None
        return {
            "type": "ephemeral",
            "ttl": self._cache,
        }


def has_uploaded(turns: list[Turn]) -> bool:
    return any(isinstance(c, ContentUploaded) for t in turns for c in t.contents)


def pop_betas(headers: "dict[str, Any]") -> list[str]:
    """Remove any `anthropic-beta` header (whatever its case), returning its value."""
    keys = [k for k in headers if k.lower() == "anthropic-beta"]
    return [x for x in [headers.pop(k) for k in keys] if isinstance(x, str)]


def join_betas(*betas: str) -> str:
    values = [x.strip() for beta in betas for x in beta.split(",")]
    return ",".join(dict.fromkeys(x for x in values if x))


def anthropic_uploaded(
    obj: "AnthropicFileMetadata", mime_type: Optional[str]
) -> ContentUploaded:
    return ContentUploaded(
        id=obj.id,
        mime_type=mime_type or obj.mime_type,
        provider="anthropic",
        extra={"filename": obj.filename, "size_bytes": obj.size_bytes},
    )


def anthropic_meta(obj: "AnthropicFileMetadata") -> FileMetadata:
    return FileMetadata(
        id=obj.id,
        filename=obj.filename,
        mime_type=obj.mime_type,
        size_bytes=obj.size_bytes,
        created_at=obj.created_at,
        expires_at=None,
        provider="anthropic",
        extra=obj,
    )


def ChatBedrockAnthropic(
    *,
    model: Optional[str | Model] = None,
    max_tokens: int = 32000,
    reasoning: Optional["int | ReasoningEffort | ThinkingConfigEnabledParam"] = None,
    cache: Literal["5m", "1h", "none"] = "5m",
    structured_output_mode: StructuredOutputMode = "auto",
    aws_secret_key: Optional[str] = None,
    aws_access_key: Optional[str] = None,
    aws_region: Optional[str] = None,
    aws_profile: Optional[str] = None,
    aws_session_token: Optional[str] = None,
    base_url: Optional[str] = None,
    system_prompt: Optional[str] = None,
    kwargs: Optional["ChatBedrockClientArgs"] = None,
) -> Chat["SubmitInputArgs", Message]:
    """
    Chat with an AWS bedrock model.

    [AWS Bedrock](https://aws.amazon.com/bedrock/) provides a number of chat
    based models, including those Anthropic's
    [Claude](https://aws.amazon.com/bedrock/claude/).

    Prerequisites
    -------------

    ::: {.callout-note}
    ## AWS credentials

    Consider using the approach outlined in this guide to manage your AWS credentials:
    <https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html>

    Rather than passing credentials directly (via `aws_access_key`,
    `aws_secret_key`, etc.), a common and more secure approach is to configure a
    named profile in `~/.aws/config` and reference it via the `aws_profile`
    argument (or the `AWS_PROFILE` environment variable). This works with both
    static credentials and AWS IAM Identity Center (SSO).

    For SSO-based profiles, log in from your terminal before starting a chat so
    that a valid session token is available:

    ```bash
    aws sso login --profile my-profile
    ```

    Then reference that profile:

    ```python
    from chatlas import ChatBedrockAnthropic

    chat = ChatBedrockAnthropic(aws_profile="my-profile")
    ```

    If the SSO session expires, you'll see an authentication error; just run
    `aws sso login` again to refresh it.
    :::

    ::: {.callout-note}
    ## Python requirements

    `ChatBedrockAnthropic`, requires the `anthropic` package with the `bedrock` extras:
    `pip install "chatlas[bedrock-anthropic]"`
    :::

    Examples
    --------

    ```python
    from chatlas import ChatBedrockAnthropic

    chat = ChatBedrockAnthropic(
        aws_profile="...",
        aws_region="us-east",
        aws_secret_key="...",
        aws_access_key="...",
        aws_session_token="...",
    )
    chat.chat("What is the capital of France?")
    ```

    Parameters
    ----------
    model
        The model to use for the chat.
    max_tokens
        Maximum number of tokens to generate before stopping.
    reasoning
        Controls Claude's extended thinking, as in `ChatAnthropic`. Pass a
        string effort level (`"low"`, `"medium"`, `"high"`, `"xhigh"`, or
        `"max"`) to enable adaptive thinking. Alternatively, pass an integer to
        set a fixed thinking budget (must be ≥1024 and less than `max_tokens`).
        Fixed budgets are deprecated on Claude Opus 4.6 / Sonnet 4.6 and
        rejected by later models (including the default, Claude Sonnet 5). See
        [extended
        thinking](https://docs.claude.com/en/docs/build-with-claude/extended-thinking)
        for details.
    cache
        How long to cache inputs? Defaults to "5m" (five minutes). Set to
        "none" to disable caching or "1h" to cache for one hour.
    structured_output_mode
        How to handle structured data extraction (i.e., `data_model`).
        See `ChatAnthropic` for details.
    aws_secret_key
        The AWS secret key to use for authentication.
    aws_access_key
        The AWS access key to use for authentication.
    aws_region
        The AWS region to use. Defaults to the AWS_REGION environment variable.
        If that is not set, defaults to `'us-east-1'`.
    aws_profile
        The name of an AWS profile (as configured in `~/.aws/config` or
        `~/.aws/credentials`) to use for authentication. Defaults to the
        `AWS_PROFILE` environment variable. This is often the most convenient
        way to authenticate, especially for AWS IAM Identity Center (SSO)
        profiles: run `aws sso login --profile <name>` in your terminal first,
        then pass the profile name here.
    aws_session_token
        The AWS session token to use.
    base_url
        The base URL to use. Defaults to the ANTHROPIC_BEDROCK_BASE_URL
        environment variable. If that is not set, defaults to
        `f"https://bedrock-runtime.{aws_region}.amazonaws.com"`.
    system_prompt
        A system prompt to set the behavior of the assistant.
    kwargs
        Additional arguments to pass to the `anthropic.AnthropicBedrock()`
        client constructor.

    Troubleshooting
    ---------------

    If you encounter 400 or 403 errors when trying to use the model, keep the
    following in mind:

    ::: {.callout-note}
    #### Incorrect model name

    If the model name is completely incorrect, you'll see an error like
    `Error code: 400 - {'message': 'The provided model identifier is invalid.'}`

    Make sure the model name is correct and active in the specified region.
    :::

    ::: {.callout-note}
    #### Models are region specific

    If you encounter errors similar to `Error code: 403 - {'message': "You don't
    have access to the model with the specified model ID."}`, make sure your
    model is active in the relevant `aws_region`.

    Keep in mind, if `aws_region` is not specified, and AWS_REGION is not set,
    the region defaults to us-east-1, which may not match to your AWS config's
    default region.
    :::

    ::: {.callout-note}
    #### Cross region inference ID

    In some cases, even if you have the right model and the right region, you
    may still encounter an error like  `Error code: 400 - {'message':
    'Invocation of model ID anthropic.claude-3-5-sonnet-20240620-v1:0 with
    on-demand throughput isn't supported. Retry your request with the ID or ARN
    of an inference profile that contains this model.'}`

    In this case, you'll need to look up the 'cross region inference ID' for
    your model. This might required opening your `aws-console` and navigating to
    the 'Anthropic Bedrock' service page. From there, go to the 'cross region
    inference' tab and copy the relevant ID.

    For example, if the desired model ID is
    `anthropic.claude-3-5-sonnet-20240620-v1:0`, the cross region ID might look
    something like `us.anthropic.claude-3-5-sonnet-20240620-v1:0`.
    :::


    Returns
    -------
    Chat
        A Chat object.
    """

    model = as_model(model, default="us.anthropic.claude-sonnet-5-5")
    if structured_output_mode != "auto":
        model = replace(model, structured_output_mode=structured_output_mode)

    kwargs_chat = reasoning_kwargs(reasoning)

    return Chat(
        provider=AnthropicBedrockProvider(
            max_tokens=max_tokens,
            cache=cache,
            aws_secret_key=aws_secret_key,
            aws_access_key=aws_access_key,
            aws_region=aws_region,
            aws_profile=aws_profile,
            aws_session_token=aws_session_token,
            base_url=base_url,
            kwargs=kwargs,
        ),
        model=model,
        system_prompt=system_prompt,
        kwargs_chat=kwargs_chat,
    )


# Bedrock's Anthropic client has no `.beta.files`.
@no_file_management
class AnthropicBedrockProvider(AnthropicProvider):
    # Bedrock hosts Claude but not Anthropic's server-side tools:
    # https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool
    supported_builtin_tools = ()

    unsupported_builtin_tool_hint = (
        "Amazon Bedrock does not run Anthropic's server-side tools; "
        "`ChatAnthropic()` does."
    )

    @staticmethod
    def _as_content_block(content: Content) -> "ContentBlockParam":
        # Bedrock's InvokeModel API can't fetch `url` sources:
        # https://platform.claude.com/docs/en/build-with-claude/claude-in-amazon-bedrock
        return AnthropicProvider._as_content_block(materialize_url_content(content))

    def __init__(
        self,
        *,
        aws_secret_key: str | None,
        aws_access_key: str | None,
        aws_region: str | None,
        aws_profile: str | None,
        aws_session_token: str | None,
        max_tokens: int = 32000,
        cache: Literal["5m", "1h", "none"] = "5m",
        base_url: str | None,
        name: str = "AWS/Bedrock",
        kwargs: Optional["ChatBedrockClientArgs"] = None,
    ):
        super().__init__(
            name=name,
            max_tokens=max_tokens,
            cache=cache,
        )

        try:
            from anthropic.lib.bedrock import AnthropicBedrock, AsyncAnthropicBedrock
        except ImportError:
            raise ImportError(
                "`ChatBedrockAnthropic()` requires the `anthropic` package. "
                "Install it with `pip install anthropic[bedrock]`."
            )

        kwargs_full: "ChatBedrockClientArgs" = {
            "aws_secret_key": aws_secret_key,
            "aws_access_key": aws_access_key,
            "aws_region": aws_region,
            "aws_profile": aws_profile,
            "aws_session_token": aws_session_token,
            "base_url": base_url,
            **(kwargs or {}),
        }

        self._client = AnthropicBedrock(**kwargs_full)  # type: ignore
        self._async_client = AsyncAnthropicBedrock(**kwargs_full)  # type: ignore
        # Replaces the plain Anthropic client's base_url set by super().__init__().
        self._base_url = str(self._client.base_url)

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
        return bedrock_anthropic_version(
            super()._chat_perform_args(
                stream, turns, tools, data_model, kwargs, model=model
            )
        )

    def list_models(self):
        # boto3 should come via anthropic's bedrock extras
        import boto3

        bedrock = boto3.client("bedrock")
        resp = bedrock.list_foundation_models()
        models = resp["modelSummaries"]

        res: list[ModelInfo] = []
        for m in models:
            pricing = get_price_info(self.name, m["modelId"]) or {}
            info: ModelInfo = {
                "id": m["modelId"],
                "name": m["modelName"],
                "provider": m["providerName"],
                "input": pricing.get("input"),
                "output": pricing.get("output"),
                "cached_input": pricing.get("cached_input"),
                # Bedrock's foundation-model listing doesn't report a context length.
                "max_context_length": None,
            }
            res.append(info)

        return res


def anthropic_citations(
    block: "TextBlock",
    fetch_sources: Sequence[Optional[WebSource]] = (),
) -> list[ContentCitation]:
    """ContentCitations for one fully-accumulated text block."""
    out: list[ContentCitation] = []
    for c in block.citations or []:
        # `url`/`title` only exist on the web-search/search-result members of the
        # TextCitation union (document citations carry `document_title` instead).
        url = getattr(c, "url", None)
        source = None
        if url:
            source = WebSource(url=url, title=getattr(c, "title", None))
        else:
            document_index = getattr(c, "document_index", None)
            if (
                isinstance(document_index, int)
                and not isinstance(document_index, bool)
                and 0 <= document_index < len(fetch_sources)
            ):
                resolved = fetch_sources[document_index]
                if resolved is not None:
                    source = WebSource(
                        url=resolved.url,
                        title=getattr(c, "document_title", None),
                    )
        out.append(
            ContentCitation(
                source=source,
                # Anthropic scopes a citation to the text block it arrived on.
                grounded_span=block.text,
                cited_quote=c.cited_text,
                extra=c.model_dump(exclude_none=True),
            )
        )
    return out


def anthropic_document_sources(
    turns: Sequence[Turn], contents: Sequence["ContentBlock"]
) -> list[Optional[WebSource]]:
    """Ordered document slots for `document_index` citations in `contents`.

    Anthropic's `document_index` counts every document-shaped content block
    across the *whole* request (spanning prior turns), not just this
    completion's own fetches -- a `web_fetch_tool_result`'s embedded document
    and a user-attached PDF/text document share one index space. `turns` (the
    prior history plus the newest user turn) supplies everything that
    precedes this completion in that space; `contents` supplies this
    completion's own new fetches, appended last. A slot with no representable
    URL (e.g. an uploaded PDF) stays `None` so later slots still land on the
    right index -- it never fabricates a source.
    """
    from anthropic.types import WebFetchBlock

    sources: list[Optional[WebSource]] = []
    for turn in turns:
        if isinstance(turn, SystemTurn):
            continue
        for content in turn.contents:
            if isinstance(content, ContentToolResponseFetch):
                if content.status == "success" and anthropic_replayable(content):
                    sources.append(WebSource(url=content.url))
            elif isinstance(content, (ContentPDF, ContentDocument)):
                sources.append(WebSource(url=content.url) if content.url else None)
            elif isinstance(content, ContentUploaded):
                if not content.mime_type.startswith("image/"):
                    sources.append(None)
            elif isinstance(content, ContentToolResult):
                sources.extend(anthropic_tool_result_document_sources(content))

    for block in contents:
        if block.type != "web_fetch_tool_result":
            continue
        result = block.content
        if isinstance(result, WebFetchBlock):
            sources.append(WebSource(url=result.url))

    return sources


def anthropic_tool_result_document_sources(
    content: ContentToolResult,
) -> list[Optional[WebSource]]:
    """Document slots taken by raw `document` blocks in a tool result.

    A tool can return Anthropic blocks as-is (`model_format="as_is"`), and
    any `document` block among them is sent inside the `tool_result` and
    counts toward `document_index`. (`search_result` blocks have their own
    `search_result_index`, so they don't take a slot.)
    """
    # Only an as-is value can carry raw blocks; every other format serializes
    # to a string. Skip those without rendering them -- this runs for every
    # citation, and rendering can mean `.to_json()`/`.to_pandas()` calls.
    if content.model_format != "as_is":
        return []
    value = content.get_model_value()
    if not isinstance(value, list):
        return []
    sources: list[Optional[WebSource]] = []
    for block in value:
        if not isinstance(block, dict) or block.get("type") != "document":
            continue
        source = block.get("source")
        url = None
        if isinstance(source, dict) and source.get("type") == "url":
            url = source.get("url")
        sources.append(WebSource(url=url) if url else None)
    return sources


def anthropic_server_tool_request(
    block: "ServerToolUseBlock",
) -> Optional[ContentToolRequestSearch | ContentToolRequestFetch]:
    """Search/fetch request from a server_tool_use block, or None if unknown.

    Mid-stream `input` is the accumulated JSON string rather than a dict.
    """
    if isinstance(block.input, str):
        try:
            input_data = cast(dict[str, Any], orjson.loads(block.input or "{}"))
        except orjson.JSONDecodeError:
            return None
    else:
        input_data = block.input
    if not input_data:
        return None

    # block.model_dump() includes fields like "url" that aren't acceptable as API
    # input, so build `extra` by hand.
    extra = {
        "type": block.type,
        "id": block.id,
        "name": block.name,
        "input": input_data,
    }
    # https://docs.claude.com/en/docs/agents-and-tools/tool-use/web-search-tool#response
    if block.name == "web_search":
        return ContentToolRequestSearch(
            query=str(input_data.get("query", "")), extra=extra
        )
    # https://docs.claude.com/en/docs/agents-and-tools/tool-use/web-fetch-tool#response
    if block.name == "web_fetch":
        return ContentToolRequestFetch(url=str(input_data.get("url", "")), extra=extra)
    return None


def anthropic_search_result(
    block: "WebSearchToolResultBlock",
) -> ContentToolResponseSearch:
    """Search results from a web_search_tool_result block."""
    content = block.content
    if isinstance(content, list):
        sources = [WebSource(url=x.url, title=x.title) for x in content]
        raw: object = [x.model_dump() for x in content]
    else:
        sources = []
        raw = content.model_dump()
    # Build `extra` by hand to avoid SDK-internal fields (e.g. "caller") that the
    # API doesn't accept.
    return ContentToolResponseSearch(
        sources=sources,
        extra={
            "type": block.type,
            "tool_use_id": block.tool_use_id,
            "content": raw,
        },
    )


def anthropic_fetch_result(
    block: "WebFetchToolResultBlock",
) -> ContentToolResponseFetch:
    """Fetch result from a web_fetch_tool_result block."""
    from anthropic.types import WebFetchBlock

    content = block.content
    extra = {
        "type": block.type,
        "tool_use_id": block.tool_use_id,
        "content": content.model_dump(exclude_none=True),
    }
    # Either a WebFetchBlock (has .url) or a WebFetchToolResultErrorBlock.
    # `status` is normalized to success/error; the native reason (e.g.
    # `url_not_allowed`) stays in `extra`.
    if isinstance(content, WebFetchBlock):
        return ContentToolResponseFetch(url=content.url, status="success", extra=extra)
    return ContentToolResponseFetch(url="failed", status="error", extra=extra)


ANTHROPIC_SERVER_TOOL_BLOCK_TYPES = frozenset(
    {"server_tool_use", "web_search_tool_result", "web_fetch_tool_result"}
)


def anthropic_replayable(content: ProviderAnnotation) -> bool:
    """Whether `content.extra` holds an Anthropic block param we can resend.

    Anthropic wants its server-side tool blocks back in the conversation history
    (citations reference the search results they came from), so we replay the raw
    block stashed in `extra`. Content produced by another provider carries that
    provider's payload instead, which we can't translate -- drop it rather than
    send something the API will reject.
    """
    extra = content.extra
    return (
        isinstance(extra, dict)
        and extra.get("type") in ANTHROPIC_SERVER_TOOL_BLOCK_TYPES
    )


def is_tool_use_block(block: "ContentBlock") -> "TypeGuard[ToolUseBlock]":
    """Whether a block has tool `input` for chatlas to parse.

    The stable API's types don't include `mcp_tool_use`, but it has the same
    `input` as `tool_use`.
    """
    return cast(str, block.type) in ("tool_use", "mcp_tool_use")


def anthropic_mcp_content(
    block: BaseModel, blocks: Sequence[BaseModel]
) -> ContentMCPToolRequest | ContentMCPToolResult | None:
    """MCP content from one of a response's `blocks`, or None if it isn't MCP.

    https://platform.claude.com/docs/en/agents-and-tools/mcp-connector
    """
    param = anthropic_mcp_block(block)
    if param is None:
        return None

    if param["type"] == "mcp_tool_use":
        return ContentMCPToolRequest(
            id=param["id"],
            name=param["name"],
            arguments=param["input"],
            server_name=param["server_name"],
            extra=param,
        )

    request = None
    for x in blocks:
        if getattr(x, "type", None) != "mcp_tool_use":
            continue
        if getattr(x, "id", None) != param["tool_use_id"]:
            continue
        call = anthropic_mcp_block(x)
        if call is not None:
            request = ContentMCPToolRequest(
                id=call["id"],
                name=call["name"],
                arguments=call["input"],
                server_name=call["server_name"],
            )
        break
    if request is None:
        raise ValueError(f"No MCP tool call has the id '{param['tool_use_id']}'.")

    value = mcp_result_value(param["content"])
    if param["is_error"]:
        return ContentMCPToolResult(
            value=None, error=Exception(str(value)), request=request, extra=param
        )
    return ContentMCPToolResult(value=value, request=request, extra=param)


ANTHROPIC_MCP_BLOCK_FIELDS = {
    "mcp_tool_use": ("type", "id", "name", "server_name", "input"),
    "mcp_tool_result": ("type", "tool_use_id", "is_error", "content"),
}


def anthropic_mcp_block(block: BaseModel) -> Optional[dict[str, Any]]:
    """An MCP block in the form the API accepts as input (None if it isn't one).

    The SDK's stable types don't include these blocks, so it parses them as a
    `TextBlock`, with null fields (e.g. `text`) that the API rejects.
    """
    fields = ANTHROPIC_MCP_BLOCK_FIELDS.get(getattr(block, "type", ""))
    if fields is None:
        return None
    data = block.model_dump()
    return {k: data[k] for k in fields}


def anthropic_mcp_call_ids(turn: Turn) -> set[str]:
    """Ids of the MCP calls that Anthropic made in `turn`, and has results for.

    The API rejects a call without a result, as when a stream is cancelled.
    """
    calls: set[str] = set()
    results: set[str] = set()
    for x in turn.contents:
        if isinstance(x, ContentMCPToolRequest):
            if x.extra.get("type") == "mcp_tool_use":
                calls.add(x.id)
        elif isinstance(x, ContentMCPToolResult):
            if isinstance(x.extra, dict) and x.extra.get("type") == "mcp_tool_result":
                results.add(x.id)
    return calls & results


def anthropic_sendable(content: Content, mcp_call_ids: set[str]) -> bool:
    if isinstance(content, PROVIDER_ANNOTATION_TYPES):
        return anthropic_replayable(content)
    if isinstance(content, (ContentMCPToolRequest, ContentMCPToolResult)):
        return content.id in mcp_call_ids
    return not isinstance(content, ContentMCPListTools)


def bedrock_anthropic_version(res: "SubmitInputArgs") -> "SubmitInputArgs":
    # anthropic 2.x defaults the Bedrock request body's `anthropic_version` to
    # the latest API version; keep sending the value Bedrock has always been
    # sent (the SDK applies the default with `setdefault`, so an explicit body
    # value wins). inspect-ai made the same call (UKGovernmentBEIS/inspect_ai#6003).
    extra_body = dict(cast(dict[str, Any], res.get("extra_body") or {}))
    extra_body.setdefault("anthropic_version", "bedrock-2023-05-31")
    res["extra_body"] = extra_body
    return res


def is_anthropic_text_document(mime_type: str) -> bool:
    """Whether Anthropic's `text/plain` document source can hold this MIME type.

    Anthropic's document block only has one text-ish source variant --
    `PlainTextSourceParam`, whose `media_type` is literally `"text/plain"` --
    so any MIME type that's really just decodable text (Markdown, CSV, code,
    JSON, XML, ...) is coerced to that on the way out. Binary formats like
    docx/xlsx have no equivalent and must be converted first.
    """
    return mime_type.startswith("text/") or mime_type in (
        "application/json",
        "application/xml",
    )
