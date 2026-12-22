from __future__ import annotations

import os
import re
import warnings
from abc import ABC, abstractmethod
from datetime import date
from typing import (
    IO,
    Any,
    AsyncIterable,
    ClassVar,
    Generic,
    Iterable,
    Literal,
    Optional,
    Sequence,
    TypeVar,
    overload,
)

from pydantic import BaseModel

from ._content import Content, ContentUploaded
from ._files import FileMetadata
from ._model import Model, StandardModelParamNames, StandardModelParams
from ._tools import Tool, ToolBuiltIn
from ._turn import AssistantTurn, Turn
from ._typing_extensions import NotRequired, TypedDict

ChatCompletionT = TypeVar("ChatCompletionT")
ChatCompletionChunkT = TypeVar("ChatCompletionChunkT")
# A dictionary representation of a chat completion
ChatCompletionDictT = TypeVar("ChatCompletionDictT")


class AnyTypeDict(TypedDict, total=False):
    pass


SubmitInputArgsT = TypeVar("SubmitInputArgsT", bound=AnyTypeDict)
"""
A TypedDict representing the provider specific arguments that can specified when
submitting input to a model provider.
"""


class ModelInfo(TypedDict):
    "Information returned from the `.list_models()` method"

    id: str
    "The model ID (this gets passed to the `model` parameter of the `Chat` constructor)"

    cached_input: NotRequired[float | None]
    "The cost per user token in USD per million tokens for cached input"

    input: NotRequired[float | None]
    "The cost per user token in USD per million tokens"

    output: NotRequired[float | None]
    "The cost per assistant token in USD per million tokens"

    created_at: NotRequired[date]
    "The date the model was created"

    name: NotRequired[str]
    "The model name"

    owned_by: NotRequired[str]
    "The owner of the model"

    size: NotRequired[int]
    "The size of the model in bytes"

    max_context_length: NotRequired[int | None]
    "The maximum context length (in tokens) the provider reports for this model"

    provider: NotRequired[str]
    "The provider of the model"

    url: NotRequired[str]
    "A URL to learn more about the model"


# Provider-agnostic batch status info
class BatchStatus(BaseModel):
    """Status information for a batch job."""

    working: bool
    n_processing: int
    n_succeeded: int
    n_failed: int


class Provider(
    ABC,
    Generic[
        ChatCompletionT, ChatCompletionChunkT, ChatCompletionDictT, SubmitInputArgsT
    ],
):
    """
    A model provider interface for a [](`~chatlas.Chat`).

    This abstract class defines the interface a model provider must implement in
    order to be used with a [](`~chatlas.Chat`) instance. The provider is
    responsible for performing the actual chat completion, and for handling the
    streaming of the completion results.

    Note that this class is exposed for developers who wish to implement their
    own provider. In general, you should not need to interact with this class
    directly.
    """

    supported_builtin_tools: ClassVar[tuple[type[ToolBuiltIn], ...]] = ()
    """
    The provider-agnostic built-in tool classes (e.g. `ToolWebSearch`) that this
    provider knows how to translate into its API's server-side tool format.

    Those classes construct with an empty `definition` and rely on the provider
    to fill it in, so any that aren't listed here would otherwise reach the API
    as an empty tool spec. `check_builtin_tool_support()` rejects them instead.
    """

    unsupported_builtin_tool_hint: ClassVar[str] = ""
    """
    Provider-specific context added to the error raised by
    `check_builtin_tool_support()`, e.g. explaining why the API can't run
    server-side tools, or naming a `Chat` constructor that can.
    """

    def __init__(
        self, *, name: str, model: Optional[str] = None, base_url: str | None = None
    ):
        self._name = name
        self._base_url = base_url
        # The Model of the Chat using this provider, kept only to back the
        # deprecated `model` property (and `Provider(model=)`).
        self._chat_model: Optional[Model] = None
        if model is not None:
            warnings.warn(
                "`Provider(model=)` is deprecated; pass `model=Model(...)` to "
                "`Chat()` instead.",
                DeprecationWarning,
                stacklevel=3,
            )
            self._chat_model = Model(name=model)

    @property
    def base_url(self) -> str | None:
        """
        The base URL the provider sends requests to, if known.

        Used for telemetry (e.g. the OpenTelemetry `server.address` and
        `server.port` attributes). Providers that can't determine their
        endpoint leave it as None.
        """
        return self._base_url

    @base_url.setter
    def base_url(self, value: str | None) -> None:
        self._base_url = value

    def check_builtin_tool_support(self, tool: ToolBuiltIn) -> None:
        """
        Raise if this provider can't translate `tool` into its API's format.

        Called when a built-in tool is registered with a
        [](`~chatlas.Chat`), so that unsupported tools fail immediately rather
        than being silently dropped (or rejected by a cryptic API error) on the
        first request.
        """
        # A bare ToolBuiltIn holds raw provider-specific JSON supplied by the
        # caller, so there's nothing for chatlas to translate -- or to vouch for.
        if type(tool) is ToolBuiltIn or isinstance(tool, self.supported_builtin_tools):
            return

        hint = self.unsupported_builtin_tool_hint
        raise ValueError(
            f"The `{tool.name}` built-in tool is not supported by {self.name}."
            + (f" {hint}" if hint else "")
            + " Consider registering a custom tool, or an MCP server (see"
            " `Chat.register_mcp_tools()`), with equivalent"
            " functionality instead."
        )

    @property
    def name(self):
        """
        Get the name of the provider
        """
        return self._name

    @property
    def model(self) -> Optional[str]:
        """
        Deprecated: use [](`~chatlas.Chat.model`) instead.
        """
        warn_provider_model_deprecated()
        return self._chat_model.name if self._chat_model is not None else None

    @model.setter
    def model(self, value: str):
        warn_provider_model_deprecated()
        if self._chat_model is None:
            self._chat_model = Model(name=value)
        else:
            self._chat_model.name = value

    def set_model(self, value: str) -> "Provider[Any, Any, Any, Any]":
        """
        Get the provider to use after the chat's model changes to `value`.

        Called when [](`~chatlas.Chat.model`) is set. The default returns the
        provider unchanged. Providers that dispatch to a different API flavor
        based on the model name (e.g., Posit AI) override this to return a
        different provider instance when the new model belongs to another
        flavor. The chat keeps the model name; providers must not store it.

        Returns
        -------
        Provider
            The provider to use for subsequent requests (possibly `self`).
        """
        return self

    def close(self) -> None:
        """
        Release resources held by this provider (e.g., HTTP connection pools,
        database sessions).

        This is best-effort and only closes synchronous resources; use
        `close_async()` to also release asynchronous resources. Providers only
        close resources they created themselves -- clients or connections
        supplied by the caller are left open. Implementations must be safe to
        call multiple times.

        The default implementation does nothing.
        """
        pass

    async def close_async(self) -> None:
        """
        Asynchronous variant of `close()`.

        Releases both synchronous and asynchronous resources held by this
        provider. The default implementation calls `close()`.
        """
        self.close()

    @abstractmethod
    def list_models(self) -> list[ModelInfo]:
        """
        List all available models for the provider.
        """
        pass

    @overload
    @abstractmethod
    def chat_perform(
        self,
        *,
        model: Model,
        stream: Literal[False],
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
        kwargs: SubmitInputArgsT,
    ) -> ChatCompletionT: ...

    @overload
    @abstractmethod
    def chat_perform(
        self,
        *,
        model: Model,
        stream: Literal[True],
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
        kwargs: SubmitInputArgsT,
    ) -> Iterable[ChatCompletionChunkT]: ...

    @abstractmethod
    def chat_perform(
        self,
        *,
        model: Model,
        stream: bool,
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
        kwargs: SubmitInputArgsT,
    ) -> Iterable[ChatCompletionChunkT] | ChatCompletionT: ...

    @overload
    @abstractmethod
    async def chat_perform_async(
        self,
        *,
        model: Model,
        stream: Literal[False],
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
        kwargs: SubmitInputArgsT,
    ) -> ChatCompletionT: ...

    @overload
    @abstractmethod
    async def chat_perform_async(
        self,
        *,
        model: Model,
        stream: Literal[True],
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
        kwargs: SubmitInputArgsT,
    ) -> AsyncIterable[ChatCompletionChunkT]: ...

    @abstractmethod
    async def chat_perform_async(
        self,
        *,
        model: Model,
        stream: bool,
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
        kwargs: SubmitInputArgsT,
    ) -> AsyncIterable[ChatCompletionChunkT] | ChatCompletionT: ...

    @abstractmethod
    def stream_content(
        self,
        chunk: ChatCompletionChunkT,
        completion: Optional[ChatCompletionDictT],
        turns: Sequence[Turn] = (),
    ) -> "Sequence[Content]":
        """
        Content to yield for `chunk`.

        `completion` is the result of merging every chunk up to and including
        `chunk` (i.e. `stream_merge_chunks` runs first). Providers needing
        cross-chunk state read it from there rather than storing it on `self`: a
        single provider instance is shared across forked chats
        (`Chat.__deepcopy__` keeps `provider` by reference), so several streams
        can be in flight at once.

        `turns` is the full request history (prior turns plus the newest user
        turn) that produced this stream, for providers that need to resolve
        content referencing something outside `completion` itself (e.g.
        Anthropic's `document_index` citations, which can reference a document
        from an earlier turn). Defaults to `()` for callers that don't have it.
        """
        ...

    @abstractmethod
    def stream_merge_chunks(
        self,
        completion: Optional[ChatCompletionDictT],
        chunk: ChatCompletionChunkT,
    ) -> Optional[ChatCompletionDictT]: ...

    @abstractmethod
    def stream_turn(
        self,
        completion: ChatCompletionDictT,
        has_data_model: bool,
        turns: Sequence[Turn] = (),
    ) -> AssistantTurn[ChatCompletionT]: ...

    @abstractmethod
    def value_turn(
        self,
        completion: ChatCompletionT,
        has_data_model: bool,
        turns: Sequence[Turn] = (),
    ) -> AssistantTurn[ChatCompletionT]: ...

    @abstractmethod
    def value_tokens(
        self,
        completion: ChatCompletionT,
    ) -> tuple[int, int, int] | None: ...

    def value_reasoning_tokens(
        self,
        completion: ChatCompletionT,
    ) -> int | None:
        """
        Number of reasoning tokens in the completion, or None if the provider
        does not report them separately.
        """
        return None

    def value_reasoning_level(self, kwargs: SubmitInputArgsT) -> str | None:
        """
        The reasoning effort level that the request arguments `kwargs` send,
        exactly as sent (e.g. "low", "high"), or None if they send no level
        (a token budget isn't a level).
        """
        return None

    def structured_output_tool(
        self,
        data_model: type[BaseModel],
        model: Model,
    ) -> "Tool | None":
        """
        The private tool added to the request to implement `data_model`, for
        providers that implement structured output via tool calling.
        """
        return None

    def value_cost(
        self,
        completion: ChatCompletionT,
        tokens: tuple[int, int, int] | None = None,
        *,
        model: Model,
    ) -> float | None:
        """
        Compute the cost for a completion.

        Parameters
        ----------
        completion
            The completion object from the provider.
        tokens
            Optional pre-computed tokens tuple. If not provided, will be extracted
            from the completion.
        model
            The model the completion was requested from.

        Returns
        -------
        float | None
            The cost in USD, or None if cost cannot be computed.
        """
        from ._tokens import get_token_cost

        if tokens is None:
            tokens = self.value_tokens(completion)
        if tokens is None:
            return None

        return get_token_cost(self.name, model.name, tokens)

    @abstractmethod
    def token_count(
        self,
        turns: list[Turn],
        *,
        model: Model,
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
    ) -> int: ...

    @abstractmethod
    async def token_count_async(
        self,
        turns: list[Turn],
        *,
        model: Model,
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
    ) -> int: ...

    @abstractmethod
    def translate_model_params(
        self, params: StandardModelParams
    ) -> SubmitInputArgsT: ...

    @abstractmethod
    def supported_model_params(self) -> set[StandardModelParamNames]: ...

    def has_batch_support(self) -> bool:
        """
        Returns whether this provider supports batch processing.
        Override this method to return True for providers that implement batch methods.
        """
        return False

    def batch_submit(
        self,
        conversations: list[list[Turn]],
        data_model: Optional[type[BaseModel]] = None,
        tools: Optional[dict[str, Tool | ToolBuiltIn]] = None,
        *,
        model: Model,
    ) -> dict[str, Any]:
        """
        Submit a batch of conversations for processing.

        Args:
            conversations: List of conversation histories (each is a list of Turns)
            data_model: Optional structured data model for responses
            tools: Built-in (provider-executed) tools to include in each request.
                Batches are a single round trip, so regular `Tool`s -- which
                require running Python code and sending the result back --
                aren't supported here; callers must filter those out first.
            model: The model to send the conversations to

        Returns:
            BatchInfo containing batch job information
        """
        raise NotImplementedError("This provider does not support batch processing")

    def batch_poll(self, batch: dict[str, Any]) -> dict[str, Any]:
        """
        Poll the status of a submitted batch.

        Args:
            batch: Batch information returned from batch_submit

        Returns:
            Updated batch information
        """
        raise NotImplementedError("This provider does not support batch processing")

    def batch_status(self, batch: dict[str, Any]) -> BatchStatus:
        """
        Get the status of a batch.

        Args:
            batch: Batch information

        Returns:
            BatchStatus with processing status information
        """
        raise NotImplementedError("This provider does not support batch processing")

    def batch_retrieve(self, batch: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Retrieve results from a completed batch.

        Args:
            batch: Batch information

        Returns:
            List of BatchResult objects, one for each request in the batch
        """
        raise NotImplementedError("This provider does not support batch processing")

    def batch_result_turn(
        self,
        result: dict[str, Any],
        has_data_model: bool = False,
    ) -> AssistantTurn[ChatCompletionT] | None:
        """
        Convert a batch result to a Turn.

        Args:
            result: Individual BatchResult from batch_retrieve
            has_data_model: Whether the request used a structured data model

        Returns:
            Turn object or None if the result was an error
        """
        raise NotImplementedError("This provider does not support batch processing")

    def file_upload(
        self,
        file: "str | os.PathLike[str] | IO[bytes]",
        *,
        mime_type: Optional[str] = None,
    ) -> "ContentUploaded":
        raise self._no_file_support()

    async def file_upload_async(
        self,
        file: "str | os.PathLike[str] | IO[bytes]",
        *,
        mime_type: Optional[str] = None,
    ) -> "ContentUploaded":
        raise self._no_file_support()

    def file_list(self) -> "list[FileMetadata]":
        raise self._no_file_support()

    async def file_list_async(self) -> "list[FileMetadata]":
        raise self._no_file_support()

    def file_get(self, id: str) -> "FileMetadata":  # noqa: A002
        raise self._no_file_support()

    async def file_get_async(self, id: str) -> "FileMetadata":  # noqa: A002
        raise self._no_file_support()

    def file_download(
        self,
        id: str,  # noqa: A002
        path: "str | os.PathLike[str] | None" = None,
    ) -> bytes:
        raise self._no_file_support()

    async def file_download_async(
        self,
        id: str,  # noqa: A002
        path: "str | os.PathLike[str] | None" = None,
    ) -> bytes:
        raise self._no_file_support()

    def file_delete(self, id: str) -> None:  # noqa: A002
        raise self._no_file_support()

    async def file_delete_async(self, id: str) -> None:  # noqa: A002
        raise self._no_file_support()

    def _no_file_support(self) -> NotImplementedError:
        return NotImplementedError(
            f"Provider '{self.name}' does not support file management. "
            "Supported providers: ChatOpenAI, ChatAnthropic, ChatGoogle."
        )

    def supports_native_search_results(self) -> bool:
        """Whether tool results can be sent as natively-citable search results."""
        return False

    def supports_tools_with_data_model(self) -> bool:
        """Whether tools and a `data_model` can coexist in one request."""
        return True


ProviderClassT = TypeVar("ProviderClassT", bound=type[Provider[Any, Any, Any, Any]])


def no_file_management(cls: ProviderClassT) -> ProviderClassT:
    """
    Opt a provider class out of the file management it inherits.

    Some providers subclass a parent for its chat behavior while the underlying
    service has no Files API (e.g. `OpenAIAzureProvider` subclasses
    `OpenAIProvider`). Decorating such a subclass restores the `Provider` base
    methods, which raise `NotImplementedError`.

    Every `file_*` method is opted out, so adding one to `Provider` later can't
    leave these subclasses silently inheriting an implementation their client
    can't serve.
    """
    for name, member in vars(Provider).items():
        if name.startswith("file_"):
            setattr(cls, name, member)
    return cls


def match_model_id(model: str, ids: Sequence[str]) -> int | None:
    """
    Find the index in `ids` that best identifies `model`, or `None`.

    An exact match on `model` always wins. Otherwise: Ollama drops a model's
    default `:latest` tag when listing it; Google (and OpenRouter) list a
    model under a `<namespace>/<model>` resource name while callers pass the
    bare model; and Anthropic lists older models only as dated snapshots
    (e.g. `claude-sonnet-4-5` matching `claude-sonnet-4-5-20250929`, or the
    most recent snapshot if there are several). A match against more than one
    id is ambiguous, so it's treated as no match at all.
    """
    if model in ids:
        return ids.index(model)

    stripped = model.removesuffix(":latest")
    if stripped != model and stripped in ids:
        return ids.index(stripped)

    prefixed = [i for i, id_ in enumerate(ids) if id_.endswith(f"/{stripped}")]
    if len(prefixed) == 1:
        return prefixed[0]

    snapshot_re = re.compile(rf"^{re.escape(stripped)}-(\d{{8}})$")
    snapshots = [
        (m.group(1), i) for i, id_ in enumerate(ids) if (m := snapshot_re.match(id_))
    ]
    if not snapshots:
        return None
    return max(snapshots)[1]


def warn_provider_model_deprecated() -> None:
    warnings.warn(
        "`Provider.model` is deprecated; use `Chat.model` or "
        "`Chat.get_model_object()` instead.",
        DeprecationWarning,
        stacklevel=3,
    )
