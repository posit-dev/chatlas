from __future__ import annotations

import copy
import inspect
import os
import sys
import time
import traceback
import warnings
from contextlib import aclosing, closing, contextmanager
from pathlib import Path
from threading import Thread
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Generator,
    Generic,
    Iterator,
    Literal,
    Optional,
    Sequence,
    TypeVar,
    Union,
    cast,
    overload,
)

import orjson
from pydantic import BaseModel

from ._callbacks import CallbackManager
from ._content import (
    PROVIDER_ANNOTATION_TYPES,
    Content,
    ContentCitation,
    ContentImageInline,
    ContentInput,
    ContentJson,
    ContentText,
    ContentThinking,
    ContentThinkingDelta,
    ContentToolRequest,
    ContentToolRequestFetch,
    ContentToolRequestSearch,
    ContentToolResponseFetch,
    ContentToolResponseSearch,
    ContentToolResult,
    ToolInfo,
)
from ._display import (
    DEFAULT_IMAGE_MAX_LINES,
    DEFAULT_THINKING_MAX_LINES,
    DEFAULT_TOOL_RESULT_MAX_HEIGHT,
    DEFAULT_TOOL_RESULT_MAX_LINES,
    DEFAULT_WEB_ACTIVITY_MAX_SOURCES,
    EchoDisplayOptions,
    IPyMarkdownDisplay,
    LiveMarkdownDisplay,
    MarkdownDisplay,
    MockMarkdownDisplay,
)
from ._logging import log_tool_error
from ._mcp_config import read_mcp_config
from ._mcp_manager import (
    HTTPSessionInfo,
    LegacyMCPServerError,
    MCPSessionManager,
    SessionInfo,
    STDIOSessionInfo,
    stop_sessions,
    stop_sessions_async,
    try_import_mcp,
)
from ._model import Model, copy_model
from ._otel import AgentOtel, ChatOtel, ToolOtel, activate_span
from ._provider import (
    ModelInfo,
    Provider,
    StandardModelParams,
    SubmitInputArgsT,
    match_model_id,
)
from ._rag import SegmentedAnswer, SegmentsDecoder
from ._round import Round
from ._round import get_rounds as _get_rounds
from ._stream_controller import StreamController
from ._tokens import tokens_log
from ._tool_context import ToolContext, with_tool_context
from ._tools import Tool, ToolBuiltIn, ToolRejectError
from ._turn import (
    AssistantTurn,
    StructuredOutputError,
    SystemTurn,
    Turn,
    UserTurn,
    caller_stacklevel,
    check_finish_reason,
    normalize_turns_for_provider,
    user_turn,
)
from ._turn_accumulator import TurnAccumulator
from ._typing_extensions import TypedDict, TypeGuard
from ._utils import (
    MISSING,
    MISSING_TYPE,
    BlockingCall,
    default_if_missing,
    html_escape,
    run_coro_sync,
    wrap_async,
)

if TYPE_CHECKING:
    import httpx2
    from inspect_ai.model import ChatMessage as InspectChatMessage
    from inspect_ai.solver import TaskState as InspectTaskState
    from opentelemetry.trace import Span

    from ._content import ToolAnnotations
    from ._files import FileManager
    from ._rag import RagManager


class TokensDict(TypedDict):
    """
    A TypedDict representing the token counts for a turn in the chat.
    This is used to represent the token counts for each turn in the chat.
        `role` represents the role of the turn (i.e., "user" or "assistant").
        `tokens` represents the new tokens used in the turn.
        `tokens_total` represents the total tokens used in the turn.
        Ex. A new user input of 2 tokens is sent, plus 10 tokens of context from prior turns (input and output).
         This would have a `tokens_total` of 12.
    """

    role: Literal["user", "assistant"]
    tokens: int
    tokens_total: int
    tokens_cached: int


CompletionT = TypeVar("CompletionT")

EchoOptions = Literal["output", "all", "none", "text"]

# The values yielded by `.stream()`/`.stream_async()`. Plain text is always
# yielded; the richer content objects only appear when `content="all"`.
StreamedContent = Union[
    str,
    ContentThinkingDelta,
    ContentToolRequest,
    ContentToolResult,
    ContentToolRequestSearch,
    ContentToolResponseSearch,
    ContentToolRequestFetch,
    ContentToolResponseFetch,
    ContentCitation,
]

T = TypeVar("T")
BaseModelT = TypeVar("BaseModelT", bound=BaseModel)


def is_present(value: T | None | MISSING_TYPE) -> TypeGuard[T]:
    return value is not None and not isinstance(value, MISSING_TYPE)


def display_text(content: "Content") -> "Optional[str]":
    if isinstance(content, ContentText):
        return content.text
    if isinstance(content, (ContentThinking, ContentThinkingDelta)):
        return content.thinking
    return None


class Chat(Generic[SubmitInputArgsT, CompletionT]):
    """
    A chat object that can be used to interact with a language model.

    A `Chat` is an sequence of sequence of user and assistant
    [](`~chatlas.Turn`)s sent to a specific [](`~chatlas.Provider`). A `Chat`
    takes care of managing the state associated with the chat; i.e. it records
    the messages that you send to the server, and the messages that you receive
    back. If you register a tool (i.e. an function that the assistant can call
    on your behalf), it also takes care of the tool loop.

    You should generally not create this object yourself, but instead call
    [](`~chatlas.ChatOpenAI`) or friends instead.
    """

    def __init__(
        self,
        provider: Provider,
        system_prompt: Optional[str] = None,
        kwargs_chat: Optional[SubmitInputArgsT] = None,
        *,
        model: Optional[Model] = None,
    ):
        """
        Create a new chat object.

        Parameters
        ----------
        provider
            A [](`~chatlas.Provider`) object.
        system_prompt
            A system prompt to set the behavior of the assistant.
        kwargs_chat
            Additional arguments to pass to the provider when submitting input.
            These arguments persist across all chat interactions and will be
            merged with any kwargs passed to individual methods like `chat()` or
            `stream()`. They also take precedence over any parameters set via
            `set_model_params()`. Stored on the chat's [](`~chatlas.types.Model`) as
            `extra_args`.
        model
            The [](`~chatlas.types.Model`) to use.
        """
        if model is not None:
            # The chat owns its Model; don't share settings with the caller's.
            model = copy_model(model)
        elif provider._chat_model is not None:
            # Only the name: settings belong to whichever chat stashed it.
            model = Model(name=provider._chat_model.name)
        else:
            raise ValueError("`model` is required.")
        if kwargs_chat:
            model.extra_args.update(kwargs_chat)
        self._model = model
        self.provider = provider
        provider._chat_model = model
        self._turns: list[Turn] = []
        self.system_prompt = system_prompt
        self._conversation_id: Optional[str] = None

        self._tools: dict[str, Tool | ToolBuiltIn] = {}
        self._rag: Optional["RagManager"] = None
        self._on_tool_request_callbacks = CallbackManager()
        self._on_tool_result_callbacks = CallbackManager()
        self._on_request_start_callbacks = CallbackManager()
        self._on_request_end_callbacks = CallbackManager()
        self._current_display: Optional[MarkdownDisplay] = None
        self.set_echo_options()
        self._mcp_manager = MCPSessionManager()

        # Populated on the first `.get_max_context_length()` call; `MISSING`
        # means it hasn't been attempted yet. A listing that fails isn't
        # cached, so a later call can retry it.
        self._model_listing: list[ModelInfo] | MISSING_TYPE = MISSING

    def close(self) -> None:
        """
        Release resources held by this chat's provider (e.g., HTTP connection
        pools, database sessions), and close any MCP servers.

        This is useful in long-lived applications (e.g., Shiny, FastAPI) that
        create a `Chat` per session and need to release resources when the
        session ends.

        Safe to call multiple times. Providers only close resources they
        created themselves; clients or connections supplied by the caller are
        left open.

        Examples
        --------
        In a Shiny app, close the chat when the session ends:

        ```python
        from chatlas import ChatSnowflake

        chat = ChatSnowflake(model="llama3.1-70b")
        session.on_ended(chat.close)
        ```
        """
        self._mcp_manager.close_sessions(self._mcp_manager.open_session_names)
        self.provider.close()

    async def close_async(self) -> None:
        """
        Asynchronous variant of `close()`.

        Like `close()`, this releases the provider's resources and closes any
        MCP servers.
        """
        await self._mcp_manager.close_sessions_async(
            self._mcp_manager.open_session_names
        )
        await self.provider.close_async()

    def __enter__(self):
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close_async()

    def list_models(self) -> list[ModelInfo]:
        """
        List all models available for the provider.

        This method returns detailed information about all models supported by the provider,
        including model IDs, pricing information, creation dates, and other metadata. This is
        useful for discovering available models and their characteristics without needing to
        consult provider documentation.

        Examples
        --------
        Get all available models:

        ```python
        from chatlas import ChatOpenAI

        chat = ChatOpenAI()
        models = chat.list_models()
        print(f"Found {len(models)} models")
        print(f"First model: {models[0]['id']}")
        ```

        View models in a table format:

        ```python
        import pandas as pd
        from chatlas import ChatAnthropic

        chat = ChatAnthropic()
        df = pd.DataFrame(chat.list_models())
        print(df[["id", "input", "output"]].head())  # Show pricing info
        ```

        Find models by criteria:

        ```python
        from chatlas import ChatGoogle

        chat = ChatGoogle()
        models = chat.list_models()

        # Find cheapest input model
        cheapest = min(models, key=lambda m: m.get("input", float("inf")))
        print(f"Cheapest model: {cheapest['id']}")
        ```

        Returns
        -------
        list[ModelInfo]
            A list of ModelInfo dictionaries containing model information. Each dictionary
            contains:

            - `id` (str): The model identifier to use with the Chat constructor
            - `name` (str, optional): Human-readable model name
            - `input` (float, optional): Cost per input token in USD per million tokens
            - `output` (float, optional): Cost per output token in USD per million tokens
            - `cached_input` (float, optional): Cost per cached input token in USD per million tokens
            - `created_at` (date, optional): Date the model was created
            - `owned_by` (str, optional): Organization that owns the model
            - `provider` (str, optional): Model provider name
            - `size` (int, optional): Model size in bytes
            - `max_context_length` (int, optional): The model's maximum context
              length in tokens, as reported by the provider
            - `url` (str, optional): URL with more information about the model

            The list is typically sorted by creation date (most recent first).

        Note
        ----
        Not all providers support this method. Some providers may raise NotImplementedError
        with information about where to find model listings online.
        """
        return self.provider.list_models()

    def get_max_context_length(self) -> int | None:
        """
        The maximum context length (in tokens) for the chat's current model,
        as reported by the provider.

        Compare it against `.token_count(include="complete")` to see how
        much of a model's context window a conversation has used. Local
        servers like Ollama may run a model with a smaller context window
        than this maximum, depending on their configuration.

        The first call lists the provider's models, which costs a request to
        its model listing endpoint; the result is cached for the life of this
        `Chat`. Switching `.model` doesn't require a new request, since the
        cached listing already covers every model the provider offers.

        Returns
        -------
        int | None
            The maximum context length in tokens, or `None` if the provider
            doesn't support `.list_models()`, or doesn't report a maximum
            context length for the current model.

        Examples
        --------
        ```python
        from chatlas import ChatAnthropic

        chat = ChatAnthropic()
        chat.chat("What is 1 + 1?")
        used = chat.token_count(include="complete")
        print(f"{used} / {chat.get_max_context_length()}")
        ```
        """
        models = self._cached_model_listing()
        if models is None:
            return None

        idx = match_model_id(self._model.name, [m["id"] for m in models])
        if idx is None:
            return None

        return models[idx].get("max_context_length")

    def _cached_model_listing(self) -> list[ModelInfo] | None:
        if not isinstance(self._model_listing, MISSING_TYPE):
            return self._model_listing

        try:
            models = self.provider.list_models()
        except Exception:
            return None

        self._model_listing = models
        return models

    def get_turns(
        self,
        *,
        include_system_prompt: bool = False,
        tool_result_role: Literal["assistant", "user"] = "user",
    ) -> list[Turn]:
        """
        Get all the turns (i.e., message contents) in the chat.

        Parameters
        ----------
        include_system_prompt
            Whether to include the system prompt in the turns.
        tool_result_role
            The role to assign to turns containing tool results. By default,
            tool results are assigned a role of "user" since they represent
            information provided to the assistant. If set to "assistant" tool
            result content (plus the surrounding assistant turn contents) is
            collected into a single assistant turn. This is convenient for
            display purposes and more generally if you want the tool calling
            loop to be contained in a single turn.
        """

        if not self._turns:
            return self._turns

        if not include_system_prompt and isinstance(self._turns[0], SystemTurn):
            turns = self._turns[1:]
        else:
            turns = self._turns

        if tool_result_role == "user":
            return turns

        if tool_result_role != "assistant":
            raise ValueError(
                f"Expected `tool_result_role` to be one of 'user' or 'assistant', not '{tool_result_role}'"
            )

        # If a turn is purely a tool result, change its role
        turns2: list[Turn] = []
        for turn in turns:
            turn2 = turn
            if all(isinstance(c, ContentToolResult) for c in turn.contents):
                if tool_result_role == "assistant":
                    turn2 = AssistantTurn(contents=turn.contents)
            turns2.append(turn2)

        # If two consecutive turns have the same role (i.e., assistant), collapse them into one
        final_turns: list[Turn] = []
        for x in turns2:
            if not final_turns:
                final_turns.append(x)
                continue
            if x.role != final_turns[-1].role:
                final_turns.append(x)
            else:
                previous = final_turns[-1]
                final_turns[-1] = previous.model_copy(
                    update={"contents": [*previous.contents, *x.contents]}
                )

        return final_turns

    @overload
    def get_last_turn(self) -> AssistantTurn[CompletionT] | None: ...

    @overload
    def get_last_turn(
        self, *, role: Literal["assistant"]
    ) -> AssistantTurn[CompletionT] | None: ...

    @overload
    def get_last_turn(self, *, role: Literal["user"]) -> UserTurn | None: ...

    @overload
    def get_last_turn(self, *, role: Literal["system"]) -> SystemTurn | None: ...

    def get_last_turn(
        self,
        *,
        role: Literal["assistant", "user", "system"] = "assistant",
    ) -> Turn | None:
        """
        Get the last turn in the chat with a specific role.

        Parameters
        ----------
        role
            The role of the turn to return.
        """
        for turn in reversed(self._turns):
            if turn.role == role:
                return turn
        return None

    def get_rounds(self, *, include_system_prompt: bool = False) -> list[Round]:
        """
        Get the conversation grouped into logical [](`~chatlas.Round`)s.

        Each `Round` pairs a user turn with the assistant and tool-result
        turns it produced, including any tool-calling loop. This is a
        read-only view derived from `.get_turns()`: it doesn't change how
        turns are stored or submitted to the provider.

        Parameters
        ----------
        include_system_prompt
            Whether to include system turns in the rounds. When `False` (the
            default), all system turns are dropped. When `True`, each system
            turn is folded into the `input` of the round it precedes.
        """
        turns = self.get_turns(include_system_prompt=True)
        if not include_system_prompt:
            turns = [t for t in turns if not isinstance(t, SystemTurn)]
        return _get_rounds(turns)

    def get_last_round(self, *, include_system_prompt: bool = True) -> Round | None:
        """
        Get the last [](`~chatlas.Round`) of conversation.

        Note that, by default, system prompt turns are included: this is
        equivalent to the last item of `.get_rounds(include_system_prompt=True)`.

        Parameters
        ----------
        include_system_prompt
            Whether to fold a preceding system turn into the round's
            `input`. See `.get_rounds()`.

        Returns
        -------
        Round | None
            The last round, or `None` if no rounds have occurred.
        """
        rounds = self.get_rounds(include_system_prompt=include_system_prompt)
        return rounds[-1] if rounds else None

    def set_turns(self, turns: Sequence[Turn]):
        """
        Set the turns of the chat.

        Replaces the current chat history state (i.e., turns) with the provided turns.
        This can be useful for:
            * Clearing (or trimming) the chat history (i.e., `.set_turns([])`).
            * Restoring context from a previous chat.

        Parameters
        ----------
        turns
            The turns to set. Turns with the role "system" are not allowed.
        """
        if any(isinstance(x, SystemTurn) for x in turns):
            idx = next(i for i, x in enumerate(turns) if isinstance(x, SystemTurn))
            raise ValueError(
                f"Turn {idx} has a role 'system', which is not allowed. "
                "The system prompt must be set separately using the `.system_prompt` property. "
                "Consider removing this turn and setting the `.system_prompt` separately "
                "if you want to change the system prompt."
            )

        turns_list = list(turns)
        # Preserve the system prompt if it exists
        if self._turns and isinstance(self._turns[0], SystemTurn):
            turns_list.insert(0, self._turns[0])
        self._turns = turns_list

    def add_turn(self, turn: Turn):
        """
        Add a turn to the chat.

        Parameters
        ----------
        turn
            The turn to add. Turns with the role "system" are not allowed.
        """
        if isinstance(turn, SystemTurn):
            raise ValueError(
                "Turns with the role 'system' are not allowed. "
                "The system prompt must be set separately using the `.system_prompt` property."
            )
        self._turns.append(turn)

    def _complete_assistant_turns(self) -> list[AssistantTurn]:
        return [
            t for t in self._turns if isinstance(t, AssistantTurn) and not t.is_partial
        ]

    @property
    def system_prompt(self) -> str | None:
        """
        A property to get (or set) the system prompt for the chat.

        Returns
        -------
        str | None
            The system prompt (if any).
        """
        if self._turns and isinstance(self._turns[0], SystemTurn):
            return self._turns[0].text
        return None

    @system_prompt.setter
    def system_prompt(self, value: str | None):
        if self._turns and isinstance(self._turns[0], SystemTurn):
            self._turns.pop(0)
        if value is not None:
            self._turns.insert(0, SystemTurn(value))

    @property
    def files(self) -> "FileManager":
        """
        Manage files hosted by this chat's provider.

        Upload a file once and reference it across turns without re-sending its
        bytes. Only OpenAI, Anthropic, and Google chats support this; others
        raise `NotImplementedError`.
        """
        from ._files import FileManager

        return FileManager(self.provider)

    @property
    def rag(self) -> "RagManager":
        """
        Configure retrieval-augmented answers with citations.

        Register a retrieval store (e.g. a raghilda store) once; afterwards
        `.chat()` and `.stream()` answers cite the store's documents. See the
        RAG article for details, including per-provider citation fidelity.
        """
        from ._rag import RagManager

        if self._rag is None:
            self._rag = RagManager(self)
        return self._rag

    @property
    def model(self) -> str:
        """
        A property to get (or set) the model used by the chat.

        Setting this updates the model for subsequent requests. The model name
        is not validated, so make sure it's a valid model for the chat's
        provider. Note that some providers (e.g., `ChatPosit()`) dispatch to a
        different API flavor based on the model name; setting a model from
        another flavor swaps out the underlying provider accordingly.

        Returns
        -------
        str
            The model currently used by the chat.
        """
        return self._model.name

    @model.setter
    def model(self, value: str):
        old_provider = self.provider
        new_provider = old_provider.set_model(value)
        self._model.name = value
        if new_provider is not old_provider:
            # Don't close the old one: copies of this chat may still be using it
            new_provider._chat_model = self._model
        self.provider = new_provider

    def get_model_object(self) -> Model:
        """
        Get the chat's [](`~chatlas.types.Model`).

        This is for expert use: most of the time, [](`~chatlas.Chat.model`),
        [](`~chatlas.Chat.set_model_params`), and `kwargs_chat` are all you
        need. The returned object is a copy, so changing it doesn't affect the
        chat; use those instead.
        """
        return copy_model(self._model)

    @property
    def kwargs_chat(self) -> SubmitInputArgsT:
        """
        Additional arguments sent with every request (see `Chat(kwargs_chat=)`).
        """
        return cast("SubmitInputArgsT", self._model.extra_args)

    @kwargs_chat.setter
    def kwargs_chat(self, value: SubmitInputArgsT):
        self._model.extra_args = dict(value)

    @property
    def conversation_id(self) -> str | None:
        """
        A property to get (or set) an identifier for the current conversation.

        When set, it is recorded as the `gen_ai.conversation.id` attribute on
        OpenTelemetry spans emitted for subsequent model calls. Set to `None`
        to clear.

        Developer-facing: intended for frameworks that manage conversation
        history (e.g., Shiny apps). chatlas never generates an identifier on
        its own.

        Returns
        -------
        str | None
            The conversation identifier (if any).
        """
        return self._conversation_id

    @conversation_id.setter
    def conversation_id(self, value: str | None):
        if value is not None and not isinstance(value, str):
            raise TypeError(
                "conversation_id must be a string or None, "
                f"not {type(value).__name__}."
            )
        self._conversation_id = value

    def get_tokens(self) -> list[TokensDict]:
        """
        Get the tokens for each turn in the chat.

        Returns
        -------
        list[TokensDict]
             A list of dictionaries with the token counts for each (non-system) turn

        Raises
        ------
        ValueError
            If an assistant turn doesn't contain token counts. This may happen
            if the chat history is manually set (i.e., `.set_turns()`). In
            this case, you can inspect the "raw" token values via the
            `.get_turns()` method (each turn has a `.tokens` attribute).
        """

        # Only complete assistant turns carry token counts, and each one's
        # input count is cumulative over everything sent so far, so the
        # implied user tokens for a round trip is the difference between
        # consecutive requests. Driving the computation off assistant turns
        # (rather than assuming strict user/assistant alternation) means
        # trailing user turns, consecutive assistant turns, and partial
        # (interrupted) assistant turns don't trip it up.
        assistants = self._complete_assistant_turns()

        if len(assistants) == 0:
            return []

        err_info = (
            "This can happen if the chat history is manually set (i.e., `.set_turns()`). "
            "Consider getting the 'raw' token values via the `.get_turns()` method "
            "(each turn has a `.tokens` attribute)."
        )

        res: list[TokensDict] = []
        prev: AssistantTurn | None = None
        for curr in assistants:
            if curr.tokens is None:
                raise ValueError(
                    "Expected assistant turns to contain token counts. " + err_info
                )
            input_tokens, output_tokens, cached_tokens = curr.tokens
            # Providers report cache reads separately, but they still occupy context.
            total_input = input_tokens + cached_tokens
            implied_input = total_input
            if prev is not None and prev.tokens is not None:
                implied_input -= sum(prev.tokens)
            res.append(
                {
                    "role": "user",
                    "tokens": implied_input,
                    "tokens_cached": cached_tokens,
                    "tokens_total": total_input,
                }
            )
            res.append(
                {
                    "role": "assistant",
                    # The token count for the assistant response
                    "tokens": output_tokens,
                    "tokens_cached": 0,
                    # Total tokens = Total Assistant tokens used in the turn
                    "tokens_total": output_tokens,
                }
            )
            prev = curr

        return res

    def get_cost(
        self,
        include: Literal["all", "last"] = "all",
        token_price: Optional[tuple[float, float, float]] = None,
    ) -> float:
        """
        Estimate the cost of the chat.

        Note
        ----
        This is a rough estimate, treat it as such. Providers may change their
        pricing frequently and without notice.

        Parameters
        ----------
        include
            One of the following (default is "all"):
              - `"all"`: Return the total cost of all turns in the chat.
              - `"last"`: Return the cost of the last turn in the chat.
        token_price
            Custom prices in USD per million tokens, given as
            `(input, output, cache_read)`. Cache writes use the input price.

        Returns
        -------
        float
            The cost of the chat, in USD.
        """

        assistant_turns = self._complete_assistant_turns()

        if len(assistant_turns) == 0:
            return 0.0

        if include not in ("all", "last"):
            raise ValueError(
                f"Expected `include` to be one of 'all' or 'last', not '{include}'"
            )

        def compute_turn_cost(turn: AssistantTurn) -> float:
            from ._tokens import get_token_cost

            tokens = turn.tokens

            # When user provides token_price, only tokens are required
            if token_price:
                if tokens is None:
                    raise ValueError(
                        "Can't compute cost with `token_price` without `AssistantTurn` "
                        "having `.tokens` information."
                    )
                return (
                    (tokens[0] * token_price[0] / 1e6)
                    + (tokens[1] * token_price[1] / 1e6)
                    + (tokens[2] * token_price[2] / 1e6)
                )

            # Use pre-computed cost if available
            if turn.cost is not None:
                return turn.cost

            # Try to compute cost from pricing database
            if tokens is not None:
                cost = get_token_cost(self.provider.name, self._model.name, tokens)
                if cost is not None:
                    return cost
                raise KeyError(
                    f"We could not locate pricing information for model "
                    f"'{self._model.name}' from provider '{self.provider.name}'. "
                    "Try `chatlas.update_model_prices()` to download the latest "
                    "prices, or specify the pricing in `token_price`."
                )

            raise ValueError(
                "Don't know how to compute cost without `AssistantTurn` "
                "having `.tokens` or `.cost` information."
            )

        if include == "all":
            return sum(compute_turn_cost(turn) for turn in assistant_turns)

        return compute_turn_cost(assistant_turns[-1])

    def token_count(
        self,
        *args: ContentInput,
        include: Literal["new", "complete"] = "new",
        data_model: Optional[type[BaseModel]] = None,
    ) -> int:
        """
        Get an estimated token count for the given input.

        Estimate the token size of input content. This can help determine whether input(s)
        and/or conversation history (i.e., `.get_turns()`) should be reduced in size before
        sending it to the model.

        Parameters
        ----------
        args
            The input to get a token count for.
        include
            What to include in the count. `"new"` (default) counts only the
            content in `args` plus any registered tools. `"complete"` estimates
            the total input tokens for the next request, adding the system
            prompt and conversation history (`.get_turns()`). Exactly what
            each mode counts is provider-dependent; see the Note below.
        data_model
            If the input is meant for data extraction (i.e., `.chat_structured()`), then
            this should be the Pydantic model that describes the structure of the data to
            extract.

        Returns
        -------
        int
            The token count for the input.

        Note
        ----
        The token count is an estimate, and what it accounts for depends on the
        provider:

        - `ChatOpenAI()` (Responses API) and `ChatAnthropic()` use the provider's
          token-counting endpoint and account for registered tools (and, with
          `include="complete"`, the system prompt and conversation history).
        - `ChatGoogle()` uses Google's token-counting endpoint but counts only the
          message contents: it does not account for registered tools or the system
          prompt (a limitation of the `google-genai` SDK's `count_tokens` on the
          Gemini Developer API). With `include="complete"` the count reflects
          conversation history but not the system prompt.
        - `ChatOpenAICompletions()` and other OpenAI-compatible providers fall back
          to a local `tiktoken` estimate that does not account for tools.

        Examples
        --------
        ```python
        from chatlas import ChatAnthropic

        chat = ChatAnthropic()
        # Estimate the token count before sending the input
        print(chat.token_count("What is 2 + 2?"))

        # Once input is sent, you can get the actual input and output
        # token counts from the chat object
        chat.chat("What is 2 + 2?", echo="none")
        print(chat.token_usage())
        ```
        """

        return self.provider.token_count(
            self._token_count_turns(include, *args),
            model=self._model,
            tools=self._tools,
            data_model=data_model,
        )

    async def token_count_async(
        self,
        *args: ContentInput,
        include: Literal["new", "complete"] = "new",
        data_model: Optional[type[BaseModel]] = None,
    ) -> int:
        """
        Get an estimated token count for the given input asynchronously.

        Estimate the token size of input content. This can help determine whether input(s)
        and/or conversation history (i.e., `.get_turns()`) should be reduced in size before
        sending it to the model.

        Parameters
        ----------
        args
            The input to get a token count for.
        include
            What to include in the count. `"new"` (default) counts only the
            content in `args` plus any registered tools. `"complete"` estimates
            the total input tokens for the next request, adding the system
            prompt and conversation history (`.get_turns()`). Exactly what
            each mode counts is provider-dependent; see the Note below.
        data_model
            If this input is meant for data extraction (i.e., `.chat_structured_async()`),
            then this should be the Pydantic model that describes the structure of the data
            to extract.

        Returns
        -------
        int
            The token count for the input.

        Note
        ----
        The token count is an estimate, and what it accounts for depends on the
        provider:

        - `ChatOpenAI()` (Responses API) and `ChatAnthropic()` use the provider's
          token-counting endpoint and account for registered tools (and, with
          `include="complete"`, the system prompt and conversation history).
        - `ChatGoogle()` uses Google's token-counting endpoint but counts only the
          message contents: it does not account for registered tools or the system
          prompt (a limitation of the `google-genai` SDK's `count_tokens` on the
          Gemini Developer API). With `include="complete"` the count reflects
          conversation history but not the system prompt.
        - `ChatOpenAICompletions()` and other OpenAI-compatible providers fall back
          to a local `tiktoken` estimate that does not account for tools.
        """

        return await self.provider.token_count_async(
            self._token_count_turns(include, *args),
            model=self._model,
            tools=self._tools,
            data_model=data_model,
        )

    def _token_count_turns(
        self, include: Literal["new", "complete"], *args: ContentInput
    ) -> list[Turn]:
        if include not in ("new", "complete"):
            raise ValueError(
                f"Expected `include` to be one of 'new' or 'complete', not '{include}'"
            )
        new_turn = user_turn(*args)
        if include == "complete":
            turns = self.get_turns(include_system_prompt=True) + [new_turn]
        else:
            turns = [new_turn]
        return normalize_turns_for_provider(turns)

    def app(
        self,
        *,
        stream: bool = True,
        port: int = 0,
        host: str = "127.0.0.1",
        launch_browser: bool = True,
        bookmark_store: Literal["url", "server", "disable"] = "url",
        bg_thread: Optional[bool] = None,
        echo: Optional[EchoOptions] = None,
        content: Literal["text", "all"] = "all",
        history: Optional[bool] = None,
        kwargs: Optional[SubmitInputArgsT] = None,
    ):
        """
        Enter a web-based chat app to interact with the LLM.

        Parameters
        ----------
        stream
            Whether to stream the response (i.e., have the response appear in chunks).
        port
            The port to run the app on (the default is 0, which will choose a random port).
        host
            The host to run the app on (the default is "127.0.0.1").
        launch_browser
            Whether to launch a browser window.
        bookmark_store
            One of the following (default is "url"):
              - `"url"`: Store bookmarks in the URL (default).
              - `"server"`: Store bookmarks on the server (requires a server-side
                storage backend).
              - `"disable"`: Disable bookmarking.
        bg_thread
            Whether to run the app in a background thread. If `None`, the app will
            run in a background thread if the current environment is a notebook.
        echo
            One of the following (defaults to `"none"` when `stream=True` and `"text"` when
            `stream=False`):
              - `"text"`: Echo just the text content of the response.
              - `"output"`: Echo text and tool call content.
              - `"all"`: Echo both the assistant and user turn.
              - `"none"`: Do not echo any content.
        content
            Whether to display text content or all content (i.e., tool calls).
        history
            Whether to enable shinychat's conversation-history feature (a drawer
            for browsing and resuming past conversations, persisted to disk).
            Defaults to `None`, which enables it only when the chat has no
            turns yet.

            shinychat can't fold turns the chat already had before the app
            started (e.g., from earlier `.chat()` calls) into that persisted
            history, so they'd inform the model but never appear in the UI.
            When the chat already has turns, the default instead disables
            history for the session and replays those turns into the UI as
            soon as the app starts. Pass `True` or `False` explicitly to
            override this -- e.g. `True` to keep the history drawer even
            though earlier turns won't be shown.
        kwargs
            Additional keyword arguments to pass to the method used for requesting
            the response.
        """

        try:
            from shiny import App, reactive, run_app, ui
        except ImportError:
            raise ImportError(
                "The `shiny` package is required for the `app()` method. "
                "Install it with `pip install shiny`."
            )

        try:
            from shinychat import Chat, chat_ui
        except ImportError:
            raise ImportError(
                "The `shinychat` package is required for the `app()` method. "
                "Install it with `pip install shinychat`."
            )

        existing_turns = self.get_turns(tool_result_role="assistant")
        history_enabled = history if history is not None else not existing_turns

        def app_ui(x):
            return ui.page_fillable(
                chat_ui("chat"),
                fillable_mobile=True,
            )

        def server(input):  # noqa: A002
            chat_server = Chat("chat", client=self, history=history_enabled)

            if not history_enabled and existing_turns:

                @reactive.effect
                async def _replay_existing_turns():
                    for turn in existing_turns:
                        await chat_server.append_message(turn)

        app = App(app_ui, server)

        def _run_app():
            run_app(app, launch_browser=launch_browser, port=port, host=host)

        # Use bg_thread by default in Jupyter and Positron
        if bg_thread is None:
            from rich.console import Console

            console = Console()
            bg_thread = console.is_jupyter or (os.getenv("POSITRON") == "1")

        if bg_thread:
            thread = Thread(target=_run_app, daemon=True)
            thread.start()
        else:
            _run_app()

        return None

    def console(
        self,
        *,
        echo: EchoOptions = "output",
        stream: bool = True,
        kwargs: Optional[SubmitInputArgsT] = None,
    ):
        """
        Enter a chat console to interact with the LLM.

        To quit, input 'exit' or press Ctrl+C.

        Parameters
        ----------
        echo
            One of the following (default is "output"):
              - `"text"`: Echo just the text content of the response.
              - `"output"`: Echo text and tool call content.
              - `"all"`: Echo both the assistant and user turn.
              - `"none"`: Do not echo any content.
        stream
            Whether to stream the response (i.e., have the response appear in chunks).
        kwargs
            Additional keyword arguments to pass to the method used for requesting
            the response

        Returns
        -------
        None
        """

        print("\nEntering chat console. To quit, input 'exit' or press Ctrl+C.\n")

        while True:
            user_input = input("?> ")
            if user_input.strip().lower() in ("exit", "exit()"):
                break
            print("")
            self.chat(user_input, echo=echo, stream=stream, kwargs=kwargs)
            print("")

    def to_solver(
        self,
        *,
        include_system_prompt: bool = False,
        include_turns: bool = False,
        data_model: type[BaseModel] | None = None,
    ):
        """
        Create an InspectAI solver from this chat.

        Translates this Chat instance into an InspectAI solver function that can
        be used with InspectAI's evaluation framework. This solver will capture
        (and translate) important state from the chat, including the model,
        system prompt, previous turns, registered tools, model parameters, etc.

        Parameters
        ----------
        data_model
            A Pydantic model describing the structure of the data to extract.
            When provided, the solver will use `.chat_structured()` instead of
            `.chat()` to generate responses, and the output completion will be
            JSON serialized from the model instance.
        include_system_prompt
            Whether to include the system prompt in the solver's starting
            messages.
        include_turns
            Whether to include the chat's existing turns in the solver's
            starting messages.

        Note
        ----
        Both `include_system_prompt` and `include_turns` default to `False` since
        `.export_eval()` captures this information already. Therefore,
        including them here would lead to duplication of context in the
        evaluation. However, in some cases you may want to include them, for
        example if you are manually constructing an evaluation dataset that
        does not include this information. Or, if you want to always have the
        same starting context regardless of the evaluation dataset.

        Returns
        -------
        An [InspectAI solver](https://inspect.ai-safety-institute.org.uk/solvers.html)
        function that can be used with InspectAI's evaluation framework.

        Examples
        --------
        First, put this code in a python script, perhaps named `eval_chat.py`

        ```{.python filename="eval_chat.py"}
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

        Then run the evaluation with InspectAI's CLI:

        ```bash
        inspect eval eval_chat.py -T --grader-model openai/gpt-4o
        ```

        Note
        ----
        Learn more about this method and InspectAI's evaluation framework
        in the [Chatlas documentation](https://posit-dev.github.io/chatlas/misc/evals.html).
        """

        from ._inspect import (
            inspect_content_as_chatlas,
            inspect_messages_as_turns,
            try_import_inspect,
        )

        (imodel, isolver, _) = try_import_inspect()

        model = self._model.name

        @isolver.solver(f"chatlas_{self.provider.name}_{model}")
        def _solver():
            async def solve(state: InspectTaskState, generate):
                start_time = time.perf_counter()

                # Fork the chat to avoid mutating the original
                chat_instance = copy.deepcopy(self)

                # Ignore initial turns (by default)
                if not include_turns:
                    chat_instance.set_turns([])

                # Map initial chatlas turns to Inspect message state
                initial_turns = chat_instance.get_turns(
                    include_system_prompt=include_system_prompt
                )
                initial_messages: list["InspectChatMessage"] = []
                for turn in initial_turns:
                    initial_messages.extend(turn.to_inspect_messages(model))

                # N.B. at this point, state.messages can include non-trivial
                # input (e.g., System messages, etc) from the eval dataset
                state.messages = initial_messages + state.messages

                # Separate out system/user/other messages in order to
                # map them appropriately to chatlas state
                system_messages: list["InspectChatMessage"] = []
                other_messages: list["InspectChatMessage"] = []
                user_prompt: "InspectChatMessage | None" = None
                for x in reversed(state.messages):
                    if x.role == "user" and user_prompt is None:
                        user_prompt = x
                    elif x.role == "system":
                        system_messages.append(x)
                    else:
                        other_messages.append(x)

                other_messages.reverse()

                # Sanity check
                if user_prompt is None:
                    raise ValueError("No user prompt found in InspectAI state messages")

                # Set the system prompt on the chat instance
                if len(system_messages) == 1:
                    chat_instance.system_prompt = system_messages[0].text
                elif len(system_messages) > 1:
                    raise ValueError(
                        "Multiple system prompts detected in `.to_solver()`, but chatlas only "
                        "supports a single system prompt. This usually indicates that the system "
                        "prompt is mistakenly included in both the eval dataset (via `.export_eval()`) "
                        "and on the chat instance. Consider dropping the system prompt from "
                        "the chat instance by setting `.to_solver(include_system_prompt=False)`."
                    )

                # Map Inspect message state back to chatlas state
                initial_turns = inspect_messages_as_turns(other_messages)
                chat_instance.set_turns(initial_turns)

                # Map Inspect dataset input to chatlas input content
                input_content = user_prompt.content
                if isinstance(input_content, str):
                    input_content = [input_content]
                input_content = [inspect_content_as_chatlas(x) for x in input_content]

                # Generate the response
                structured_result: BaseModel | None = None
                if data_model is not None:
                    structured_result = await chat_instance.chat_structured_async(
                        *input_content, data_model=data_model, echo="none"
                    )
                else:
                    await chat_instance.chat_async(*input_content, echo="none")

                # Map change in chatlas Turn state back to Inspect message.state
                # (Note: we skip the user prompt turn since it's already included)
                turns = chat_instance.get_turns(include_system_prompt=False)
                usage = imodel.ModelUsage()
                for i in range(len(initial_turns) + 1, len(turns)):
                    turn = turns[i]
                    state.messages.extend(turn.to_inspect_messages(model))
                    if isinstance(turn, AssistantTurn) and turn.tokens:
                        usage += imodel.ModelUsage(
                            input_tokens=turn.tokens[0],
                            output_tokens=turn.tokens[1],
                            total_tokens=turn.tokens[0]
                            + turn.tokens[1]
                            + turn.tokens[2],
                            input_tokens_cache_read=turn.tokens[2],
                        )

                last_message = state.messages[-1]
                if not isinstance(last_message, imodel.ChatMessageAssistant):
                    raise ValueError(
                        "Expected the last message in InspectAI state to be an assistant message"
                    )

                if structured_result is not None:
                    completion = structured_result.model_dump_json()
                else:
                    completion = turns[-1].text

                state.output = imodel.ModelOutput(
                    model=model,
                    choices=[imodel.ChatCompletionChoice(message=last_message)],
                    completion=completion,
                    usage=usage,
                    time=time.perf_counter() - start_time,
                )
                return state

            return solve

        return _solver()

    def chat(
        self,
        *args: ContentInput,
        echo: EchoOptions = "output",
        stream: bool = True,
        kwargs: Optional[SubmitInputArgsT] = None,
    ) -> ChatResponse:
        """
        Generate a response from the chat.

        Parameters
        ----------
        args
            The user input(s) to generate a response from. Each may be a
            string, a `Content` object, or any object implementing
            `.to_content()` (e.g. `FileMetadata` from `chat.files.get()`).
        echo
            One of the following (default is "output"):
              - `"text"`: Echo just the text content of the response.
              - `"output"`: Echo text and tool call content.
              - `"all"`: Echo both the assistant and user turn.
              - `"none"`: Do not echo any content.
        stream
            Whether to stream the response (i.e., have the response appear in
            chunks).
        kwargs
            Additional keyword arguments to pass to the method used for
            requesting the response.

        Returns
        -------
        ChatResponse
            A (consumed) response from the chat. Apply `str()` to this object to
            get the text content of the response.
        """
        turn = user_turn(*args, prior_turns=self.get_turns())

        display = self._markdown_display(echo=echo)

        controller = StreamController()
        response = ChatResponse(
            self._chat_impl(
                turn,
                echo=echo,
                content="text",
                stream=stream,
                kwargs=kwargs,
                controller=controller,
            )
        )

        with display:
            for _ in response:
                pass

        return response

    async def chat_async(
        self,
        *args: ContentInput,
        echo: EchoOptions = "output",
        stream: bool = True,
        kwargs: Optional[SubmitInputArgsT] = None,
    ) -> ChatResponseAsync:
        """
        Generate a response from the chat asynchronously.

        Parameters
        ----------
        args
            The user input(s) to generate a response from. Each may be a
            string, a `Content` object, or any object implementing
            `.to_content()` (e.g. `FileMetadata` from `chat.files.get()`).
        echo
            One of the following (default is "output"):
              - `"text"`: Echo just the text content of the response.
              - `"output"`: Echo text and tool call content.
              - `"all"`: Echo both the assistant and user turn.
              - `"none"`: Do not echo any content.
        stream
            Whether to stream the response (i.e., have the response appear in
            chunks).
        kwargs
            Additional keyword arguments to pass to the method used for
            requesting the response.

        Returns
        -------
        ChatResponseAsync
            A (consumed) response from the chat. Apply `str()` to this object to
            get the text content of the response.
        """
        turn = user_turn(*args, prior_turns=self.get_turns())

        display = self._markdown_display(echo=echo)

        controller = StreamController()
        response = ChatResponseAsync(
            self._chat_impl_async(
                turn,
                echo=echo,
                content="text",
                stream=stream,
                kwargs=kwargs,
                controller=controller,
            ),
        )

        with display:
            async for _ in response:
                pass

        return response

    @overload
    def stream(
        self,
        *args: ContentInput,
        content: Literal["text"] = "text",
        echo: EchoOptions = "none",
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional[SubmitInputArgsT] = None,
        controller: StreamController | None = None,
    ) -> Generator[str, None, None]: ...

    @overload
    def stream(
        self,
        *args: ContentInput,
        content: Literal["all"],
        echo: EchoOptions = "none",
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional[SubmitInputArgsT] = None,
        controller: StreamController | None = None,
    ) -> Generator[StreamedContent, None, None]: ...

    def stream(
        self,
        *args: ContentInput,
        content: Literal["text", "all"] = "text",
        echo: EchoOptions = "none",
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional[SubmitInputArgsT] = None,
        controller: StreamController | None = None,
    ) -> Generator[StreamedContent, None, None]:
        """
        Generate a response from the chat in a streaming fashion.

        Parameters
        ----------
        args
            The user input(s) to generate a response from. Each may be a
            string, a `Content` object, or any object implementing
            `.to_content()` (e.g. `FileMetadata` from `chat.files.get()`).
        content
            Whether to yield just text content or include rich content objects
            (e.g., tool calls) when relevant.
        echo
            One of the following (default is "none"):
              - `"text"`: Echo just the text content of the response.
              - `"output"`: Echo text and tool call content.
              - `"all"`: Echo both the assistant and user turn.
              - `"none"`: Do not echo any content.
        data_model
            A Pydantic model describing the structure of the data to extract.
            When provided, the response will be constrained to match this structure.
            The streamed chunks will be JSON text that, when concatenated, forms
            a valid JSON object matching the model. After consuming the stream,
            use `data_model.model_validate_json("".join(chunks))` to parse the result.
        kwargs
            Additional keyword arguments to pass to the method used for requesting
            the response.
        controller
            A [](`~chatlas.StreamController`) for cooperative stream cancellation.
            When provided, calling `controller.cancel()` stops the stream after the
            current chunk and preserves the partial response in conversation history.
            This is useful for building UIs (e.g., a "stop generating" button) where
            you want to interrupt a response without losing what's been generated so
            far. The same controller can be reused across multiple streams by calling
            `controller.reset()` before starting a new stream.

        Returns
        -------
        Generator
            An (unconsumed) response from the chat. Iterate over this object to
            consume the response.

        Examples
        --------
        ```python
        from chatlas import ChatOpenAI
        from pydantic import BaseModel


        class Person(BaseModel):
            name: str
            age: int


        chat = ChatOpenAI()
        chunks = list(chat.stream("John is 25 years old", data_model=Person))
        person = Person.model_validate_json("".join(chunks))
        ```
        """
        turn = user_turn(*args, prior_turns=self.get_turns())

        display = self._markdown_display(echo=echo)

        controller = as_controller(controller)

        generator = self._chat_impl(
            turn,
            stream=True,
            echo=echo,
            content=content,
            kwargs=kwargs,
            data_model=data_model,
            controller=controller,
        )

        def wrapper() -> Generator[StreamedContent, None, None]:
            try:
                with display:
                    for chunk in generator:
                        yield chunk
            finally:
                generator.close()

        return wrapper()

    @overload
    async def stream_async(
        self,
        *args: ContentInput,
        content: Literal["text"] = "text",
        echo: EchoOptions = "none",
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional[SubmitInputArgsT] = None,
        controller: StreamController | None = None,
    ) -> AsyncGenerator[str, None]: ...

    @overload
    async def stream_async(
        self,
        *args: ContentInput,
        content: Literal["all"],
        echo: EchoOptions = "none",
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional[SubmitInputArgsT] = None,
        controller: StreamController | None = None,
    ) -> AsyncGenerator[StreamedContent, None]: ...

    async def stream_async(
        self,
        *args: ContentInput,
        content: Literal["text", "all"] = "text",
        echo: EchoOptions = "none",
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional[SubmitInputArgsT] = None,
        controller: StreamController | None = None,
    ) -> AsyncGenerator[StreamedContent, None]:
        """
        Generate a response from the chat in a streaming fashion asynchronously.

        Parameters
        ----------
        args
            The user input(s) to generate a response from. Each may be a
            string, a `Content` object, or any object implementing
            `.to_content()` (e.g. `FileMetadata` from `chat.files.get()`).
        content
            Whether to yield just text content or include rich content objects
            (e.g., tool calls) when relevant.
        echo
            One of the following (default is "none"):
              - `"text"`: Echo just the text content of the response.
              - `"output"`: Echo text and tool call content.
              - `"all"`: Echo both the assistant and user turn.
              - `"none"`: Do not echo any content.
        data_model
            A Pydantic model describing the structure of the data to extract.
            When provided, the response will be constrained to match this structure.
            The streamed chunks will be JSON text that, when concatenated, forms
            a valid JSON object matching the model. After consuming the stream,
            use `data_model.model_validate_json("".join(chunks))` to parse the result.
        kwargs
            Additional keyword arguments to pass to the method used for requesting
            the response.
        controller
            A [](`~chatlas.StreamController`) for cooperative stream cancellation.
            When provided, calling `controller.cancel()` stops the stream after the
            current chunk and preserves the partial response in conversation history.
            This is useful for building UIs (e.g., a "stop generating" button) where
            you want to interrupt a response without losing what's been generated so
            far. The same controller can be reused across multiple streams by calling
            `controller.reset()` before starting a new stream.

        Returns
        -------
        AsyncGenerator
            An (unconsumed) response from the chat. Iterate over this object to
            consume the response.

        Examples
        --------
        ```python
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
        """
        turn = user_turn(*args, prior_turns=self.get_turns())

        display = self._markdown_display(echo=echo)

        controller = as_controller(controller)

        generator = self._chat_impl_async(
            turn,
            stream=True,
            echo=echo,
            content=content,
            kwargs=kwargs,
            data_model=data_model,
            controller=controller,
        )

        async def wrapper() -> AsyncGenerator[StreamedContent, None]:
            try:
                with display:
                    async for chunk in generator:
                        yield chunk
            finally:
                await generator.aclose()

        return wrapper()

    def chat_structured(
        self,
        *args: ContentInput,
        data_model: type[BaseModelT],
        echo: EchoOptions = "none",
        stream: bool = False,
        include_tools: bool = True,
        kwargs: Optional[SubmitInputArgsT] = None,
    ) -> BaseModelT:
        """
        Extract structured data.

        Parameters
        ----------
        args
            The input to send to the chatbot. This is typically the text you
            want to extract data from, but it can be omitted if the data is
            obvious from the existing conversation.
        data_model
            A Pydantic model describing the structure of the data to extract.
        echo
            One of the following (default is "none"):
              - `"text"`: Echo just the text content of the response.
              - `"output"`: Echo text and tool call content.
              - `"all"`: Echo both the assistant and user turn.
              - `"none"`: Do not echo any content.
        stream
            Whether to stream the response (i.e., have the response appear in chunks).
        include_tools
            Whether the model can call the chat's registered tools. Set to
            `False` if the provider doesn't support tools with structured output.
        kwargs
            Additional keyword arguments to pass to the method used for requesting
            the response.

        Returns
        -------
        BaseModelT
            An instance of the provided `data_model` containing the extracted data.
        """
        dat = self._submit_and_extract_data(
            *args,
            data_model=data_model,
            echo=echo,
            stream=stream,
            include_tools=include_tools,
            kwargs=kwargs,
        )
        return data_model.model_validate(dat)

    def extract_data(
        self,
        *args: ContentInput,
        data_model: type[BaseModel],
        echo: EchoOptions = "none",
        stream: bool = False,
    ) -> dict[str, Any]:
        """
        Deprecated: use `.chat_structured()` instead.
        """
        warnings.warn(
            "The `extract_data()` method is deprecated and will be removed in a future release. "
            "Use the `chat_structured()` method instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._submit_and_extract_data(
            *args,
            data_model=data_model,
            echo=echo,
            stream=stream,
        )

    def _submit_and_extract_data(
        self,
        *args: ContentInput,
        data_model: type[BaseModel],
        echo: EchoOptions = "none",
        stream: bool = False,
        include_tools: bool = True,
        kwargs: Optional[SubmitInputArgsT] = None,
    ) -> dict[str, Any]:
        display = self._markdown_display(echo=echo)

        response = ChatResponse(
            self._chat_impl(
                user_turn(*args, prior_turns=self.get_turns()),
                data_model=data_model,
                echo=echo,
                content="text",
                stream=stream,
                kwargs=kwargs,
                controller=StreamController(),
                include_tools=include_tools,
            )
        )

        with display:
            for _ in response:
                pass

        turn = self.get_last_turn()
        assert turn is not None

        return Chat._extract_turn_json(turn)

    async def chat_structured_async(
        self,
        *args: ContentInput,
        data_model: type[BaseModelT],
        echo: EchoOptions = "none",
        stream: bool = False,
        include_tools: bool = True,
        kwargs: Optional[SubmitInputArgsT] = None,
    ) -> BaseModelT:
        """
        Extract structured data from the given input asynchronously.

        Parameters
        ----------
        args
            The input to send to the chatbot. This is typically the text you
            want to extract data from, but it can be omitted if the data is
            obvious from the existing conversation.
        data_model
            A Pydantic model describing the structure of the data to extract.
        echo
            One of the following (default is "none"):
              - `"text"`: Echo just the text content of the response.
              - `"output"`: Echo text and tool call content.
              - `"all"`: Echo both the assistant and user turn.
              - `"none"`: Do not echo any content.
        stream
            Whether to stream the response (i.e., have the response appear in chunks).
            Defaults to `True` if `echo` is not "none".
        include_tools
            Whether the model can call the chat's registered tools. Set to
            `False` if the provider doesn't support tools with structured output.
        kwargs
            Additional keyword arguments to pass to the method used for requesting
            the response.

        Returns
        -------
        BaseModelT
            An instance of the provided `data_model` containing the extracted data.
        """
        dat = await self._submit_and_extract_data_async(
            *args,
            data_model=data_model,
            echo=echo,
            stream=stream,
            include_tools=include_tools,
            kwargs=kwargs,
        )
        return data_model.model_validate(dat)

    async def extract_data_async(
        self,
        *args: ContentInput,
        data_model: type[BaseModel],
        echo: EchoOptions = "none",
        stream: bool = False,
        kwargs: Optional[SubmitInputArgsT] = None,
    ) -> dict[str, Any]:
        """
        Deprecated: use `.chat_structured_async()` instead.
        """
        warnings.warn(
            "The `extract_data_async()` method is deprecated and will be removed in a future release. "
            "Use the `chat_structured_async()` method instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return await self._submit_and_extract_data_async(
            *args,
            data_model=data_model,
            echo=echo,
            stream=stream,
            kwargs=kwargs,
        )

    async def _submit_and_extract_data_async(
        self,
        *args: ContentInput,
        data_model: type[BaseModel],
        echo: EchoOptions = "none",
        stream: bool = False,
        include_tools: bool = True,
        kwargs: Optional[SubmitInputArgsT] = None,
    ) -> dict[str, Any]:
        display = self._markdown_display(echo=echo)

        response = ChatResponseAsync(
            self._chat_impl_async(
                user_turn(*args, prior_turns=self.get_turns()),
                data_model=data_model,
                echo=echo,
                content="text",
                stream=stream,
                kwargs=kwargs,
                controller=StreamController(),
                include_tools=include_tools,
            )
        )

        with display:
            async for _ in response:
                pass

        turn = self.get_last_turn()
        assert turn is not None

        return Chat._extract_turn_json(turn)

    @staticmethod
    def _extract_turn_json(turn: AssistantTurn) -> dict[str, Any]:
        res: list[ContentJson] = []
        for x in turn.contents:
            if isinstance(x, ContentJson):
                res.append(x)

        if len(res) != 1:
            raise ValueError(
                f"Data extraction failed: {len(res)} data results received."
            )

        json = res[0]
        return json.value

    def set_model_params(
        self,
        *,
        temperature: float | None | MISSING_TYPE = MISSING,
        top_p: float | None | MISSING_TYPE = MISSING,
        top_k: int | None | MISSING_TYPE = MISSING,
        frequency_penalty: float | None | MISSING_TYPE = MISSING,
        presence_penalty: float | None | MISSING_TYPE = MISSING,
        seed: int | None | MISSING_TYPE = MISSING,
        max_tokens: int | None | MISSING_TYPE = MISSING,
        log_probs: bool | None | MISSING_TYPE = MISSING,
        stop_sequences: list[str] | None | MISSING_TYPE = MISSING,
    ):
        """
        Set common model parameters for the chat.

        A unified interface for setting common model parameters
        across different providers. This method is useful for setting
        parameters that are commonly supported by most providers, such as
        temperature, top_p, etc.

        By default, if the parameter is not set (i.e., set to `MISSING`),
        the provider's default value is used. If you want to reset a
        parameter to its default value, set it to `None`.

        Parameters
        ----------
        temperature
            Temperature of the sampling distribution.
        top_p
            The cumulative probability for token selection.
        top_k
            The number of highest probability vocabulary tokens to keep.
        frequency_penalty
            Frequency penalty for generated tokens.
        presence_penalty
            Presence penalty for generated tokens.
        seed
            Seed for random number generator.
        max_tokens
            Maximum number of tokens to generate.
        log_probs
            Include the log probabilities in the output?
        stop_sequences
            A character vector of tokens to stop generation on.
        """

        params: StandardModelParams = {}

        # Collect specified parameters
        if is_present(temperature):
            params["temperature"] = temperature
        if is_present(top_p):
            params["top_p"] = top_p
        if is_present(top_k):
            params["top_k"] = top_k
        if is_present(frequency_penalty):
            params["frequency_penalty"] = frequency_penalty
        if is_present(presence_penalty):
            params["presence_penalty"] = presence_penalty
        if is_present(seed):
            params["seed"] = seed
        if is_present(max_tokens):
            params["max_tokens"] = max_tokens
        if is_present(log_probs):
            params["log_probs"] = log_probs
        if is_present(stop_sequences):
            params["stop_sequences"] = stop_sequences

        # Warn about un-supported parameters
        supported = self.provider.supported_model_params()
        unsupported = set(params.keys()) - set(supported)
        if unsupported:
            warnings.warn(
                f"The following parameters are not supported by the provider: {unsupported}. "
                "Please check the provider's documentation for supported parameters.",
                UserWarning,
            )
            # Drop the unsupported parameters
            for key in unsupported:
                del params[key]

        # Drop parameters that are set to None
        discard = []
        if temperature is None:
            discard.append("temperature")
        if top_p is None:
            discard.append("top_p")
        if top_k is None:
            discard.append("top_k")
        if frequency_penalty is None:
            discard.append("frequency_penalty")
        if presence_penalty is None:
            discard.append("presence_penalty")
        if seed is None:
            discard.append("seed")
        if max_tokens is None:
            discard.append("max_tokens")
        if log_probs is None:
            discard.append("log_probs")
        if stop_sequences is None:
            discard.append("stop_sequences")

        for key in discard:
            if key in self._model.params:
                del self._model.params[key]

        # Update the standard model parameters
        self._model.params.update(params)

    def _register_session_tools(self, session_info: "SessionInfo") -> None:
        overlapping_tools = set(self._tools.keys()) & set(session_info.tools)
        if overlapping_tools:
            raise ValueError(
                f"The following tools are already registered: {overlapping_tools}. "
                "Consider providing a namespace when registering this MCP server "
                "to avoid name collisions."
            )
        self._tools.update(session_info.tools)

    @overload
    async def register_mcp_tools_async(
        self,
        *,
        url: str,
        headers: Optional[dict[str, str]] = None,
        http_client: Optional[Callable[[], httpx2.AsyncClient]] = None,
        name: Optional[str] = None,
        include_tools: Sequence[str] = (),
        exclude_tools: Sequence[str] = (),
        namespace: Optional[str] = None,
    ) -> None: ...

    @overload
    async def register_mcp_tools_async(
        self,
        *,
        command: str,
        args: Optional[list[str]] = None,
        env: Optional[dict[str, str]] = None,
        cwd: Optional[str | Path] = None,
        name: Optional[str] = None,
        include_tools: Sequence[str] = (),
        exclude_tools: Sequence[str] = (),
        namespace: Optional[str] = None,
    ) -> None: ...

    @overload
    async def register_mcp_tools_async(
        self,
        *,
        config: str | Path,
        servers: Optional[str | Sequence[str]] = None,
        include_tools: Sequence[str] = (),
        exclude_tools: Sequence[str] = (),
        namespace: Optional[str] = None,
    ) -> None: ...

    async def register_mcp_tools_async(
        self,
        *,
        url: Optional[str] = None,
        command: Optional[str] = None,
        args: Optional[list[str]] = None,
        env: Optional[dict[str, str]] = None,
        cwd: Optional[str | Path] = None,
        headers: Optional[dict[str, str]] = None,
        http_client: Optional[Callable[[], httpx2.AsyncClient]] = None,
        config: Optional[str | Path] = None,
        servers: Optional[str | Sequence[str]] = None,
        name: Optional[str] = None,
        include_tools: Sequence[str] = (),
        exclude_tools: Sequence[str] = (),
        namespace: Optional[str] = None,
    ):
        """
        Register tools from an MCP server (async).

        The async counterpart of `.register_mcp_tools()`, for async code (e.g.,
        a Shiny app). It takes the same parameters.

        See Also
        --------
        * `.register_mcp_tools()` : The same, for synchronous code, with a
          description of each parameter.
        * `.unregister_mcp_tools_async()` : Remove registered MCP tools, and close any
          connections to their servers.

        Examples
        --------

        Launch a stdio MCP server (here, the
        [MCP Fetch server](https://github.com/modelcontextprotocol/servers/tree/main/src/fetch))
        and use its tools:

        ```python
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

        Or connect to an MCP server that's already running over HTTP:

        ```python
        await chat.register_mcp_tools_async(url="http://localhost:8000/mcp")
        ```
        """
        infos = mcp_session_infos(
            url=url,
            command=command,
            args=args,
            env=env,
            cwd=cwd,
            headers=headers,
            http_client=http_client,
            config=config,
            servers=servers,
            name=name,
            include_tools=include_tools,
            exclude_tools=exclude_tools,
            namespace=namespace,
        )
        registered: list[str] = []
        try:
            for info in infos:
                await self._register_mcp_tools_async_impl(info)
                registered.append(info.name)
        except BaseException:
            if registered:
                await self.unregister_mcp_tools_async(registered)
            raise

    @overload
    def register_mcp_tools(
        self,
        *,
        url: str,
        headers: Optional[dict[str, str]] = None,
        http_client: Optional[Callable[[], httpx2.AsyncClient]] = None,
        name: Optional[str] = None,
        include_tools: Sequence[str] = (),
        exclude_tools: Sequence[str] = (),
        namespace: Optional[str] = None,
    ) -> None: ...

    @overload
    def register_mcp_tools(
        self,
        *,
        command: str,
        args: Optional[list[str]] = None,
        env: Optional[dict[str, str]] = None,
        cwd: Optional[str | Path] = None,
        name: Optional[str] = None,
        include_tools: Sequence[str] = (),
        exclude_tools: Sequence[str] = (),
        namespace: Optional[str] = None,
    ) -> None: ...

    @overload
    def register_mcp_tools(
        self,
        *,
        config: str | Path,
        servers: Optional[str | Sequence[str]] = None,
        include_tools: Sequence[str] = (),
        exclude_tools: Sequence[str] = (),
        namespace: Optional[str] = None,
    ) -> None: ...

    def register_mcp_tools(
        self,
        *,
        url: Optional[str] = None,
        command: Optional[str] = None,
        args: Optional[list[str]] = None,
        env: Optional[dict[str, str]] = None,
        cwd: Optional[str | Path] = None,
        headers: Optional[dict[str, str]] = None,
        http_client: Optional[Callable[[], httpx2.AsyncClient]] = None,
        config: Optional[str | Path] = None,
        servers: Optional[str | Sequence[str]] = None,
        name: Optional[str] = None,
        include_tools: Sequence[str] = (),
        exclude_tools: Sequence[str] = (),
        namespace: Optional[str] = None,
    ):
        """
        Register tools from an MCP server.

        Connects to a server already running at a `url`, or launches one with a
        `command`. A launched server runs until you call `.close()` (or exit the
        chat's `with` block).

        In async code (e.g., a Shiny app), use `.register_mcp_tools_async()`.

        Pre-requisites
        --------------

        ::: {.callout-note}
        Requires the `mcp` package to be installed. Install it with:

        ```bash
        pip install 'chatlas[mcp]'
        ```
        :::

        Parameters
        ----------
        url
            URL of a running MCP server (e.g., `http://localhost:8000/mcp`).
            Provide one of `url`, `command`, or `config`.
        command
            System command that starts a local (stdio) MCP server (e.g.,
            `python`). Provide one of `url`, `command`, or `config`.
        args
            Arguments to pass to `command` (e.g., `["my_mcp_server.py"]`).
        env
            Environment variables for `command` (e.g., `{"API_KEY": key}`).
            Your own environment variables aren't passed along automatically.
        cwd
            Directory to run `command` in. Defaults to the current one.
        headers
            HTTP headers to send to `url` (e.g.,
            `{"Authorization": f"Bearer {token}"}`).
        http_client
            A function that returns a new `httpx2.AsyncClient` for connecting to
            `url`, for anything `headers` can't do (e.g., OAuth or a proxy).
            Set a generous read timeout, since tools can be slow to respond.
        config
            Path to a JSON file of MCP servers, in the `mcpServers` format used
            by Claude, Cursor, etc. Use `${VAR}` in the file to refer to an
            environment variable.
        servers
            Names of the servers in `config` to use. By default, all of them.
            Select just one to use `include_tools`, `exclude_tools`, or
            `namespace`.
        name
            A unique name for this MCP server, for use with
            `.unregister_mcp_tools()`. Defaults to the name the server reports.
            Not for use with `config`, where servers already have names.
        include_tools
            Names of the tools to register. By default, all are registered.
        exclude_tools
            Names of tools not to register. Mutually exclusive with
            `include_tools`.
        namespace
            A prefix for tool names (i.e., `namespace_tool_name`), to avoid
            collisions with other tools. The LLM sees it, so make it meaningful.

        Returns
        -------
        None

        See Also
        --------
        * `.register_mcp_tools_async()` : Register tools from an MCP server
          from async code.
        * `.unregister_mcp_tools()` : Remove registered MCP tools, and close any
          connections to their servers.

        Examples
        --------

        Assuming you have a Python script `my_mcp_server.py` that implements an
        MCP server like so:

        ```python
        from mcp.server.mcpserver import MCPServer

        app = MCPServer("my_server")


        @app.tool(description="Add two numbers.")
        def add(x: int, y: int) -> int:
            return x + y


        app.run(transport="stdio")
        ```

        You can register its tools with the chat as follows:

        ```python
        from chatlas import ChatOpenAI

        with ChatOpenAI() as chat:
            chat.register_mcp_tools(command="python", args=["my_mcp_server.py"])
            chat.chat("What is 2 + 3?")
        ```

        Or, if the server is already running over HTTP (e.g., with
        `app.run(transport="streamable-http")`):

        ```python
        chat.register_mcp_tools(url="http://localhost:8000/mcp")
        ```

        Or, if you have a JSON file of MCP servers:

        ```python
        chat.register_mcp_tools(config="mcp.json")
        ```
        """
        infos = mcp_session_infos(
            url=url,
            command=command,
            args=args,
            env=env,
            cwd=cwd,
            headers=headers,
            http_client=http_client,
            config=config,
            servers=servers,
            name=name,
            include_tools=include_tools,
            exclude_tools=exclude_tools,
            namespace=namespace,
        )
        registered: list[str] = []
        try:
            for info in infos:
                self._register_mcp_tools_sync_impl(info)
                registered.append(info.name)
        except BaseException:
            if registered:
                self.unregister_mcp_tools(registered)
            raise

    def _register_mcp_tools_sync_impl(self, info: SessionInfo) -> None:
        manager = self._mcp_manager

        if isinstance(info, STDIOSessionInfo):
            session_info = manager.register_held_tools(info)
        else:
            try:
                session_info = run_coro_sync(manager.register_stateless_tools(info))
            except LegacyMCPServerError:
                # Handshake-era servers need a held session
                session_info = manager.register_held_tools(info)

        try:
            self._register_session_tools(session_info)
        except ValueError:
            manager.close_sessions([session_info.name])
            raise

    async def _register_mcp_tools_async_impl(self, info: SessionInfo) -> None:
        manager = self._mcp_manager

        if isinstance(info, STDIOSessionInfo):
            session_info = await manager.register_held_tools_async(info)
        else:
            try:
                session_info = await manager.register_stateless_tools(info)
            except LegacyMCPServerError:
                # Handshake-era servers need a held session
                session_info = await manager.register_held_tools_async(info)

        try:
            self._register_session_tools(session_info)
        except ValueError:
            await manager.close_sessions_async([session_info.name])
            raise

    async def register_mcp_tools_http_stream_async(
        self,
        *,
        url: str,
        include_tools: Sequence[str] = (),
        exclude_tools: Sequence[str] = (),
        name: Optional[str] = None,
        namespace: Optional[str] = None,
        transport_kwargs: Optional[dict[str, Any]] = None,
    ):
        """
        Register tools from an MCP server using streamable HTTP transport.

        ::: {.callout-warning}
        Deprecated: use `.register_mcp_tools_async()` (or, from synchronous
        code, `.register_mcp_tools()`) instead.
        :::

        Connects to an MCP server (that communicates over a streamable HTTP
        transport) and registers the available tools. This is useful for
        utilizing tools provided by an MCP server running on a remote server (or
        locally) over HTTP.

        Pre-requisites
        --------------

        ::: {.callout-note}
        Requires the `mcp` package to be installed. Install it with:

        ```bash
        pip install 'chatlas[mcp]'
        ```
        :::

        Parameters
        ----------
        url
            URL endpoint where the Streamable HTTP server is mounted (e.g.,
            `http://localhost:8000/mcp`)
        name
            A unique name for the MCP server session. If not provided, the name
            is derived from the MCP server information. This name is primarily
            useful for cleanup purposes (i.e., to close a particular MCP
            session).
        include_tools
            List of tool names to include. By default, all available tools are
            included.
        exclude_tools
            List of tool names to exclude. This parameter and `include_tools`
            are mutually exclusive.
        namespace
            A namespace to prepend to tool names (i.e., `namespace_tool_name`)
            from this MCP server. This is primarily useful to avoid name
            collisions with other tools already registered with the chat. This
            namespace applies when tools are advertised to the LLM, so try
            to use a meaningful name that describes the server and/or the tools
            it provides. For example, if you have a server that provides tools
            for mathematical operations, you might use `math` as the namespace.
        transport_kwargs
            Additional keyword arguments for the transport layer (i.e.,
            `mcp.client.streamable_http.streamable_http_client`).

        Returns
        -------
        None

        See Also
        --------
        * `.unregister_mcp_tools_async()` : Remove registered MCP tools.
        * `.register_mcp_tools_stdio_async()` : Register tools from an MCP server using stdio transport.

        Note
        ----
        Unlike the `.register_mcp_tools_stdio_async()` method, this method does
        not launch an MCP server. Instead, it assumes an HTTP server is already
        running at the specified URL. This is useful for connecting to an
        existing MCP server that is already running and serving tools.

        Examples
        --------

        Assuming you have a Python script `my_mcp_server.py` that implements an
        MCP server like so:

        ```python
        from mcp.server.mcpserver import MCPServer

        app = MCPServer("my_server")

        @app.tool(description="Add two numbers.")
        def add(x: int, y: int) -> int:
            return x + y

        app.run(transport="streamable-http")
        ```

        You can launch this server like so:

        ```bash
        python my_mcp_server.py
        ```

        Then, you can register this server with the chat as follows:

        ```python
        await chat.register_mcp_tools_http_stream_async(
            url="http://localhost:8080/mcp"
        )
        ```
        """
        warnings.warn(
            "`.register_mcp_tools_http_stream_async()` is deprecated and will "
            "be removed in a future release. Use `.register_mcp_tools_async()` "
            "(or the synchronous `.register_mcp_tools()`) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        info = mcp_session_info(
            url=url,
            name=name,
            include_tools=include_tools,
            exclude_tools=exclude_tools,
            namespace=namespace,
            transport_kwargs=transport_kwargs,
        )
        await self._register_mcp_tools_async_impl(info)

    async def register_mcp_tools_stdio_async(
        self,
        *,
        command: str,
        args: list[str],
        name: Optional[str] = None,
        include_tools: Sequence[str] = (),
        exclude_tools: Sequence[str] = (),
        namespace: Optional[str] = None,
        transport_kwargs: Optional[dict[str, Any]] = None,
    ):
        """
        Register tools from a MCP server using stdio (standard input/output) transport.

        ::: {.callout-warning}
        Deprecated: use `.register_mcp_tools_async()` (or, from synchronous
        code, `.register_mcp_tools()`) instead.
        :::

        Useful for launching an MCP server and registering its tools with the chat -- all
        from the same Python process.

        In more detail, this method:

        1. Executes the given `command` with the provided `args`.
            * This should start an MCP server that communicates via stdio.
        2. Establishes a client connection to the MCP server using the `mcp` package.
        3. Registers the available tools from the MCP server with the chat.
        4. Returns a cleanup callback to close the MCP session and remove the tools.

        Pre-requisites
        --------------

        ::: {.callout-note}
        Requires the `mcp` package to be installed. Install it with:

        ```bash
        pip install 'chatlas[mcp]'
        ```
        :::

        Parameters
        ----------
        command
            System command to execute to start the MCP server (e.g., `python`).
        args
            Arguments to pass to the system command (e.g., `["-m",
            "my_mcp_server"]`).
        name
            A unique name for the MCP server session. If not provided, the name
            is derived from the MCP server information. This name is primarily
            useful for cleanup purposes (i.e., to close a particular MCP
            session).
        include_tools
            List of tool names to include. By default, all available tools are
            included.
        exclude_tools
            List of tool names to exclude. This parameter and `include_tools`
            are mutually exclusive.
        namespace
            A namespace to prepend to tool names (i.e., `namespace_tool_name`)
            from this MCP server. This is primarily useful to avoid name
            collisions with other tools already registered with the chat. This
            namespace applies when tools are advertised to the LLM, so try
            to use a meaningful name that describes the server and/or the tools
            it provides. For example, if you have a server that provides tools
            for mathematical operations, you might use `math` as the namespace.
        transport_kwargs
            Additional keyword arguments for the stdio server's parameters
            (i.e., `mcp.StdioServerParameters`, e.g. `env` or `cwd`).

        Returns
        -------
        None

        See Also
        --------
        * `.unregister_mcp_tools_async()` : Remove registered MCP tools.
        * `.register_mcp_tools_http_stream_async()` : Register tools from an MCP server using streamable HTTP transport.

        Examples
        --------

        Assuming you have a Python script `my_mcp_server.py` that implements an
        MCP server like so

        ```python
        from mcp.server.mcpserver import MCPServer

        app = MCPServer("my_server")

        @app.tool(description="Add two numbers.")
        def add(y: int, z: int) -> int:
            return y - z

        app.run(transport="stdio")
        ```

        You can register this server with the chat as follows:

        ```python
        from chatlas import ChatOpenAI

        chat = ChatOpenAI()

        await chat.register_mcp_tools_stdio_async(
            command="python",
            args=["-m", "my_mcp_server"],
        )
        ```
        """
        warnings.warn(
            "`.register_mcp_tools_stdio_async()` is deprecated and will be "
            "removed in a future release. Use `.register_mcp_tools_async()` "
            "(or the synchronous `.register_mcp_tools()`) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        info = mcp_session_info(
            command=command,
            args=args,
            name=name,
            include_tools=include_tools,
            exclude_tools=exclude_tools,
            namespace=namespace,
            transport_kwargs=transport_kwargs,
        )
        await self._register_mcp_tools_async_impl(info)

    def unregister_mcp_tools(self, names: Optional[str | Sequence[str]] = None) -> None:
        """
        Remove tools registered from MCP servers, and disconnect from the servers.

        The chat itself stays usable. When you're done with it altogether, use
        `.close()` instead.

        Parameters
        ----------
        names
            The `name`(s) of the MCP servers to remove. By default, all of them.

        Examples
        --------
        ```python
        chat.register_mcp_tools(url="http://localhost:8000/mcp", name="my_server")
        chat.unregister_mcp_tools("my_server")
        ```

        See Also
        --------
        * `.unregister_mcp_tools_async()` : The same, for async code.
        """
        stop_sessions(self._remove_mcp_sessions(names))

    async def unregister_mcp_tools_async(
        self, names: Optional[str | Sequence[str]] = None
    ) -> None:
        """
        Remove tools registered from MCP servers, and disconnect from the servers
        (async).

        The async counterpart of `.unregister_mcp_tools()`, for async code
        (e.g., a Shiny app).

        Parameters
        ----------
        names
            The `name`(s) of the MCP servers to remove. By default, all of them.
        """
        await stop_sessions_async(self._remove_mcp_sessions(names))

    def _remove_mcp_sessions(
        self, names: Optional[str | Sequence[str]]
    ) -> list[SessionInfo]:
        # Tools go before their servers stop, so that an interrupted or cancelled
        # stop doesn't leave dead tools behind
        sessions = self._mcp_manager.remove_sessions(names)
        for session in sessions:
            for tool_name in session.tools:
                self._tools.pop(tool_name, None)
        return sessions

    async def cleanup_mcp_tools(self, names: Optional[Sequence[str]] = None):
        """
        Remove tools registered from MCP servers, and disconnect from the servers.

        ::: {.callout-warning}
        Deprecated: use `.unregister_mcp_tools_async()` (or, from synchronous
        code, `.unregister_mcp_tools()`) instead.
        :::

        Parameters
        ----------
        names
            The `name`(s) of the MCP servers to remove. By default, all of them.
        """
        warnings.warn(
            "`.cleanup_mcp_tools()` is deprecated and will be removed in a future "
            "release. Use `.unregister_mcp_tools_async()` (or the synchronous "
            "`.unregister_mcp_tools()`) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        await self.unregister_mcp_tools_async(names)

    def register_tool(
        self,
        func: Callable[..., Any] | Callable[..., Awaitable[Any]] | Tool | ToolBuiltIn,
        *,
        force: bool = False,
        name: Optional[str] = None,
        model: Optional[type[BaseModel]] = None,
        annotations: "Optional[ToolAnnotations]" = None,
    ):
        """
        Register a tool (function) with the chat.

        The function will always be invoked in the current Python process.

        Examples
        --------

        If your tool has straightforward input parameters, you can just
        register the function directly (type hints and a docstring explaning
        both what the function does and what the parameters are for is strongly
        recommended):

        ```python
        from chatlas import ChatOpenAI


        def add(a: int, b: int) -> int:
            '''
            Add two numbers together.

            Parameters
            ----------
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

        If your tool has more complex input parameters, you can provide a Pydantic
        model that corresponds to the input parameters for the function, This way, you
        can have fields that hold other model(s) (for more complex input parameters),
        and also more directly document the input parameters:

        ```python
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

        Parameters
        ----------
        func
            The function to be invoked when the tool is called. A generator
            function may yield more than once to report progress: each result
            is surfaced for display as it arrives, and they are combined into
            the single result the model receives.
        force
            If `True`, overwrite any existing tool with the same name. If `False`
            (the default), raise an error if a tool with the same name already exists.
        name
            The name of the tool. If not provided, the name will be inferred from the
            `func`'s name (or the `model`'s name, if provided).
        model
            A Pydantic model that describes the input parameters for the function.
            If not provided, the model will be inferred from the function's type hints.
            The primary reason why you might want to provide a model in
            Note that the name and docstring of the model takes precedence over the
            name and docstring of the function.
        annotations
            Additional properties that describe the tool and its behavior.

        Raises
        ------
        ValueError
            If a tool with the same name already exists and `force` is `False`,
            or if `func` is a built-in tool (e.g. `tool_web_search()`) that this
            chat's provider can't run.
        """
        if isinstance(func, Tool):
            name = name or func.name
            annotations = annotations or func.annotations
            if model is not None:
                tool = Tool.from_func(
                    func.func, name=name, model=model, annotations=annotations
                )
            else:
                schema = func.schema["function"]
                tool = Tool(
                    func=func.func,
                    name=name,
                    description=schema.get("description", ""),
                    parameters=schema.get("parameters", {}),
                    annotations=annotations,
                    strict=schema.get("strict"),
                )
        else:
            if isinstance(func, ToolBuiltIn):
                self.provider.check_builtin_tool_support(func)
                tool = func
            else:
                tool = Tool.from_func(
                    func, name=name, model=model, annotations=annotations
                )

        if tool.name in self._tools and not force:
            raise ValueError(
                f"Tool with name '{tool.name}' is already registered. "
                "Set `force=True` to overwrite it."
            )
        self._tools[tool.name] = tool

    def get_tools(self) -> list[Tool | ToolBuiltIn]:
        """
        Get the list of registered tools.

        Returns
        -------
        list[Tool | ToolBuiltIn]
            A list of `Tool` or `ToolBuiltIn` instances that are currently registered with the chat.
        """
        return list(self._tools.values())

    def set_tools(
        self,
        tools: list[
            Callable[..., Any] | Callable[..., Awaitable[Any]] | Tool | ToolBuiltIn
        ],
    ):
        """
        Set the tools for the chat.

        This replaces any previously registered tools with the provided list of
        tools. This is for advanced usage -- typically, you would use
        `.register_tool()` to register individual tools as needed.

        Parameters
        ----------
        tools
            A list of `Tool` instances to set as the chat's tools.
        """
        self._tools = {}
        for tool in tools:
            if isinstance(tool, Tool):
                self._tools[tool.name] = tool
            else:
                self.register_tool(tool)

    def on_tool_request(self, callback: Callable[[ContentToolRequest], None]):
        """
        Register a callback for a tool request event.

        A tool request event occurs when the assistant requests a tool to be
        called on its behalf. Before invoking the tool, `on_tool_request`
        handlers are called with the relevant `ContentToolRequest` object. This
        is useful if you want to handle tool requests in a custom way, such as
        requiring logging them or requiring user approval before invoking the
        tool

        Parameters
        ----------
        callback
            A function to be called when a tool request event occurs.
            This function must have a single argument, which will be the
            tool request (i.e., a `ContentToolRequest` object).

        Returns
        -------
        A callable that can be used to remove the callback later.
        """
        return self._on_tool_request_callbacks.add(callback)

    def on_tool_result(self, callback: Callable[[ContentToolResult], None]):
        """
        Register a callback for a tool result event.

        A tool result event occurs when a tool has been invoked and the
        result is ready to be provided to the assistant. After the tool
        has been invoked, `on_tool_result` handlers are called with the
        relevant `ContentToolResult` object. This is useful if you want to
        handle tool results in a custom way such as logging them.

        Parameters
        ----------
        callback
            A function to be called when a tool result event occurs.
            This function must have a single argument, which will be the
            tool result (i.e., a `ContentToolResult` object).

        Returns
        -------
        A callable that can be used to remove the callback later.
        """
        return self._on_tool_result_callbacks.add(callback)

    def on_request_start(
        self, callback: Callable[[list[Turn]], None | Awaitable[None]]
    ):
        """
        Register a callback that fires before each model request.

        This includes each round of the tool-calling loop. Use it to inspect
        the outgoing request, or to compact the conversation with
        `.set_turns()`.

        `turns` includes the pending turn about to be sent, which is added
        back automatically. So compact with
        `chat.set_turns(compact(chat.get_turns()))` rather than passing
        `turns` to `.set_turns()`, which would duplicate the pending turn.
        When the pending turn holds tool results, keep the assistant turn that
        requested them, or the provider will reject the request.

        Parameters
        ----------
        callback
            A function called with a single argument, the list of turns about
            to be sent. It may be async when used with `.chat_async()` or
            `.stream_async()`.

        Returns
        -------
        A callable that can be used to remove the callback later.
        """
        return self._on_request_start_callbacks.add(callback)

    def on_request_end(
        self,
        callback: Callable[[AssistantTurn[CompletionT]], None | Awaitable[None]],
    ):
        """
        Register a callback that fires after each model request.

        It fires before any tool calls in the response run. Use it to track
        latency or cost per request, or to observe tool requests before they
        run.

        If the request is cancelled, `turn.is_partial` is `True` and it has no
        token counts or cost. If the request errors, the callback doesn't fire.

        Parameters
        ----------
        callback
            A function called with a single argument, the assistant turn just
            returned by the model. It may be async when used with
            `.chat_async()` or `.stream_async()`.

        Returns
        -------
        A callable that can be used to remove the callback later.
        """
        return self._on_request_end_callbacks.add(callback)

    @property
    def current_display(self) -> Optional[MarkdownDisplay]:
        """
        Get the currently active markdown display, if any.

        The display represents the place where `.chat(echo)` content is
        being displayed. In a notebook/Quarto, this is a wrapper around
        `IPython.display`. Otherwise, it is a wrapper around a
        `rich.live.Live()` console.

        This is primarily useful if you want to add custom content to the
        display while the chat is running, but currently blocked by something
        like a tool call. Its `.echo()` method takes a markdown string, or a
        [](`~chatlas.types.Content`) object to have it rendered the way the chat
        itself would render it.

        Example
        -------
        ```python
        import requests
        from chatlas import ChatOpenAI

        chat = ChatOpenAI()


        def get_current_weather(latitude: float, longitude: float):
            "Get the current weather given a latitude and longitude."

            lat_lng = f"latitude={latitude}&longitude={longitude}"
            url = (
                "https://api.open-meteo.com/v1/forecast?"
                f"{lat_lng}&current=temperature_2m,wind_speed_10m"
                "&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m"
            )
            response = requests.get(url)
            json = response.json()
            if chat.current_display:
                chat.current_display.echo("My custom tool display!!!")
            return json["current"]


        chat.register_tool(get_current_weather)

        chat.chat("What's the current temperature in Duluth, MN?", echo="text")
        ```


        Returns
        -------
        Optional[MarkdownDisplay]
            The currently active markdown display, if any.
        """
        return self._current_display

    def _echo_content(self, x: str | Content):
        if self._current_display:
            self._current_display.echo(x)

    def export(
        self,
        filename: str | Path,
        *,
        turns: Optional[Sequence[Turn]] = None,
        title: Optional[str] = None,
        content: Literal["text", "all"] = "text",
        include_system_prompt: bool = True,
        overwrite: bool = False,
    ):
        """
        Export the chat history to a file.

        Parameters
        ----------
        filename
            The filename to export the chat to. Currently this must
            be a `.md` or `.html` file.
        turns
            The `.get_turns()` to export. If not provided, the chat's current turns
            will be used.
        title
            A title to place at the top of the exported file.
        overwrite
            Whether to overwrite the file if it already exists.
        content
            Whether to include text content, all content (i.e., tool calls), or no
            content.
        include_system_prompt
            Whether to include the system prompt in a <details> tag.

        Returns
        -------
        Path
            The path to the exported file.
        """
        if not turns:
            turns = self.get_turns(include_system_prompt=False)
        if not turns:
            raise ValueError("No turns to export.")

        if isinstance(filename, str):
            filename = Path(filename)

        filename = filename.resolve()
        if filename.exists() and not overwrite:
            raise ValueError(
                f"File {filename} already exists. Set `overwrite=True` to overwrite."
            )

        if filename.suffix not in {".md", ".html"}:
            raise ValueError("The filename must have a `.md` or `.html` extension.")

        # When exporting to HTML, we lean on shiny's chat component for rendering markdown and styling
        is_html = filename.suffix == ".html"

        # Get contents from each turn
        content_arr: list[str] = []
        for turn in turns:
            turn_content = "\n\n".join(
                [
                    str(x).strip()
                    for x in turn.contents
                    if content == "all" or isinstance(x, ContentText)
                ]
            )
            if is_html:
                msg_type = "user" if isinstance(turn, UserTurn) else "chat"
                content_attr = html_escape(turn_content)
                turn_content = f"<shiny-{msg_type}-message content='{content_attr}'></shiny-{msg_type}-message>"
            else:
                turn_content = f"## {turn.role.capitalize()}\n\n{turn_content}"
            content_arr.append(turn_content)
        contents = "\n\n".join(content_arr)

        # Shiny chat message components requires container elements
        if is_html:
            contents = f"<shiny-chat-messages>\n{contents}\n</shiny-chat-messages>"
            contents = f"<shiny-chat-container>{contents}</shiny-chat-container>"

        # Add title to the top
        if title:
            if is_html:
                contents = f"<h1>{title}</h1>\n\n{contents}"
            else:
                contents = f"# {title}\n\n{contents}"

        # Add system prompt to the bottom
        if include_system_prompt and self.system_prompt:
            contents += f"\n<br><br>\n<details><summary>System prompt</summary>\n\n{self.system_prompt}\n\n</details>"

        # Wrap in HTML template if exporting to HTML
        if is_html:
            contents = self._html_template(contents)

        with open(filename, "w", encoding="utf-8") as f:
            f.write(contents)

        return filename

    @staticmethod
    def _html_template(contents: str) -> str:
        version = "1.2.1"
        shiny_www = (
            f"https://cdn.jsdelivr.net/gh/posit-dev/py-shiny@{version}/shiny/www/"
        )

        return f"""
        <!DOCTYPE html>
        <html>
        <head>
          <script src="{shiny_www}/py-shiny/chat/chat.js"></script>
          <link rel="stylesheet" href="{shiny_www}/py-shiny/chat/chat.css">
          <link rel="stylesheet" href="{shiny_www}/shared/bootstrap/bootstrap.min.css">
        </head>
        <body>
          <div style="max-width:700px; margin:0 auto; padding-top:20px;">
            {contents}
          </div>
        </body>
        </html>
        """

    def export_eval(
        self,
        filename: str | Path,
        *,
        target: Optional[str] = None,
        include_system_prompt: bool = True,
        turns: Optional[list[Turn]] = None,
        overwrite: Literal["append", True, False] = "append",
        **kwargs: Any,
    ):
        """
        Creates an Inspect AI eval dataset sample from the current chat.

        Creates an Inspect AI eval
        [Sample](https://inspect.aisi.org.uk/reference/inspect_ai.dataset.html#sample)
        from the current chat and appends it to a JSONL file. In Inspect, a eval
        dataset is a collection of Samples, where each Sample represents a
        single `input` (i.e., user prompt) and the expected `target` (i.e., the
        target answer and/or grading guidance for it). Note that each `input` of
        a particular sample can contain a series of messages (from both the user
        and assistant).

        Note
        ----
        Each call to this method appends a single Sample as a new line in the
        specified JSONL file. If the file does not exist, it will be created.

        Parameters
        ----------
        filename
            The filename to export the chat to. Currently this must
            be a `.jsonl` file.
        target
            The target output for the eval sample. By default, this is
            taken to be the content of the last assistant turn.
        include_system_prompt
            Whether to include the system prompt (if any) as the
            first turn in the eval sample.
        turns
            The input turns for the eval sample. By default, this is
            taken to be all turns except the last (assistant) turn.
            Note that system prompts are not allowed here, but controlled
            separately via the `include_system_prompt` parameter.
        overwrite
            Behavior when the file already exists:
              - `"append"` (default): Append to the existing file.
              - `True`: Overwrite the existing file.
              - `False`: Raise an error if the file already exists.
        kwargs
            Additional keyword arguments to pass to the `Sample()` constructor.
            This is primarily useful for setting an ID or metadata on the sample.

        Examples
        --------

        Step 1: export the chat to an eval JSONL file

        ```python
        from chatlas import ChatOpenAI

        chat = ChatOpenAI(system_prompt="You are a helpful assistant.")
        chat.chat("Hello, how are you?")

        chat.export_eval("my_eval_1.jsonl")
        ```

        Step 2: load the eval JSONL file into an Inspect AI eval task

        ```python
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
        """

        if isinstance(filename, str):
            filename = Path(filename)

        filename = filename.resolve()
        if filename.exists() and overwrite is False:
            raise ValueError(
                f"File {filename} already exists. Set `overwrite=True` to overwrite or `overwrite='append'` to append."
            )

        if filename.suffix not in {".jsonl"}:
            raise ValueError("The filename must have a `.jsonl` extension.")

        if turns is None:
            turns = self.get_turns(include_system_prompt=False)

        if any(isinstance(x, SystemTurn) for x in turns):
            raise ValueError("System prompts are not allowed in eval input turns.")

        if not any(isinstance(x, UserTurn) for x in turns):
            raise ValueError("At least one user turn is required in eval input turns.")

        if include_system_prompt:
            system_turn = self.get_last_turn(role="system")
            if system_turn:
                turns = [system_turn] + turns

        input_turns, target_turn = turns[:-1], turns[-1]
        if target_turn.role != "assistant":
            raise ValueError("The last turn must be an assistant turn.")

        if target is None:
            target = str(target_turn)

        input_messages = []
        for x in input_turns:
            input_messages.extend(x.to_inspect_messages(self._model.name))

        from inspect_ai.dataset import Sample

        sample = Sample(input=input_messages, target=target, **kwargs)
        sample_json = sample.model_dump_json(exclude_none=True)

        mode = "a" if overwrite == "append" and filename.exists() else "w"
        with open(filename, mode) as f:
            f.write(sample_json + "\n")

        return filename

    @overload
    def _chat_impl(
        self,
        user_turn: UserTurn,
        echo: EchoOptions,
        content: Literal["text"],
        stream: bool,
        kwargs: Optional[SubmitInputArgsT] = None,
        data_model: Optional[type[BaseModel]] = None,
        *,
        controller: StreamController,
        include_tools: bool = True,
    ) -> Generator[str, None, None]: ...

    @overload
    def _chat_impl(
        self,
        user_turn: UserTurn,
        echo: EchoOptions,
        content: Literal["all"],
        stream: bool,
        kwargs: Optional[SubmitInputArgsT] = None,
        data_model: Optional[type[BaseModel]] = None,
        *,
        controller: StreamController,
        include_tools: bool = True,
    ) -> Generator[StreamedContent, None, None]: ...

    def _chat_impl(
        self,
        user_turn: UserTurn,
        echo: EchoOptions,
        content: Literal["text", "all"],
        stream: bool,
        kwargs: Optional[SubmitInputArgsT] = None,
        data_model: Optional[type[BaseModel]] = None,
        *,
        controller: StreamController,
        include_tools: bool = True,
    ) -> Generator[str | Content, None, None]:
        with AgentOtel(
            self.provider, self._model.name, self._conversation_id
        ) as agent_otel:
            user_turn_result: UserTurn | None = user_turn
            while user_turn_result is not None:
                self._on_request_start_callbacks.invoke(
                    [*self._turns, user_turn_result]
                )
                agent_otel.note_request()
                turn_generator = self._submit_turns(
                    user_turn_result,
                    echo=echo,
                    stream=stream,
                    data_model=data_model,
                    kwargs=kwargs,
                    content_mode=content,
                    controller=controller,
                    _otel_parent=agent_otel.span,
                    include_tools=include_tools,
                )
                try:
                    for chunk in turn_generator:
                        yield chunk
                finally:
                    # Close deterministically so an abandoned stream unwinds
                    # the chat span (recording it as interrupted) before the
                    # agent span records and ends.
                    turn_generator.close()

                turn = self.get_last_turn(role="assistant")
                assert turn is not None
                agent_otel.note_turn(turn)
                self._on_request_end_callbacks.invoke(turn)
                user_turn_result = None

                if controller.cancelled:
                    agent_otel.cancelled = True
                if controller.cancelled or not include_tools:
                    break

                all_results: list[ContentToolResult] = []
                for x in turn.contents:
                    if isinstance(x, ContentToolRequest):
                        tool = self._tools.get(x.name)
                        if tool is not None:
                            x.tool = ToolInfo.from_tool(tool)
                        if echo == "output":
                            self._echo_content(x)
                        if content == "all":
                            yield x
                        agent_otel.note_tool_call()
                        results = self._invoke_tool(x, _otel_parent=agent_otel.span)
                        try:
                            for res in results:
                                if echo == "output":
                                    self._echo_content(res)
                                if content == "all":
                                    yield res
                                all_results.append(res)
                        finally:
                            results.close()

                if all_results:
                    user_turn_result = UserTurn(all_results)

    @overload
    def _chat_impl_async(
        self,
        user_turn: UserTurn,
        echo: EchoOptions,
        content: Literal["text"],
        stream: bool,
        kwargs: Optional[SubmitInputArgsT] = None,
        data_model: Optional[type[BaseModel]] = None,
        *,
        controller: StreamController,
        include_tools: bool = True,
    ) -> AsyncGenerator[str, None]: ...

    @overload
    def _chat_impl_async(
        self,
        user_turn: UserTurn,
        echo: EchoOptions,
        content: Literal["all"],
        stream: bool,
        kwargs: Optional[SubmitInputArgsT] = None,
        data_model: Optional[type[BaseModel]] = None,
        *,
        controller: StreamController,
        include_tools: bool = True,
    ) -> AsyncGenerator[StreamedContent, None]: ...

    async def _chat_impl_async(
        self,
        user_turn: UserTurn,
        echo: EchoOptions,
        content: Literal["text", "all"],
        stream: bool,
        kwargs: Optional[SubmitInputArgsT] = None,
        data_model: Optional[type[BaseModel]] = None,
        *,
        controller: StreamController,
        include_tools: bool = True,
    ) -> AsyncGenerator[str | Content, None]:
        with AgentOtel(
            self.provider, self._model.name, self._conversation_id
        ) as agent_otel:
            user_turn_result: UserTurn | None = user_turn
            while user_turn_result is not None:
                await self._on_request_start_callbacks.invoke_async(
                    [*self._turns, user_turn_result]
                )
                agent_otel.note_request()
                turn_generator = self._submit_turns_async(
                    user_turn_result,
                    echo=echo,
                    stream=stream,
                    data_model=data_model,
                    kwargs=kwargs,
                    content_mode=content,
                    controller=controller,
                    _otel_parent=agent_otel.span,
                    include_tools=include_tools,
                )
                try:
                    async for chunk in turn_generator:
                        yield chunk
                finally:
                    await turn_generator.aclose()

                turn = self.get_last_turn(role="assistant")
                assert turn is not None
                agent_otel.note_turn(turn)
                await self._on_request_end_callbacks.invoke_async(turn)
                user_turn_result = None

                if controller.cancelled:
                    agent_otel.cancelled = True
                if controller.cancelled or not include_tools:
                    break

                all_results: list[ContentToolResult] = []
                for x in turn.contents:
                    if isinstance(x, ContentToolRequest):
                        tool = self._tools.get(x.name)
                        if tool is not None:
                            x.tool = ToolInfo.from_tool(tool)
                        if echo == "output":
                            self._echo_content(x)
                        if content == "all":
                            yield x
                        agent_otel.note_tool_call()
                        results = self._invoke_tool_async(
                            x, _otel_parent=agent_otel.span
                        )
                        try:
                            async for res in results:
                                if echo == "output":
                                    self._echo_content(res)
                                if content == "all":
                                    yield res
                                all_results.append(res)
                        finally:
                            await results.aclose()

                if all_results:
                    user_turn_result = UserTurn(all_results)

    @overload
    def _submit_turns(
        self,
        user_turn: UserTurn,
        echo: EchoOptions,
        stream: bool,
        data_model: type[BaseModel] | None = None,
        kwargs: Optional[SubmitInputArgsT] = None,
        content_mode: Literal["text"] = "text",
        *,
        controller: StreamController,
        _otel_parent: Optional[Span] = None,
        include_tools: bool = True,
    ) -> Generator[str, None, None]: ...

    @overload
    def _submit_turns(
        self,
        user_turn: UserTurn,
        echo: EchoOptions,
        stream: bool,
        data_model: type[BaseModel] | None = None,
        kwargs: Optional[SubmitInputArgsT] = None,
        *,
        content_mode: Literal["all"],
        controller: StreamController,
        _otel_parent: Optional[Span] = None,
        include_tools: bool = True,
    ) -> Generator[str | Content, None, None]: ...

    def _submit_turns(
        self,
        user_turn: UserTurn,
        echo: EchoOptions,
        stream: bool,
        data_model: type[BaseModel] | None = None,
        kwargs: Optional[SubmitInputArgsT] = None,
        content_mode: Literal["text", "all"] = "text",
        _otel_parent: Optional[Span] = None,
        *,
        controller: StreamController,
        include_tools: bool = True,
    ) -> Generator[str | Content, None, None]:
        request_tools = self._tools if include_tools else {}
        if any(isinstance(x, Tool) and x._is_async for x in request_tools.values()):
            raise ValueError("Cannot use async tools in a synchronous chat")

        # A user-supplied `data_model` always wins: only fall back to the
        # hand-rolled RAG tier's segments schema when the caller hasn't asked
        # for structured output of their own.
        rag = self._rag
        rag_decoder: Optional[SegmentsDecoder] = None
        if data_model is None and rag is not None and rag.uses_segments_schema():
            data_model = SegmentedAnswer
            rag_decoder = SegmentsDecoder(rag._chunks)

        request_turns = [*self._turns, user_turn]
        provider_turns = normalize_turns_for_provider(request_turns)
        with ChatOtel(
            self.provider,
            self._model,
            request_turns,
            _otel_parent,
            self._conversation_id,
            stream=stream,
            data_model=data_model,
            tools=request_tools,
        ) as otel:

            def emit(x: str | Content):
                # `echo="text"` means just the assistant's answer, so reasoning
                # and web activity are held back the same way tool content is.
                if echo == "text" and isinstance(
                    x,
                    (
                        ContentThinking,
                        ContentThinkingDelta,
                        ContentImageInline,
                        *PROVIDER_ANNOTATION_TYPES,
                    ),
                ):
                    return
                self._echo_content(x)

            emit("<br>\n\n")

            if echo == "all":
                emit_user_contents(user_turn, emit)

            # Start collecting additional keyword args (from model parameters)
            all_kwargs = self._collect_all_kwargs(kwargs)

            otel.record_request_params(self._model.params, all_kwargs)

            if stream:
                # Activate the chat span only around the bounded provider calls
                # (this initial request and each chunk fetch below) so a
                # provider's HTTP instrumentor spans nest under it -- never
                # across a `yield`, which would leak the context into the
                # consumer's scope.
                with activate_span(otel.span):
                    response = self.provider.chat_perform(
                        model=self._model,
                        stream=True,
                        turns=provider_turns,
                        tools=request_tools,
                        data_model=data_model,
                        kwargs=all_kwargs,
                    )
                response_iter = iter(response)

                acc = TurnAccumulator(self._turns, controller)
                acc.begin_turn(user_turn)

                streamed_text = False
                try:
                    result = None
                    while True:
                        try:
                            with activate_span(otel.span):
                                chunk = next(response_iter)
                        except StopIteration:
                            break
                        if controller.cancelled:
                            break
                        result = self.provider.stream_merge_chunks(result, chunk)
                        otel.record_chunk()
                        contents = self.provider.stream_content(
                            chunk, result, turns=provider_turns
                        )
                        if rag_decoder is not None:
                            contents = rag_decoder.decode(contents)
                        for content in contents:
                            text = display_text(content)
                            if text:
                                otel.record_text()
                            if isinstance(content, ContentText) and content.text:
                                streamed_text = True
                            yield from acc.process_content(
                                content, text, content_mode, emit
                            )

                    yield from acc.flush_thinking(content_mode, emit)
                    if rag_decoder is not None:
                        for c in rag_decoder.finish():
                            yield from acc.process_content(
                                c, display_text(c), content_mode, emit
                            )

                    otel.record_response(result)

                    if not controller.cancelled:
                        turn = build_assistant_turn(
                            self.provider,
                            self._model,
                            result,
                            stream=True,
                            has_data_model=data_model is not None,
                            turns=provider_turns,
                        )
                        if rag is not None and rag_decoder is not None:
                            turn = rag.transform_turn(turn)
                        emit_image_contents(turn, emit)
                        if echo == "all":
                            emit_other_contents(turn, emit)
                        turn = finalize_assistant_turn(self.provider, self._model, turn)
                        otel.record_output(turn)
                        acc.complete_turn(turn)
                        if data_model is not None and not streamed_text:
                            text = unstreamed_structured_text(turn)
                            if text:
                                emit(text)
                                yield text
                    else:
                        partial_turn = self._turns[-1] if self._turns else None
                        if isinstance(partial_turn, AssistantTurn):
                            otel.record_output(partial_turn)
                finally:
                    acc.finalize_turn()
                    close_response(response)

                otel.record_completed(result, cancelled=controller.cancelled)

            else:
                with activate_span(otel.span):
                    response = self.provider.chat_perform(
                        model=self._model,
                        stream=False,
                        turns=provider_turns,
                        tools=request_tools,
                        data_model=data_model,
                        kwargs=all_kwargs,
                    )

                otel.record_response(response)

                turn = build_assistant_turn(
                    self.provider,
                    self._model,
                    response,
                    stream=False,
                    has_data_model=data_model is not None,
                    turns=provider_turns,
                )
                if rag is not None and rag_decoder is not None:
                    turn = rag.transform_turn(turn)
                emit_thinking_contents(turn, emit)
                emit_web_contents(turn, emit)

                # The RAG tier's schema is internal, so yield its decoded prose
                text = nonstream_yield_text(
                    turn, None if rag_decoder is not None else data_model
                )
                if text:
                    emit(text)
                    yield text

                emit_image_contents(turn, emit)
                if echo == "all":
                    emit_other_contents(turn, emit)

                turn = finalize_assistant_turn(self.provider, self._model, turn)
                otel.record_output(turn)
                self._turns.extend([user_turn, turn])
                otel.record_completed(response)

    @overload
    def _submit_turns_async(
        self,
        user_turn: UserTurn,
        echo: EchoOptions,
        stream: bool,
        data_model: type[BaseModel] | None = None,
        kwargs: Optional[SubmitInputArgsT] = None,
        content_mode: Literal["text"] = "text",
        *,
        controller: StreamController,
        _otel_parent: Optional[Span] = None,
        include_tools: bool = True,
    ) -> AsyncGenerator[str, None]: ...

    @overload
    def _submit_turns_async(
        self,
        user_turn: UserTurn,
        echo: EchoOptions,
        stream: bool,
        data_model: type[BaseModel] | None = None,
        kwargs: Optional[SubmitInputArgsT] = None,
        *,
        content_mode: Literal["all"],
        controller: StreamController,
        _otel_parent: Optional[Span] = None,
        include_tools: bool = True,
    ) -> AsyncGenerator[str | Content, None]: ...

    async def _submit_turns_async(
        self,
        user_turn: UserTurn,
        echo: EchoOptions,
        stream: bool,
        data_model: type[BaseModel] | None = None,
        kwargs: Optional[SubmitInputArgsT] = None,
        content_mode: Literal["text", "all"] = "text",
        _otel_parent: Optional[Span] = None,
        *,
        controller: StreamController,
        include_tools: bool = True,
    ) -> AsyncGenerator[str | Content, None]:
        request_tools = self._tools if include_tools else {}
        # A user-supplied `data_model` always wins: only fall back to the
        # hand-rolled RAG tier's segments schema when the caller hasn't asked
        # for structured output of their own.
        rag = self._rag
        rag_decoder: Optional[SegmentsDecoder] = None
        if data_model is None and rag is not None and rag.uses_segments_schema():
            data_model = SegmentedAnswer
            rag_decoder = SegmentsDecoder(rag._chunks)

        request_turns = [*self._turns, user_turn]
        provider_turns = normalize_turns_for_provider(request_turns)
        with ChatOtel(
            self.provider,
            self._model,
            request_turns,
            _otel_parent,
            self._conversation_id,
            stream=stream,
            data_model=data_model,
            tools=request_tools,
        ) as otel:

            def emit(x: str | Content):
                # `echo="text"` means just the assistant's answer, so reasoning
                # and web activity are held back the same way tool content is.
                if echo == "text" and isinstance(
                    x,
                    (
                        ContentThinking,
                        ContentThinkingDelta,
                        ContentImageInline,
                        *PROVIDER_ANNOTATION_TYPES,
                    ),
                ):
                    return
                self._echo_content(x)

            emit("<br>\n\n")

            if echo == "all":
                emit_user_contents(user_turn, emit)

            # Start collecting additional keyword args (from model parameters)
            all_kwargs = self._collect_all_kwargs(kwargs)

            otel.record_request_params(self._model.params, all_kwargs)

            if stream:
                # Activate the chat span only around the bounded provider calls
                # (this initial request and each chunk fetch below) so a
                # provider's HTTP instrumentor spans nest under it -- never
                # across a `yield`, which would leak the context into the
                # consumer's scope.
                with activate_span(otel.span):
                    response = await self.provider.chat_perform_async(
                        model=self._model,
                        stream=True,
                        turns=provider_turns,
                        tools=request_tools,
                        data_model=data_model,
                        kwargs=all_kwargs,
                    )
                response_iter = response.__aiter__()

                acc = TurnAccumulator(self._turns, controller)
                acc.begin_turn(user_turn)

                streamed_text = False
                try:
                    result = None
                    while True:
                        try:
                            with activate_span(otel.span):
                                chunk = await response_iter.__anext__()
                        except StopAsyncIteration:
                            break
                        if controller.cancelled:
                            break
                        result = self.provider.stream_merge_chunks(result, chunk)
                        otel.record_chunk()
                        contents = self.provider.stream_content(
                            chunk, result, turns=provider_turns
                        )
                        if rag_decoder is not None:
                            contents = rag_decoder.decode(contents)
                        for content in contents:
                            text = display_text(content)
                            if text:
                                otel.record_text()
                            if isinstance(content, ContentText) and content.text:
                                streamed_text = True
                            for item in acc.process_content(
                                content, text, content_mode, emit
                            ):
                                yield item

                    for item in acc.flush_thinking(content_mode, emit):
                        yield item
                    if rag_decoder is not None:
                        for c in rag_decoder.finish():
                            for item in acc.process_content(
                                c, display_text(c), content_mode, emit
                            ):
                                yield item

                    otel.record_response(result)

                    if not controller.cancelled:
                        turn = build_assistant_turn(
                            self.provider,
                            self._model,
                            result,
                            stream=True,
                            has_data_model=data_model is not None,
                            turns=provider_turns,
                        )
                        if rag is not None and rag_decoder is not None:
                            turn = rag.transform_turn(turn)
                        emit_image_contents(turn, emit)
                        if echo == "all":
                            emit_other_contents(turn, emit)
                        turn = finalize_assistant_turn(self.provider, self._model, turn)
                        otel.record_output(turn)
                        acc.complete_turn(turn)
                        if data_model is not None and not streamed_text:
                            text = unstreamed_structured_text(turn)
                            if text:
                                emit(text)
                                yield text
                    else:
                        partial_turn = self._turns[-1] if self._turns else None
                        if isinstance(partial_turn, AssistantTurn):
                            otel.record_output(partial_turn)
                finally:
                    acc.finalize_turn()
                    await aclose_response(response)

                otel.record_completed(result, cancelled=controller.cancelled)

            else:
                with activate_span(otel.span):
                    response = await self.provider.chat_perform_async(
                        model=self._model,
                        stream=False,
                        turns=provider_turns,
                        tools=request_tools,
                        data_model=data_model,
                        kwargs=all_kwargs,
                    )

                otel.record_response(response)

                turn = build_assistant_turn(
                    self.provider,
                    self._model,
                    response,
                    stream=False,
                    has_data_model=data_model is not None,
                    turns=provider_turns,
                )
                if rag is not None and rag_decoder is not None:
                    turn = rag.transform_turn(turn)
                emit_thinking_contents(turn, emit)
                emit_web_contents(turn, emit)

                # The RAG tier's schema is internal, so yield its decoded prose
                text = nonstream_yield_text(
                    turn, None if rag_decoder is not None else data_model
                )
                if text:
                    emit(text)
                    yield text

                emit_image_contents(turn, emit)
                if echo == "all":
                    emit_other_contents(turn, emit)

                turn = finalize_assistant_turn(self.provider, self._model, turn)
                otel.record_output(turn)
                self._turns.extend([user_turn, turn])
                otel.record_completed(response)

    def _collect_all_kwargs(
        self,
        kwargs: Optional[SubmitInputArgsT],
    ) -> SubmitInputArgsT:
        # Start collecting additional keyword args (from model parameters)
        all_kwargs = self.provider.translate_model_params(
            params=self._model.params,
        )

        # Add any additional kwargs provided by the user
        if self._model.extra_args:
            all_kwargs.update(self.kwargs_chat)

        if kwargs:
            all_kwargs.update(kwargs)

        return all_kwargs

    def _invoke_tool(
        self, request: ContentToolRequest, _otel_parent: Optional[Span] = None
    ):
        tool = self._tools.get(request.name)

        with ToolOtel(request, _otel_parent) as otel:
            if tool is None:
                error = RuntimeError("Unknown tool.")
                yield self._handle_tool_error_result(request, error, otel)
                return

            if isinstance(tool, ToolBuiltIn):
                error = RuntimeError(
                    f"Built-in tool '{request.name}' cannot be invoked directly. "
                    "It should be handled by the provider."
                )
                yield self._handle_tool_error_result(request, error, otel)
                return

            result: ContentToolResult | None = None

            # First, invoke the request callbacks. If a ToolRejectError is raised,
            # treat it like a tool failure (i.e., gracefully handle it).
            try:
                self._on_tool_request_callbacks.invoke(request)
            except ToolRejectError as e:
                yield self._handle_tool_error_result(request, e, otel)
                return

            context = ToolContext(
                request=request,
                turns=tuple(self.get_turns(include_system_prompt=True)),
            )

            # The handler sits inside the `with` so that it can't catch an error
            # from closing the tool early: a generator that's being closed
            # can't yield (an error result).
            with closing(run_tool(tool, request, otel.span, context)) as outputs:
                try:
                    for x in outputs:
                        if isinstance(x, ContentToolResult):
                            result = x
                        else:
                            result = ContentToolResult(value=x)

                        result.request = request

                        self._on_tool_result_callbacks.invoke(result)
                        yield result

                except Exception as e:
                    yield self._handle_tool_error_result(request, e, otel)
                    return

            otel.record_result(result)

    async def _invoke_tool_async(
        self, request: ContentToolRequest, _otel_parent: Optional[Span] = None
    ):
        tool = self._tools.get(request.name)

        with ToolOtel(request, _otel_parent) as otel:
            if tool is None:
                error = RuntimeError("Unknown tool.")
                yield self._handle_tool_error_result(request, error, otel)
                return

            if isinstance(tool, ToolBuiltIn):
                error = RuntimeError(
                    f"Built-in tool '{request.name}' cannot be invoked directly. "
                    "It should be handled by the provider."
                )
                yield self._handle_tool_error_result(request, error, otel)
                return

            result: ContentToolResult | None = None

            # First, invoke the request callbacks. If a ToolRejectError is raised,
            # treat it like a tool failure (i.e., gracefully handle it).
            try:
                await self._on_tool_request_callbacks.invoke_async(request)
            except ToolRejectError as e:
                yield self._handle_tool_error_result(request, e, otel)
                return

            context = ToolContext(
                request=request,
                turns=tuple(self.get_turns(include_system_prompt=True)),
            )

            # See _invoke_tool() for why the handler sits inside the `async with`
            outputs = run_tool_async(tool, request, otel.span, context)
            async with aclosing(outputs):
                try:
                    async for x in outputs:
                        if isinstance(x, ContentToolResult):
                            result = x
                        else:
                            result = ContentToolResult(value=x)

                        result.request = request
                        await self._on_tool_result_callbacks.invoke_async(result)
                        yield result

                except Exception as e:
                    yield self._handle_tool_error_result(request, e, otel)
                    return

            otel.record_result(result)

    def _handle_tool_error_result(
        self, request: ContentToolRequest, error: Exception, otel: ToolOtel
    ):
        otel.record_error(error)
        warnings.warn(
            f"Calling tool '{request.name}' led to an error: {error}",
            ToolFailureWarning,
            stacklevel=2,
        )
        traceback.print_exc()
        log_tool_error(request.name, str(request.arguments), error)
        result = ContentToolResult(value=None, error=error, request=request)
        self._on_tool_result_callbacks.invoke(result)
        otel.record_result(result)
        return result

    def _markdown_display(self, echo: EchoOptions) -> ChatMarkdownDisplay:
        """
        Get a markdown display object based on the echo option.

        The idea here is to use rich for consoles and IPython.display.Markdown
        for notebooks, since the latter is much more responsive to different
        screen sizes.
        """
        if echo == "none":
            return ChatMarkdownDisplay(MockMarkdownDisplay(self._echo_options), self)

        # rich does a lot to detect a notebook environment, but it doesn't
        # detect Quarto, or a Positron notebook
        from rich.console import Console

        is_web = Console().is_jupyter or is_quarto() or is_positron_notebook()

        opts = self._echo_options

        if is_web:
            display = IPyMarkdownDisplay(opts)
        else:
            display = LiveMarkdownDisplay(opts)

        return ChatMarkdownDisplay(display, self)

    def set_echo_options(
        self,
        rich_markdown: Optional[dict[str, Any]] = None,
        rich_console: Optional[dict[str, Any]] = None,
        css_styles: Optional[dict[str, str]] = None,
        tool_result_max_lines: int | None | MISSING_TYPE = MISSING,
        tool_result_max_height: str | None | MISSING_TYPE = MISSING,
        thinking_max_lines: int | None | MISSING_TYPE = MISSING,
        web_activity_max_sources: int | None | MISSING_TYPE = MISSING,
        image_max_lines: int | None | MISSING_TYPE = MISSING,
    ):
        """
        Set echo styling options for the chat.

        Note that each call replaces *all* of the options: anything not passed
        reverts to its default rather than keeping a previously set value.

        Parameters
        ----------
        rich_markdown
            A dictionary of options to pass to `rich.markdown.Markdown()`.
            This is only relevant when outputting to the console.
        rich_console
            A dictionary of options to pass to `rich.console.Console()`.
            This is only relevant when outputting to the console.
        css_styles
            A dictionary of CSS styles to apply to `IPython.display.Markdown()`.
            This is only relevant when outputing to the browser.
        tool_result_max_lines
            Truncate an echoed tool result to this many lines, noting how many
            were dropped. The full value remains available on the turn. Pass
            `None` to echo it in full. This is only relevant when outputting to
            the console.
        tool_result_max_height
            A CSS length (e.g. `"400px"`) bounding the height of an echoed tool
            result, which scrolls internally beyond it. Pass `None` to let it
            grow. This is only relevant when outputting to the browser.
        thinking_max_lines
            Cap echoed reasoning at this many lines, keeping the most recent and
            noting how many earlier ones were dropped. Pass `None` to echo it in
            full. This is only relevant when outputting to the console; in the
            browser, reasoning collapses on its own once it's complete.
        web_activity_max_sources
            Cap the source list of an echoed web-activity panel at this many
            entries, noting how many were dropped. Pass `None` to echo them all.
            This is only relevant when outputting to the console; in the browser
            the panel is collapsed and scrolls internally, so every source is
            listed.
        image_max_lines
            Cap a console image thumbnail at this many rows. Pass `None` to
            remove the height cap. This is only relevant when outputting to the
            console; browser output uses the original image.
        """
        self._echo_options: EchoDisplayOptions = {
            "rich_markdown": rich_markdown or {},
            "rich_console": rich_console or {},
            "css_styles": css_styles or {},
            "tool_result_max_lines": default_if_missing(
                tool_result_max_lines, DEFAULT_TOOL_RESULT_MAX_LINES
            ),
            "tool_result_max_height": default_if_missing(
                tool_result_max_height, DEFAULT_TOOL_RESULT_MAX_HEIGHT
            ),
            "thinking_max_lines": default_if_missing(
                thinking_max_lines, DEFAULT_THINKING_MAX_LINES
            ),
            "web_activity_max_sources": default_if_missing(
                web_activity_max_sources, DEFAULT_WEB_ACTIVITY_MAX_SOURCES
            ),
            "image_max_lines": default_if_missing(
                image_max_lines, DEFAULT_IMAGE_MAX_LINES
            ),
        }

    def __str__(self):
        from ._repr import format_tokens

        turns = self.get_turns(include_system_prompt=True)
        complete_assistant_turns = self._complete_assistant_turns()

        # Sum tokens across complete assistant turns
        tokens: tuple[int, int, int] | None = None
        if any(t.tokens for t in complete_assistant_turns):
            tokens = (
                sum(t.tokens[0] for t in complete_assistant_turns if t.tokens),
                sum(t.tokens[1] for t in complete_assistant_turns if t.tokens),
                sum(t.tokens[2] for t in complete_assistant_turns if t.tokens),
            )

        costs = [t.cost for t in complete_assistant_turns if t.cost is not None]
        total_cost = sum(costs) if costs else None

        res = f"<Chat {self.provider.name}/{self._model.name} turns={len(turns)}"
        token_info = format_tokens(tokens, total_cost)
        if token_info:
            res += f" {token_info}"
        res += ">"

        for turn in turns:
            header = f"## {turn.role.capitalize()}"
            if isinstance(turn, AssistantTurn) and turn.is_partial:
                header += f" [{turn.partial_reason}]"
            elif isinstance(turn, AssistantTurn):
                token_info = format_tokens(turn.tokens, turn.cost)
                if token_info:
                    header += f" [{token_info}]"
            res += f"\n\n{header}\n\n{str(turn)}"

        return res + "\n"

    def __repr__(self):
        return self.__str__()

    def _repr_markdown_(self) -> str:
        return self.__str__()

    def __deepcopy__(self, memo):
        result = self.__class__.__new__(self.__class__)

        # Avoid recursive references
        memo[id(self)] = result

        # Copies share the provider's client and any MCP server sessions
        for key, value in self.__dict__.items():
            if key in ("provider", "_mcp_manager"):
                setattr(result, key, value)
            elif key == "_model":
                setattr(result, key, copy_model(value))
            else:
                setattr(result, key, copy.deepcopy(value, memo))

        return result


class ChatResponse:
    """
    Chat response object.

    An object that, when displayed, will simulatenously consume (if not
    already consumed) and display the response in a streaming fashion.

    This is useful for interactive use: if the object is displayed, it can
    be viewed as it is being generated. And, if the object is not displayed,
    it can act like an iterator that can be consumed by something else.

    Attributes
    ----------
    content
        The content of the chat response.

    Properties
    ----------
    consumed
        Whether the response has been consumed. If the response has been fully
        consumed, then it can no longer be iterated over, but the content can
        still be retrieved (via the `content` attribute).
    """

    def __init__(self, generator: Generator[str, None]):
        self._generator = generator
        self.content: str = ""

    def __iter__(self) -> Iterator[str]:
        return self

    def __next__(self) -> str:
        chunk = next(self._generator)
        self.content += chunk  # Keep track of accumulated content
        return chunk

    def get_content(self) -> str:
        """
        Get the chat response content as a string.
        """
        for _ in self:
            pass
        return self.content

    @property
    def consumed(self) -> bool:
        return inspect.getgeneratorstate(self._generator) == inspect.GEN_CLOSED

    def __str__(self) -> str:
        return self.get_content()


class ChatResponseAsync:
    """
    Chat response (async) object.

    An object that, when displayed, will simulatenously consume (if not
    already consumed) and display the response in a streaming fashion.

    This is useful for interactive use: if the object is displayed, it can
    be viewed as it is being generated. And, if the object is not displayed,
    it can act like an iterator that can be consumed by something else.

    Attributes
    ----------
    content
        The content of the chat response.

    Properties
    ----------
    consumed
        Whether the response has been consumed. If the response has been fully
        consumed, then it can no longer be iterated over, but the content can
        still be retrieved (via the `content` attribute).
    """

    def __init__(self, generator: AsyncGenerator[str, None]):
        self._generator = generator
        self.content: str = ""

    def __aiter__(self) -> AsyncIterator[str]:
        return self

    async def __anext__(self) -> str:
        chunk = await self._generator.__anext__()
        self.content += chunk  # Keep track of accumulated content
        return chunk

    async def get_content(self) -> str:
        "Get the chat response content as a string."
        async for _ in self:
            pass
        return self.content

    @property
    def consumed(self) -> bool:
        if sys.version_info < (3, 12):
            raise NotImplementedError(
                "Checking for consumed state is only supported in Python 3.12+"
            )
        return inspect.getasyncgenstate(self._generator) == inspect.AGEN_CLOSED


# ----------------------------------------------------------------------------
# Helpers for emitting content
# ----------------------------------------------------------------------------


def emit_user_contents(
    x: Turn,
    emit: Callable[[Content | str], None],
):
    if x.role != "user":
        raise ValueError("Expected a user turn")
    # Only the text: `emit_other_contents()` handles the rest, and routing those
    # as objects rather than through `str(x)` is what lets the display bound them.
    emit(f"## 👤 User turn:\n\n{x.text}\n\n")
    emit_other_contents(x, emit)
    emit("\n\n## 🤖 Assistant turn:\n\n")


def emit_thinking_contents(
    x: Turn,
    emit: Callable[[Content | str], None],
):
    """
    Emit a non-streamed turn's reasoning, ahead of its text.

    The streaming path displays reasoning as it arrives; this is the non-streaming
    equivalent. `emit()` decides whether the current echo mode wants it.
    """
    for content in x.contents:
        if isinstance(content, ContentThinking):
            emit(content)


def emit_web_contents(
    x: Turn,
    emit: Callable[[Content | str], None],
):
    """
    Emit a non-streamed turn's web activity, ahead of its text.

    The streaming path builds the panel as the activity arrives; this is the
    non-streaming equivalent. It goes before the text because the search precedes
    the answer -- including the citations, which the display folds into the same
    panel regardless of the order they're emitted in.
    """
    for content in x.contents:
        if isinstance(content, PROVIDER_ANNOTATION_TYPES):
            emit(content)


def emit_image_contents(
    x: Turn,
    emit: Callable[[Content | str], None],
):
    """Emit a turn's inline images after its text."""
    for content in x.contents:
        if isinstance(content, ContentImageInline):
            emit(content)


def emit_other_contents(
    x: Turn,
    emit: Callable[[Content | str], None],
):
    """
    Emit everything in the turn other than its text.

    Reasoning and web activity are excluded: both are displayed as they arrive
    (streaming) or explicitly before the text (non-streaming), so emitting them
    from the turn's contents too would show them twice. The same goes for
    structured output, which is displayed as the turn's text.
    """
    # Gather other content to emit in _reverse_ order
    to_emit: list[Content | str] = []

    if isinstance(x, AssistantTurn) and x.finish_reason:
        to_emit.append(f"\n\n<< 🤖 finish reason: {x.finish_reason} \\>\\>\n\n")

    has_text = False
    has_other = False
    for content in reversed(x.contents):
        if isinstance(content, ContentText):
            has_text = True
        elif isinstance(content, ContentJson) and isinstance(x, AssistantTurn):
            continue
        elif isinstance(content, (ContentThinking, ContentThinkingDelta)):
            continue
        elif isinstance(content, PROVIDER_ANNOTATION_TYPES):
            # Displayed as a web-activity panel while streaming, or by
            # `emit_web_contents` when not; emitting it here would show it twice.
            continue
        elif isinstance(content, ContentImageInline) and isinstance(x, AssistantTurn):
            # Assistant images were emitted after the text. User images only reach
            # the display through this path.
            continue
        else:
            has_other = True
            to_emit.append(content)

    if has_text and has_other:
        if isinstance(x, UserTurn):
            to_emit.append("<< 👤 other content >>")
        else:
            to_emit.append("<< 🤖 other content >>")

    to_emit.reverse()

    for i, content in enumerate(to_emit):
        if i > 0:
            emit("\n\n")
        emit(content)


# Helper/wrapper class to let Chat know about the currently active display
class ChatMarkdownDisplay:
    def __init__(self, display: MarkdownDisplay, chat: Chat):
        self._display = display
        self._chat = chat

    def __enter__(self):
        self._chat._current_display = self._display
        return self._display.__enter__()

    def __exit__(self, *args, **kwargs):
        result = self._display.__exit__(*args, **kwargs)
        self._chat._current_display = None
        return result

    def append(self, content):
        return self._display.echo(content)


class ToolFailureWarning(RuntimeWarning):
    pass


# By default warnings are shown once; we want to always show them.
warnings.simplefilter("always", ToolFailureWarning)


def as_controller(controller: StreamController | None) -> StreamController:
    """Ensure a non-None, ready-to-use StreamController."""
    if controller is None:
        return StreamController()
    controller._ensure_ready()
    return controller


def close_response(response: Any) -> None:
    """Close a sync streaming response if it supports it."""
    if hasattr(response, "close"):
        response.close()


async def aclose_response(response: Any) -> None:
    """Close an async streaming response, handling both sync and async close."""
    if hasattr(response, "aclose"):
        await response.aclose()
    elif hasattr(response, "close"):
        if inspect.iscoroutinefunction(response.close):
            await response.close()
        else:
            response.close()


def build_assistant_turn(
    provider: Provider,
    model: Model,
    completion: Any,
    *,
    stream: bool,
    has_data_model: bool,
    turns: Sequence[Turn],
) -> AssistantTurn:
    build = provider.stream_turn if stream else provider.value_turn
    try:
        return build(completion, has_data_model=has_data_model, turns=turns)
    except StructuredOutputError:
        # No turn will carry this response's usage, but it was still billed.
        tokens = provider.value_tokens(completion)
        if tokens is not None:
            cost = provider.value_cost(completion, tokens, model=model)
            tokens_log(provider, model.name, tokens, cost)
        raise


def nonstream_yield_text(turn: Turn, data_model: type[BaseModel] | None) -> str:
    if data_model is None:
        return turn.text
    return structured_text(turn) or turn.text


def unstreamed_structured_text(turn: Turn) -> str:
    """
    The structured data of a streamed turn whose data never arrived as text
    (e.g., extraction via a forced tool call), so the stream can still yield it.
    """
    text = structured_text(turn)
    if text:
        warnings.warn(
            "This model can't stream structured data, so it arrives all at once.",
            stacklevel=caller_stacklevel(),
        )
    return text


def structured_text(turn: Turn) -> str:
    # Structured output lives in `ContentJson`, which `turn.text` doesn't include.
    for content in turn.contents:
        if isinstance(content, ContentJson):
            return orjson.dumps(content.value).decode("utf-8")
    return ""


def finalize_assistant_turn(
    provider: Provider, model: Model, turn: Turn
) -> AssistantTurn:
    """Validate turn type, warn on incomplete responses, compute tokens and cost."""
    if not isinstance(turn, AssistantTurn):
        raise TypeError(f"Expected turn to be AssistantTurn, got {type(turn).__name__}")
    # Structured extraction already errored out in the provider, so anything
    # reaching here is a partial response the caller can still use.
    check_finish_reason(turn.finish_reason, "warn")
    if turn.tokens is None and turn.completion:
        turn.tokens = provider.value_tokens(turn.completion)
    if turn.cost is None and turn.completion:
        turn.cost = provider.value_cost(turn.completion, turn.tokens, model=model)
    if turn.tokens is not None:
        tokens_log(provider, model.name, turn.tokens, turn.cost)
    return turn


def is_quarto():
    return os.getenv("QUARTO_PYTHON", None) is not None


def is_positron_notebook():
    try:
        mode = get_ipython().session_mode  # noqa: F821 # type: ignore
        return mode == "notebook"
    except Exception:
        return False


def run_tool(
    tool: Tool,
    request: ContentToolRequest,
    span: Span,
    context: ToolContext,
) -> Generator[Any, None, None]:
    """
    Yield each output of a tool call, running the tool's code (cleanup
    included) inside its `tool_scope()`.

    The scope is left before each output is yielded: staying in it across a
    `yield` would leak it into the consumer's code.
    """
    outputs = tool_outputs(tool, request)
    try:
        while True:
            with tool_scope(span, context):
                try:
                    x = next(outputs)
                except StopIteration:
                    return
            yield x
    finally:
        with tool_scope(span, context):
            outputs.close()


async def run_tool_async(
    tool: Tool,
    request: ContentToolRequest,
    span: Span,
    context: ToolContext,
) -> AsyncGenerator[Any, None]:
    outputs = tool_outputs_async(tool, request)
    try:
        while True:
            with tool_scope(span, context):
                try:
                    x = await outputs.__anext__()
                except StopAsyncIteration:
                    return
            yield x
    finally:
        with tool_scope(span, context):
            await outputs.aclose()


@contextmanager
def tool_scope(span: Span, context: ToolContext) -> Iterator[None]:
    """What a tool's code runs under: its span is current, and `tool_context()` works."""
    with activate_span(span), with_tool_context(context):
        yield


def tool_outputs(tool: Tool, request: ContentToolRequest) -> Generator[Any, None, None]:
    """Call a tool, yielding once for a regular tool and once per item for a generator tool."""
    if isinstance(request.arguments, dict):
        res = tool.func(**request.arguments)
    else:
        res = tool.func(request.arguments)

    if inspect.isgenerator(res):
        yield from res
    else:
        yield res


async def tool_outputs_async(
    tool: Tool, request: ContentToolRequest
) -> AsyncGenerator[Any, None]:
    if isinstance(tool.func, BlockingCall):
        func = tool.func.call_async
    # Awaiting an async generator function's call fails, so it goes through wrap_async()
    elif tool._is_async and not inspect.isasyncgenfunction(tool.func):
        func = tool.func
    else:
        func = wrap_async(tool.func)

    if isinstance(request.arguments, dict):
        res = await func(**request.arguments)
    else:
        res = await func(request.arguments)

    # Unlike `yield from`, a `for` loop doesn't close what it iterates when
    # we're closed early, so the tool's cleanup wouldn't run until garbage
    # collection
    if inspect.isasyncgen(res):
        async with aclosing(res):
            async for x in res:
                yield x
    elif inspect.isgenerator(res):
        with closing(res):
            for x in res:
                yield x
    else:
        yield res


def mcp_session_infos(
    *,
    url: Optional[str],
    command: Optional[str],
    args: Optional[list[str]],
    env: Optional[dict[str, str]],
    cwd: Optional[str | Path],
    headers: Optional[dict[str, str]],
    http_client: Optional[Callable[[], httpx2.AsyncClient]],
    config: Optional[str | Path],
    servers: Optional[str | Sequence[str]],
    name: Optional[str],
    include_tools: Sequence[str],
    exclude_tools: Sequence[str],
    namespace: Optional[str],
) -> list[SessionInfo]:
    if sum(x is not None for x in (url, command, config)) != 1:
        raise ValueError(
            "Exactly one of `url`, `command`, or `config` must be provided."
        )

    if config is None:
        if servers is not None:
            raise ValueError("`servers` only applies with `config`.")
        return [
            mcp_session_info(
                url=url,
                command=command,
                args=args,
                env=env,
                cwd=cwd,
                headers=headers,
                http_client=http_client,
                name=name,
                include_tools=include_tools,
                exclude_tools=exclude_tools,
                namespace=namespace,
            )
        ]

    if any(x is not None for x in (args, env, cwd, headers, http_client, name)):
        raise ValueError(
            "`args`, `env`, `cwd`, `headers`, `http_client`, and `name` don't "
            "apply with `config`."
        )

    selected = read_mcp_config(config, servers)
    if len(selected) > 1 and (include_tools or exclude_tools or namespace):
        raise ValueError(
            "`include_tools`, `exclude_tools`, and `namespace` apply to one server "
            "at a time. Use `servers` to select one of: "
            f"{list(selected)}"
        )
    return [
        mcp_session_info(
            url=server.url,
            command=server.command,
            args=server.args,
            env=server.env,
            cwd=server.cwd,
            headers=server.headers,
            name=server_name,
            include_tools=include_tools,
            exclude_tools=exclude_tools,
            namespace=namespace,
            config_location=f"(see '{server_name}' in config file '{config}')",
        )
        for server_name, server in selected.items()
    ]


def mcp_session_info(
    *,
    url: Optional[str] = None,
    command: Optional[str] = None,
    args: Optional[list[str]] = None,
    env: Optional[dict[str, str]] = None,
    cwd: Optional[str | Path] = None,
    headers: Optional[dict[str, str]] = None,
    http_client: Optional[Callable[[], httpx2.AsyncClient]] = None,
    name: Optional[str],
    include_tools: Sequence[str],
    exclude_tools: Sequence[str],
    namespace: Optional[str],
    transport_kwargs: Optional[dict[str, Any]] = None,
    config_location: Optional[str] = None,
) -> SessionInfo:
    transport_kwargs = transport_kwargs or {}
    if isinstance(include_tools, str):
        include_tools = [include_tools]
    if isinstance(exclude_tools, str):
        exclude_tools = [exclude_tools]

    if (url is None) == (command is None):
        raise ValueError("Exactly one of `url` or `command` must be provided.")
    if include_tools and exclude_tools:
        raise ValueError("Cannot specify both `include_tools` and `exclude_tools`.")

    try_import_mcp()

    if url is not None:
        if args is not None or env is not None or cwd is not None:
            raise ValueError("`args`, `env`, and `cwd` only apply with `command`.")
        check_mcp_http_client(headers, http_client, transport_kwargs)
        return HTTPSessionInfo(
            name=name or "",
            url=url,
            headers=headers,
            http_client=http_client,
            include_tools=include_tools,
            exclude_tools=exclude_tools,
            namespace=namespace,
            transport_kwargs=transport_kwargs,
            config_location=config_location,
        )

    assert command is not None
    if headers is not None or http_client is not None:
        raise ValueError("`headers` and `http_client` only apply with `url`.")
    if env is not None:
        transport_kwargs = {**transport_kwargs, "env": env}
    if cwd is not None:
        transport_kwargs = {**transport_kwargs, "cwd": cwd}
    return STDIOSessionInfo(
        name=name or "",
        command=command,
        args=args or [],
        include_tools=include_tools,
        exclude_tools=exclude_tools,
        namespace=namespace,
        transport_kwargs=transport_kwargs,
        config_location=config_location,
    )


def check_mcp_http_client(
    headers: Optional[dict[str, str]],
    http_client: Optional[Callable[[], httpx2.AsyncClient]],
    transport_kwargs: dict[str, Any],
) -> None:
    if "http_client" in transport_kwargs:
        raise ValueError(
            "`transport_kwargs['http_client']` isn't supported, since an HTTP "
            "client only works on one event loop. Instead, give "
            "`.register_mcp_tools()` or `.register_mcp_tools_async()` a function "
            "that returns a new client: `http_client=lambda: httpx2.AsyncClient(...)`."
        )
    if http_client is None:
        return
    if not callable(http_client):
        raise TypeError(
            "`http_client` must be a function that returns a new client, not a "
            "client: `http_client=lambda: httpx2.AsyncClient(...)`."
        )
    if headers is not None:
        raise ValueError(
            "Provide `headers` or `http_client`, not both. To send headers with "
            "your own HTTP client, set them on the client."
        )
