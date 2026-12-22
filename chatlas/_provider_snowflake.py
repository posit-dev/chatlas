from __future__ import annotations

import os
from typing import (
    TYPE_CHECKING,
    Generator,
    Literal,
    Optional,
    TypedDict,
    Union,
    overload,
)

import orjson
from pydantic import BaseModel

from ._chat import Chat
from ._content import (
    Content,
    ContentJson,
    ContentText,
    ContentThinking,
    ContentThinkingDelta,
    ContentToolRequest,
    ContentToolResult,
)
from ._model import Model, as_model
from ._provider import Provider, StandardModelParamNames, StandardModelParams
from ._tools import Tool, ToolBuiltIn, basemodel_to_param_schema
from ._turn import AssistantTurn, Turn, parse_structured_json
from ._utils import drop_none

if TYPE_CHECKING:
    import snowflake.core.cortex.inference_service._generated.models as models
    from snowflake.core.rest import Event, SSEClient
    from snowflake.snowpark import Session

    Completion = models.NonStreamingCompleteResponse
    CompletionChunk = models.StreamingCompleteResponseDataEvent

    # Manually constructed TypedDict equivalent of models.CompleteRequest
    class CompleteRequest(TypedDict, total=False):
        """
        CompleteRequest parameters for Snowflake Cortex LLMs.

        See `snowflake.core.cortex.inference_service.CompleteRequest` for more details.
        """

        temperature: Union[float, int]
        """Temperature controls the amount of randomness used in response generation. A higher temperature corresponds to more randomness."""

        top_p: Union[float, int]
        """Threshold probability for nucleus sampling. A higher top-p value increases the diversity of tokens that the model considers, while a lower value results in more predictable output."""

        max_tokens: int
        """The maximum number of output tokens to produce. The default value is model-dependent."""

        guardrails: models.GuardrailsConfig
        """Controls whether guardrails are enabled."""

        tool_choice: models.ToolChoice
        """Determines how tools are selected."""


def ChatSnowflake(
    *,
    system_prompt: Optional[str] = None,
    model: Optional[str | Model] = None,
    cache: Literal["5m", "none"] = "5m",
    connection_name: Optional[str] = None,
    account: Optional[str] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    private_key_file: Optional[str] = None,
    private_key_file_pwd: Optional[str] = None,
    session: Optional["Session"] = None,
    kwargs: Optional[dict[str, "str | int"]] = None,
) -> Chat["CompleteRequest", "Completion"]:
    """
    Chat with a Snowflake Cortex LLM

    https://docs.snowflake.com/en/user-guide/snowflake-cortex/llm-functions

    Each `ChatSnowflake()` holds an underlying Snowpark session (and Snowflake
    connection). In long-lived applications that create a chat per session
    (e.g., Shiny), call [`Chat.close()`](`chatlas.Chat.close`) when the session
    ends to release it -- for example, `session.on_ended(chat.close)`.

    Prerequisites
    -------------

    ::: {.callout-note}
    ## Python requirements

    `ChatSnowflake` requires the `snowflake-core` and
    `snowflake-snowpark-python` packages:
    `pip install "chatlas[snowflake]"`.
    :::

    ::: {.callout-note}
    ## Snowflake credentials

    Snowflake provides a handful of ways to authenticate, but it's recommended
    to use [key-pair
    auth](https://docs.snowflake.com/en/developer-guide/python-connector/python-connector-connect#label-python-connection-toml)
    to generate a `private_key_file`. It's also recommended to place your
    credentials in a [`connections.toml`
    file](https://docs.snowflake.com/en/developer-guide/snowpark/python/creating-session#connect-by-using-the-connections-toml-file).

    This way, once your credentials are in the `connections.toml` file, you can
    simply call `ChatSnowflake(connection_name="my_connection")` to
    authenticate. If you don't want to use a `connections.toml` file, you can
    specify the connection parameters directly (with `account`, `user`,
    `password`, etc.).
    :::


    Parameters
    ----------
    system_prompt
        A system prompt to set the behavior of the assistant.
    model
        The model to use for the chat. The default, None, will pick a reasonable
        default, and warn you about it. We strongly recommend explicitly
        choosing a model for all but the most casual use.
    cache
        How long to cache inputs for Claude models. Defaults to "5m" (five
        minutes), the only duration Snowflake supports. Set to "none" to
        disable caching. Other models are unaffected.
    connection_name
        The name of the connection (i.e., section) within the connections.toml file.
        This is useful if you want to keep your credentials in a connections.toml file
        rather than specifying them directly in the arguments.
        https://docs.snowflake.com/en/developer-guide/snowpark/python/creating-session#connect-by-using-the-connections-toml-file
    account
        Your Snowflake account identifier. Required if `connection_name` is not provided.
        https://docs.snowflake.com/en/user-guide/admin-account-identifier
    user
        Your Snowflake user name. Required if `connection_name` is not provided.
    password
        Your Snowflake password. Required if doing password authentication and
        `connection_name` is not provided.
    private_key_file
        The path to your private key file. Required if you are using key pair authentication.
        https://docs.snowflake.com/en/user-guide/key-pair-auth
    private_key_file_pwd
        The password for your private key file. Required if you are using key pair authentication.
        https://docs.snowflake.com/en/user-guide/key-pair-auth
    session
        A `snowflake.snowpark.Session` to use for the connection. If not
        provided, a new session will be created from the other connection
        parameters. Note that calling
        [`Chat.close()`](`chatlas.Chat.close`) does not close a
        caller-supplied `Session` -- it only closes a session that chatlas
        created itself.
    kwargs
        Additional keyword arguments passed along to the Snowflake connection builder. These can
        include any parameters supported by the `snowflake-snowpark-python` package.
        https://docs.snowflake.com/en/developer-guide/snowpark/python/creating-session#connect-by-specifying-connection-parameters
    """

    model = as_model(model, default="claude-sonnet-5")

    return Chat(
        provider=SnowflakeProvider(
            connection_name=connection_name,
            account=account,
            user=user,
            password=password,
            private_key_file=private_key_file,
            private_key_file_pwd=private_key_file_pwd,
            session=session,
            cache=cache,
            kwargs=kwargs,
        ),
        model=model,
        system_prompt=system_prompt,
    )


class SnowflakeProvider(
    Provider["Completion", "CompletionChunk", "CompletionChunk", "CompleteRequest"]
):
    def __init__(
        self,
        *,
        connection_name: Optional[str],
        account: Optional[str],
        user: Optional[str],
        password: Optional[str],
        private_key_file: Optional[str],
        private_key_file_pwd: Optional[str],
        session: Optional["Session"],
        name: str = "Snowflake",
        cache: Literal["5m", "none"] = "5m",
        kwargs: Optional[dict[str, "str | int"]],
    ):
        try:
            from snowflake.core import Root
            from snowflake.snowpark import Session
        except ImportError:
            raise ImportError(
                "`ChatSnowflake()` requires the `snowflake-core` and "
                "`snowflake-snowpark-python` packages. "
                "Please install them via `pip install 'chatlas[snowflake]'`."
            )
        super().__init__(name=name)
        self._cache: Literal["5m", "none"] = cache

        # Snowflake uses the User Agent header to identify "partner applications",
        # and this application parameter seems to be the best way to set it.
        # This will identify requests as coming from "py_chatlas" (unless an explicit
        # partner application is set via the ambient SF_PARTNER environment variable).
        # https://docs.snowflake.com/en/developer-guide/python-connector/python-connector-api#functions
        application = os.environ.get("SF_PARTNER", "py_chatlas")

        if session is None:
            configs: dict[str, str | int] = drop_none(
                {
                    "connection_name": connection_name,
                    "account": account,
                    "user": user,
                    "password": password,
                    "private_key_file": private_key_file,
                    "private_key_file_pwd": private_key_file_pwd,
                    "application": application,
                    **(kwargs or {}),
                }
            )
            session = Session.builder.configs(configs).create()
            self._owns_session = True
        else:
            self._owns_session = False

        self._session = session
        self._cortex_service = Root(self._session).cortex_inference_service

        # Best-effort endpoint discovery, for telemetry. The Cortex REST API
        # is served from the account host.
        try:
            conn = session.connection
            host = getattr(conn, "host", None)
            if host:
                protocol = getattr(conn, "protocol", None) or "https"
                self._base_url = f"{protocol}://{host}"
        except Exception:
            pass

    def close(self) -> None:
        """
        Close the underlying Snowpark session (and its Snowflake connection),
        unless the session was supplied by the caller.
        """
        if self._owns_session:
            self._session.close()

    def list_models(self):
        raise NotImplementedError(
            ".list_models() is not yet implemented for Snowflake. "
            "To view model availability online, see https://docs.snowflake.com/user-guide/snowflake-cortex/aisql#availability"
        )

    @overload
    def chat_perform(
        self,
        *,
        model: Model,
        stream: Literal[False],
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional["CompleteRequest"] = None,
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
        kwargs: Optional["CompleteRequest"] = None,
    ): ...

    def chat_perform(
        self,
        *,
        model: Model,
        stream: bool,
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional["CompleteRequest"] = None,
    ):
        req = self._complete_request(
            stream, turns, tools, data_model, kwargs, model=model
        )
        client = self._cortex_service.complete(req)

        try:
            events = client.events()
        except Exception as e:
            data = parse_request_object(client)
            if data is None:
                raise e
            return data

        if stream:
            return generate_event_data(events)

        for evt in events:
            if evt.data:
                return parse_event_data(evt.data, stream=False)

    @overload
    async def chat_perform_async(
        self,
        *,
        model: Model,
        stream: Literal[False],
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional["CompleteRequest"] = None,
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
        kwargs: Optional["CompleteRequest"] = None,
    ): ...

    async def chat_perform_async(
        self,
        *,
        model: Model,
        stream: bool,
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional["CompleteRequest"] = None,
    ):
        req = self._complete_request(
            stream, turns, tools, data_model, kwargs, model=model
        )
        res = self._cortex_service.complete_async(req)
        # TODO: is there a way to get the SSEClient result without blocking?
        client = res.result()

        try:
            events = client.events()
        except Exception as e:
            data = parse_request_object(client)
            if data is None:
                raise e
            return data

        if stream:
            return generate_event_data_async(events)

        for evt in events:
            if evt.data:
                return parse_event_data(evt.data, stream=False)

    def _complete_request(
        self,
        stream: bool,
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]] = None,
        kwargs: Optional["CompleteRequest"] = None,
        *,
        model: Model,
    ):
        from snowflake.core.cortex.inference_service import CompleteRequest

        req = CompleteRequest(
            model=model.name,
            messages=self._as_request_messages(turns, model),
            stream=stream,
        )

        if tools:
            req.tools = req.tools or []
            snow_tools = [self._as_snowflake_tool(tool) for tool in tools.values()]
            req.tools.extend(snow_tools)

        if data_model is not None:
            import snowflake.core.cortex.inference_service._generated.models as models

            params = basemodel_to_param_schema(data_model)
            req.response_format = models.CompleteRequestResponseFormat(
                type="json",
                schema={
                    "type": "object",
                    "properties": params["properties"],
                    "required": params["required"],
                },
            )

        if kwargs:
            for k, v in kwargs.items():
                if hasattr(req, k):
                    setattr(req, k, v)
                else:
                    raise ValueError(
                        f"Unknown parameter {k} for Snowflake CompleteRequest. "
                        "Please check the Snowflake documentation for valid parameters."
                    )

        return req

    def stream_content(self, chunk, completion, turns=()) -> list[Content]:
        if not chunk.choices:
            return []
        delta = chunk.choices[0].delta
        if delta is None:
            return []
        if delta.get("type") == "anthropic":
            thinking = delta["content_list"][-1]["anthropic"]["thinking"].get(
                "thinking"
            )
            return [ContentThinkingDelta(thinking=thinking)] if thinking else []
        if "content" not in delta:
            return []
        return [ContentText.model_construct(text=delta["content"])]

    # Snowflake sort-of follows OpenAI/Anthropic streaming formats except they
    # don't have the critical "index" field in the delta that the merge logic
    # depends on (i.e., OpenAI), or official start/stop events (i.e.,
    # Anthropic). So we have to do some janky merging here.
    #
    # This was done in a panic to get working asap, so don't judge :) I wouldn't
    # be surprised if Snowflake realizes how bad this streaming format is and
    # changes it in the future (thus probably breaking this code :( ).
    def stream_merge_chunks(self, completion, chunk):
        if completion is None:
            return chunk

        # Usage only arrives non-empty on the final chunk; earlier chunks
        # carry none at all (see parse_event_data()).
        new_usage = getattr(chunk, "usage", None)
        if new_usage is not None:
            object.__setattr__(completion, "usage", new_usage)

        if completion.choices is None or chunk.choices is None:
            raise ValueError(
                "Unexpected None for completion.choices. Please report this issue."
            )

        if completion.choices[0].delta is None or chunk.choices[0].delta is None:
            raise ValueError(
                "Unexpected None for completion.choices[0].delta. Please report this issue."
            )

        delta = completion.choices[0].delta
        new_delta = chunk.choices[0].delta
        if "content_list" not in delta or "content_list" not in new_delta:
            raise ValueError(
                "Expected content_list to be in completion.choices[0].delta. Please report this issue."
            )

        content_list = delta["content_list"]
        new_content_list = new_delta["content_list"]
        if not isinstance(content_list, list) or not isinstance(new_content_list, list):
            raise ValueError(
                f"Expected content_list to be a list, got {type(new_content_list)}"
            )

        if new_delta["type"] == "tool_use":
            # Presence of "tool_use_id" indicates a new tool request; otherwise, we're
            # expecting input parameters
            if "tool_use_id" in new_delta:
                del new_delta["text"]  # why is this here :eye-roll:?
                content_list.append(new_delta)
            elif "input" in new_delta:
                # find most recent content with type: "tool_use" and append to that
                for i in range(len(content_list) - 1, -1, -1):
                    if "tool_use_id" in content_list[i]:
                        content_list[i]["input"] = content_list[i].get("input", "")
                        content_list[i]["input"] += new_delta["input"]
                        break
            else:
                raise ValueError(
                    f"Unexpected tool_use delta: {new_delta}. Please report this issue."
                )
        # Text and thinking deltas carry no block-boundary marker, so only the
        # item at the tail of content_list can still be open: a delta of the same
        # type extends it, anything else starts a new block.
        elif new_delta["type"] == "text":
            text = new_delta["text"]
            last = content_list[-1] if content_list else None
            if last is not None and last.get("type") == "text":
                last["text"] += text
            # Snowflake ends every stream with an empty text delta.
            elif text:
                content_list.append({"type": "text", "text": text})
        elif new_delta["type"] == "anthropic":
            # A thinking block streams as "thinking" fragments, then "signature"
            # fragments.
            new_thinking = new_content_list[-1]["anthropic"]["thinking"]
            last = content_list[-1] if content_list else None
            if last is not None and last.get("type") == "anthropic":
                thinking = last["anthropic"]["thinking"]
                if "thinking" in new_thinking:
                    thinking["thinking"] = (
                        thinking.get("thinking", "") + new_thinking["thinking"]
                    )
                if "signature" in new_thinking:
                    thinking["signature"] = (
                        thinking.get("signature", "") + new_thinking["signature"]
                    )
            else:
                content_list.append(new_content_list[-1])
        else:
            raise ValueError(
                f"Unexpected streaming delta type: {new_delta['type']}. Please report this issue."
            )

        completion.choices[0].delta["content_list"] = content_list

        return completion

    def stream_turn(self, completion, has_data_model, turns=()):
        import snowflake.core.cortex.inference_service._generated.models as models

        completion_dict = completion.model_dump()
        delta = completion_dict["choices"][0].pop("delta")
        completion_dict["choices"][0]["message"] = delta
        # model_dump() above drops `usage` (not a declared field on the
        # streaming model; see parse_event_data()), so carry it over directly.
        usage = getattr(completion, "usage", None)
        if usage is not None:
            completion_dict["usage"] = usage
        completion = models.NonStreamingCompleteResponse.model_construct(
            **completion_dict
        )
        return self._as_turn(completion, has_data_model)

    def value_turn(self, completion, has_data_model, turns=()):
        return self._as_turn(completion, has_data_model)

    def value_tokens(self, completion):
        usage = completion.usage
        if usage is None:
            return None

        # For Claude and OpenAI models, prompt_tokens excludes cache reads and
        # writes. (Non-streamed open-weight models include reads, but the
        # response doesn't say which model produced it.)
        cache_write = usage.cache_write_input_tokens or 0
        cache_read = usage.cache_read_input_tokens or 0

        return (
            (usage.prompt_tokens or 0) + cache_write,
            usage.completion_tokens or 0,
            cache_read,
        )

    def token_count(
        self,
        turns: list[Turn],
        *,
        model: Model,
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
    ) -> int:
        raise NotImplementedError(
            "Snowflake does not currently support token counting."
        )

    async def token_count_async(
        self,
        turns: list[Turn],
        *,
        model: Model,
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
    ) -> int:
        raise NotImplementedError(
            "Snowflake does not currently support token counting."
        )

    def _as_request_messages(self, turns: list[Turn], model: Model):
        from snowflake.core.cortex.inference_service import CompleteRequestMessagesInner

        cache_control = self._cache_control(model)

        res: list[CompleteRequestMessagesInner] = []
        for i, turn in enumerate(turns):
            req = CompleteRequestMessagesInner(
                role=turn.role,
                content=turn.text,
            )
            for x in turn.contents:
                if isinstance(x, ContentToolRequest):
                    req.content_list = req.content_list or []
                    req.content_list.append(
                        {
                            "type": "tool_use",
                            "tool_use": {
                                "tool_use_id": x.id,
                                "name": x.name,
                                "input": x.arguments,
                            },
                        }
                    )
                elif isinstance(x, ContentToolResult):
                    # Snowflake does like empty content
                    req.content = req.content or "[tool_result]"
                    req.content_list = req.content_list or []
                    req.content_list.append(
                        {
                            "type": "tool_results",
                            "tool_results": {
                                "tool_use_id": x.id,
                                "name": x.name,
                                "content": [
                                    {"type": "text", "text": x.get_model_value()}
                                ],
                            },
                        }
                    )
                elif isinstance(x, ContentThinking):
                    # Snowflake rejects a replayed thinking block unless both
                    # "thinking" and "signature" are non-empty.
                    extra = x.extra or {}
                    signature = extra.get("signature")
                    if x.thinking and signature:
                        req.content_list = req.content_list or []
                        req.content_list.append(
                            {
                                "type": "anthropic",
                                "anthropic": {
                                    "thinking": {
                                        "thinking": x.thinking,
                                        "signature": signature,
                                    }
                                },
                            }
                        )
                elif isinstance(x, ContentJson):
                    text = orjson.dumps(x.value).decode("utf-8")
                    req.content = req.content or text

            # Mark the system prompt and the last content block of the latest
            # turn, matching Anthropic's prefix-caching recommendation:
            # https://docs.claude.com/en/docs/build-with-claude/prompt-caching#how-automatic-prefix-checking-works
            if cache_control and (turn.role == "system" or i == len(turns) - 1):
                self._mark_cache_control(req, cache_control)

            res.append(req)
        return res

    def _cache_control(self, model: Model) -> Optional[dict]:
        if self._cache == "none" or not model.name.startswith("claude"):
            return None
        return {"type": "ephemeral"}

    @staticmethod
    def _mark_cache_control(req, cache_control: dict) -> None:
        if req.content_list:
            last = req.content_list[-1]
            # Thinking blocks don't support cache_control.
            if last.get("type") != "anthropic":
                last["cache_control"] = cache_control
        elif req.content:
            # Snowflake rejects a message with both `content` and a text
            # block in `content_list`.
            req.content_list = [
                {"type": "text", "text": req.content, "cache_control": cache_control}
            ]
            req.content = None

    def _as_turn(self, completion: "Completion", has_data_model: bool) -> AssistantTurn:
        import snowflake.core.cortex.inference_service._generated.models as models

        if not completion.choices:
            return AssistantTurn([])

        choice = completion.choices[0]
        if isinstance(choice, dict):
            choice = models.NonStreamingCompleteResponseChoicesInner.from_dict(choice)

        message = choice.message
        if message is None:
            return AssistantTurn([])

        contents: list[Content] = []
        content_list = message.content_list or []
        # Text sent alongside a tool call is a preamble ("Let me check..."),
        # not the structured data, which arrives after the tool loop.
        has_tool_call = any("tool_use_id" in content for content in content_list)
        parse_json = has_data_model and not has_tool_call
        for content in content_list:
            if "text" in content:
                if parse_json:
                    contents.append(parse_structured_json(content["text"]))
                else:
                    contents.append(ContentText(text=content["text"]))
            elif "anthropic" in content:
                thinking = content["anthropic"].get("thinking", {})
                contents.append(
                    ContentThinking(
                        thinking=thinking.get("thinking", ""),
                        extra={"signature": thinking["signature"]}
                        if "signature" in thinking
                        else None,
                    )
                )
            elif "tool_use_id" in content:
                params = content.get("input", "{}")
                try:
                    params = orjson.loads(params)
                except orjson.JSONDecodeError:
                    raise ValueError(
                        f"Failed to parse tool_use input: {params}. Please report this issue."
                    )
                contents.append(
                    ContentToolRequest(
                        name=content["name"],
                        id=content["tool_use_id"],
                        arguments=params,
                    )
                )

        return AssistantTurn(
            contents,
            # TODO: no finish_reason in Snowflake?
            # finish_reason=completion.choices[0].finish_reason,
            completion=completion,
        )

    # N.B. this is currently the best documentation I can find for how tool calling works
    # https://quickstarts.snowflake.com/guide/getting-started-with-tool-use-on-cortex-and-anthropic-claude/index.html#5
    def _as_snowflake_tool(self, tool: Tool | ToolBuiltIn):
        import snowflake.core.cortex.inference_service._generated.models as models

        if isinstance(tool, ToolBuiltIn):
            raise NotImplementedError(
                "Built-in tools are not yet supported for Snowflake. "
                "Please use custom tools via Tool instances."
            )

        func = tool.schema["function"]
        params = func.get("parameters", {})

        props = params.get("properties", {})
        if not isinstance(props, dict):
            raise ValueError(
                f"Tool function parameters must be a dictionary, got {type(props)}"
            )

        required = params.get("required", [])
        if not isinstance(required, list):
            raise ValueError(
                f"Tool function required parameters must be a list, got {type(required)}"
            )

        input_schema = models.ToolToolSpecInputSchema(
            type="object",
            properties=props or None,
            required=required or None,
        )

        spec = models.ToolToolSpec(
            type="generic",
            name=func["name"],
            description=func.get("description", ""),
            input_schema=input_schema,
        )

        return models.Tool(tool_spec=spec)

    def translate_model_params(self, params: StandardModelParams) -> "CompleteRequest":
        res: "CompleteRequest" = {}
        if "temperature" in params:
            res["temperature"] = params["temperature"]

        if "top_p" in params:
            res["top_p"] = params["top_p"]

        if "max_tokens" in params:
            res["max_tokens"] = params["max_tokens"]

        return res

    def supported_model_params(self) -> set[StandardModelParamNames]:
        return {
            "temperature",
            "top_p",
            "max_tokens",
        }


# Yield parsed event data from the Snowflake SSEClient
# (this is only needed for the streaming case).
def generate_event_data(events: Generator["Event", None, None]):
    for x in events:
        if x.data:
            yield parse_event_data(x.data, stream=True)


# Same thing for the async case.
async def generate_event_data_async(events: Generator["Event", None, None]):
    for x in events:
        if x.data:
            yield parse_event_data(x.data, stream=True)


@overload
def parse_event_data(
    data: str, stream: Literal[True]
) -> "models.StreamingCompleteResponseDataEvent": ...


@overload
def parse_event_data(
    data: str, stream: Literal[False]
) -> "models.NonStreamingCompleteResponse": ...


def parse_event_data(
    data: str, stream: bool
) -> "models.NonStreamingCompleteResponse | models.StreamingCompleteResponseDataEvent":
    "Parse the (JSON) event data from Snowflake using the relevant pydantic model."
    import snowflake.core.cortex.inference_service._generated.models as models

    try:
        obj = orjson.loads(data)
        if stream:
            chunk = models.StreamingCompleteResponseDataEvent.from_dict(obj)
            # The generated model doesn't declare a `usage` field (unlike
            # NonStreamingCompleteResponse), so from_dict() silently drops it.
            # Attach it ourselves, bypassing attribute validation, so
            # stream_merge_chunks() can carry it through to the final turn.
            usage = obj.get("usage")
            if usage:
                object.__setattr__(chunk, "usage", models.Usage.from_dict(usage))
            return chunk
        else:
            return models.NonStreamingCompleteResponse.from_dict(obj)
    except Exception:
        raise ValueError(
            f"Failed to parse Snowflake event data: {data}. "
            "Please report this error here: https://github.com/posit-dev/chatlas/issues/new"
        )


# At the time writing, .events() flat out errors in the stream=False case since
# the Content-Type is set to application/json;charset=utf-8, and SSEClient
# doesn't know how to handle that.
# https://github.com/snowflakedb/snowflake-ml-python/blob/6910e96/snowflake/cortex/_sse_client.py#L69
#
# So, do some janky stuff here to get the data out of the response.
#
# If and when snowflake fixes this, we can remove the try/except block.
def parse_request_object(
    client: "SSEClient",
) -> "Optional[models.NonStreamingCompleteResponse]":
    try:
        import urllib3

        if isinstance(client._event_source, urllib3.response.HTTPResponse):
            return parse_event_data(
                client._event_source.data.decode("utf-8"),
                stream=False,
            )
    except Exception:
        pass

    return None
