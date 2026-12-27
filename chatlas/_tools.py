from __future__ import annotations

import inspect
import warnings
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Awaitable,
    Callable,
    Optional,
    cast,
    get_args,
    get_origin,
)

import openai
from pydantic import BaseModel, Field, create_model
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from . import _utils
from ._content import (
    ContentImageInline,
    ContentPDF,
    ContentToolResult,
    ToolAnnotations,
)

__all__ = (
    "Tool",
    "ToolBuiltIn",
    "ToolRejectError",
)

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from mcp import Client as MCPClient
    from mcp import ClientSession as MCPClientSession
    from mcp import Tool as MCPTool
    from mcp.types import ContentBlock as MCPContentBlock
    from openai.types.chat import ChatCompletionToolParam

    MCPClientFactory = Callable[[], AbstractAsyncContextManager["MCPClient"]]


class Tool:
    """
    Define a tool

    Define a Python function for use by a chatbot. The function will always be
    invoked in the current Python process.

    Parameters
    ----------
    func
        The function to be invoked when the tool is called.
    name
        The name of the tool.
    description
        A description of what the tool does.
    parameters
        A dictionary describing the input parameters and their types.
    annotations
        Additional properties that describe the tool and its behavior.
    strict
        Whether to enable strict mode.
    """

    func: Callable[..., Any] | Callable[..., Awaitable[Any]]

    def __init__(
        self,
        *,
        func: Callable[..., Any] | Callable[..., Awaitable[Any]],
        name: str,
        description: str,
        parameters: dict[str, Any],
        annotations: "Optional[ToolAnnotations]" = None,
        strict: Optional[bool] = None,
    ):
        self.name = name
        self.func = func
        self.annotations = annotations
        # An async generator function isn't a coroutine function, but it is still async
        is_async_gen = inspect.isasyncgenfunction(func)
        self._is_async = _utils.is_async_callable(func) or is_async_gen
        schema: "ChatCompletionToolParam" = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
                "strict": strict,
            },
        }
        if strict is None:
            # Remove strict from schema to let provider decide
            del schema["function"]["strict"]
        self.schema = schema

    @classmethod
    def from_func(
        cls: type["Tool"],
        func: Callable[..., Any] | Callable[..., Awaitable[Any]],
        *,
        name: Optional[str] = None,
        model: Optional[type[BaseModel]] = None,
        annotations: "Optional[ToolAnnotations]" = None,
    ) -> "Tool":
        """
        Create a Tool from a Python function

        Parameters
        ----------
        func
            The function to wrap as a tool.
        name
            The name of the tool. If not provided, the name will be inferred from the
            function's name.
        model
            A Pydantic model that describes the input parameters for the function.
            If not provided, the model will be inferred from the function's type hints.
            The primary reason why you might want to provide a model in
            Note that the name and docstring of the model takes precedence over the
            name and docstring of the function.
        annotations
            Additional properties that describe the tool and its behavior.

        Returns
        -------
        Tool
            A new Tool instance wrapping the provided function.

        Raises
        ------
        ValueError
            If there is a mismatch between model fields and function parameters.
        """

        if model is None:
            model = func_to_basemodel(func)

        _validate_model_vs_function(model, func)

        params = basemodel_to_param_schema(model)

        return cls(
            func=func,
            name=name or model.__name__ or func.__name__,
            description=model.__doc__ or func.__doc__ or "",
            parameters=params,
            annotations=annotations,
        )

    @classmethod
    def from_mcp(
        cls: type["Tool"],
        session: "MCPClient | MCPClientSession",
        mcp_tool: "MCPTool",
        *,
        name: Optional[str] = None,
    ) -> "Tool":
        """
        Create a Tool from an MCP tool

        Parameters
        ----------
        session
            The MCP client (or client session) to use for calling the tool.
        mcp_tool
            The MCP tool to wrap.
        name
            The name of the tool as advertised to the LLM. Defaults to the MCP
            tool's name. The MCP server is always called with the MCP tool's
            own name, regardless of this value.

        Returns
        -------
        Tool
            A new Tool instance wrapping the MCP tool.

        Note
        ----
        The MCP result's `_meta` is passed through to the resulting
        :class:`~chatlas.types.ContentToolResult`'s `extra` field, so servers
        can attach client-only metadata (e.g., display hints) that isn't sent
        to the model. When the result carries `structuredContent`, it becomes
        the result's value (which is JSON-dumped for the model), and the
        converted content blocks are preserved client-side under
        `extra["content"]`. Errored results raise instead and never surface
        `_meta` or `structuredContent`.
        """
        return cls._from_mcp(mcp_tool, session=session, name=name)

    @classmethod
    def _from_mcp(
        cls: type["Tool"],
        mcp_tool: "MCPTool",
        *,
        session: "MCPClient | MCPClientSession | None" = None,
        client_factory: "MCPClientFactory | None" = None,
        loop: "_utils.LoopThread | None" = None,
        location: Optional[str] = None,
        name: Optional[str] = None,
    ) -> "Tool":
        """
        Like `from_mcp()`, but the tool also works in sync chats when given a
        `client_factory` (a fresh client per call) or the `loop` that opened
        `session`. `location` describes the server in errors.
        """
        if (session is None) == (client_factory is None):
            raise ValueError(
                "Exactly one of `session` or `client_factory` must be provided."
            )
        if loop is not None and session is None:
            raise ValueError("`loop` requires `session`.")
        if loop is not None and location is None:
            raise ValueError("`loop` requires `location`.")

        from mcp import MCPError
        from mcp.types import CONNECTION_CLOSED

        async def _call(**args: Any) -> ContentToolResult:
            if client_factory is not None:
                try:
                    async with client_factory() as client:
                        result = await client.call_tool(mcp_tool.name, args)
                except Exception as err:
                    # Surface e.g. a connection error, rather than the opaque
                    # "unhandled errors in a TaskGroup" wrapping it
                    inner = _utils.lone_exception(err)
                    if inner is err:
                        raise
                    raise inner from None
            elif loop is not None:
                assert session is not None
                try:
                    result = await session.call_tool(mcp_tool.name, args)
                except MCPError as err:
                    if err.code != CONNECTION_CLOSED:
                        raise
                    raise RuntimeError(
                        f"Lost connection to MCP server {location}"
                    ) from err
            else:
                assert session is not None
                result = await session.call_tool(mcp_tool.name, args)

            # Raise an error if the tool call resulted in an error. It doesn't seem to be
            # very well defined how to get at the error message, but it appears that it gets
            # stored in the `text` attribute of the content. Also, empirically, the error
            # message seems to include `Error executing tool {tool_name}: ...`, so
            if result.is_error:
                texts = [getattr(c, "text", None) for c in result.content]
                err_msg = "\n".join(t for t in texts if isinstance(t, str))
                raise RuntimeError(err_msg or f"Error executing tool {mcp_tool.name}.")

            parts = [mcp_content_to_value(mcp_tool.name, c) for c in result.content]

            # Pass the result's `_meta` through as `extra` so servers can
            # attach client-only metadata (e.g., shinychat's display hints).
            meta = result.meta
            meta_extra = dict(meta) if isinstance(meta, dict) and meta else None

            value: (
                str
                | ContentImageInline
                | ContentPDF
                | dict[str, Any]
                | list[str | ContentImageInline | ContentPDF]
            )
            extra: Optional[dict[str, Any]]
            # structuredContent is always a JSON object; the isinstance() guard
            # doubles as a None check while keeping MagicMock-based tests honest
            # (same rationale as the `meta` guard above).
            structured = result.structured_content
            if isinstance(structured, dict):
                # structuredContent is the machine-readable value for the model
                # (model_format="auto" JSON-dumps it). The converted content
                # blocks are preserved client-side under extra["content"]
                # (which wins over a colliding `_meta["content"]` key).
                value = structured
                if parts:
                    extra = {**(meta_extra or {}), "content": parts}
                else:
                    extra = meta_extra
            else:
                extra = meta_extra
                # A call gets exactly one result. Several parts become a list
                # value, which _content_expand unrolls for providers that only
                # take text.
                if len(parts) == 1:
                    value = parts[0]
                elif all(isinstance(p, str) for p in parts):
                    value = "\n".join(cast("list[str]", parts))
                else:
                    value = parts

            return ContentToolResult(value=value, extra=extra)

        params = mcp_tool_input_schema_to_param_schema(mcp_tool.input_schema)

        # Convert MCP ToolAnnotations to our TypedDict format. mcp 2.0 renamed
        # its fields to snake_case, so dump by alias to keep the camelCase names
        # that match the MCP wire spec (and chatlas's ToolAnnotations).
        # Servers routinely leave individual hints null; ToolAnnotations values
        # are non-nullable, so omit those keys instead of passing None through.
        annotations = None
        if mcp_tool.annotations:
            annotations = cast(
                ToolAnnotations,
                mcp_tool.annotations.model_dump(by_alias=True, exclude_none=True),
            )

        func: Callable[..., Any] = _call
        if client_factory is not None or loop is not None:
            func = _utils.BlockingCall(_call, loop=loop)

        return cls(
            func=func,
            name=name or mcp_tool.name,
            description=mcp_tool.description or "",
            parameters=params,
            annotations=annotations,
            # MCP tools use standard JSON Schema conventions for optional params
            # (not in required array), which requires strict=False for OpenAI
            strict=False,
        )


class ToolBuiltIn:
    """
    Define a built-in provider-specific tool

    This class represents tools that are built into specific providers (like image
    generation). Unlike regular Tool objects, ToolBuiltIn instances pass raw
    provider-specific JSON directly through to the API.

    Subclasses are treated differently: they represent a provider-agnostic
    capability that each provider must translate itself (see `ToolWebSearch`),
    so a provider only accepts the subclasses listed in its
    `supported_builtin_tools` and rejects the rest at `register_tool()` time.

    Parameters
    ----------
    name
        The name of the tool.
    definition
        The raw provider-specific tool definition as a dictionary.
    """

    def __init__(
        self,
        *,
        name: str,
        definition: dict[str, Any],
        description: str = "",
        annotations: "Optional[ToolAnnotations]" = None,
    ):
        self.name = name
        self.definition = definition
        self.description = description
        self.annotations = annotations


class ToolRejectError(Exception):
    """
    Error to represent a tool call being rejected.

    This error is meant to be raised when an end user has chosen to deny a tool
    call. It can be raised in a tool function or in a `.on_tool_request()`
    callback registered via a :class:`~chatlas.Chat`. When used in the callback,
    the tool call is rejected before the tool function is invoked.

    Parameters
    ----------
    reason
        A string describing the reason for rejecting the tool call. This will be
        included in the error message passed to the LLM. In addition to the
        reason, the error message will also include "Tool call rejected." to
        indicate that the tool call was not processed.

    Raises
    -------
    ToolRejectError
        An error with a message informing the LLM that the tool call was
        rejected (and the reason why).

    Examples
    --------
    >>> import os
    >>> import chatlas as ctl
    >>>
    >>> chat = ctl.ChatOpenAI()
    >>>
    >>> def list_files():
    ...     "List files in the user's current directory"
    ...     while True:
    ...         allow = input(
    ...             "Would you like to allow access to your current directory? (yes/no): "
    ...         )
    ...         if allow.lower() == "yes":
    ...             return os.listdir(".")
    ...         elif allow.lower() == "no":
    ...             raise ctl.ToolRejectError(
    ...                 "The user has chosen to disallow the tool call."
    ...             )
    ...         else:
    ...             print("Please answer with 'yes' or 'no'.")
    >>>
    >>> chat.register_tool(list_files)
    >>> chat.chat("What files are available in my current directory?")
    """

    def __init__(self, reason: str = "The user has chosen to disallow the tool call."):
        message = f"Tool call rejected. {reason}"
        super().__init__(message)
        self.message = message


def func_to_schema(
    func: Callable[..., Any] | Callable[..., Awaitable[Any]],
    model: Optional[type[BaseModel]] = None,
) -> "ChatCompletionToolParam":
    if model is None:
        model = func_to_basemodel(func)

    # Throw if there is a mismatch between the model and the function parameters
    params = inspect.signature(func).parameters
    fields = model.model_fields
    diff = set(params) ^ set(fields)
    if diff:
        raise ValueError(
            f"`model` fields must match tool function parameters exactly. "
            f"Fields found in one but not the other: {diff}"
        )

    params = basemodel_to_param_schema(model)

    return {
        "type": "function",
        "function": {
            "name": model.__name__ or func.__name__,
            "description": model.__doc__ or func.__doc__ or "",
            "parameters": params,
        },
    }


def func_to_basemodel(func: Callable) -> type[BaseModel]:
    params = inspect.signature(func).parameters
    fields = {}

    for name, param in params.items():
        annotation = param.annotation
        annotated_field: Optional[FieldInfo] = None

        if annotation == inspect.Parameter.empty:
            warnings.warn(
                f"Parameter `{name}` of function `{name}` has no type hint. "
                "Using `Any` as a fallback."
            )
            annotation = Any
        # Check if annotation is Annotated[...] and extract Field metadata
        elif get_origin(annotation) is Annotated:
            args = get_args(annotation)
            # First arg is the actual type, rest are metadata
            annotation = args[0]
            for metadata in args[1:]:
                if isinstance(metadata, FieldInfo):
                    annotated_field = metadata
                    break

        # create_model() will error if the field name starts with `_` (since Pydantic
        # uses this to indicate private fields). We can work around this by using an alias.
        alias = None
        if name.startswith("_"):
            field_name, alias = (name.lstrip("_"), name)
        else:
            field_name, alias = (name, None)

        # Create the pydantic Field from a "normal" parameter
        if param.default != inspect.Parameter.empty:
            field = Field(default=param.default, alias=alias)
        else:
            field = Field(alias=alias)

        # If we have an Annotated FieldInfo, merge it with alias/default overrides
        if annotated_field is not None:
            field = FieldInfo.merge_field_infos(annotated_field, field)

        # Add the field to our fields dict
        fields[field_name] = (annotation, field)

    return create_model(func.__name__, **fields)


def basemodel_to_param_schema(model: type[BaseModel]) -> dict[str, object]:
    # Lean on openai's ability to translate BaseModel.model_json_schema()
    # to a valid tool schema (this wouldn't be impossible to do ourselves,
    # but it's fair amount of logic to substitute `$refs`, etc.)
    tool = openai.pydantic_function_tool(model)

    fn = tool["function"]
    if "parameters" not in fn:
        raise ValueError("Expected `parameters` in function definition.")

    params = rm_param_titles(fn["parameters"])

    return params


def _validate_model_vs_function(model: type[BaseModel], func: Callable) -> None:
    """Validate that model fields match function parameters."""

    sig_params = inspect.signature(func).parameters
    fields = model.model_fields

    param_names: set[str] = set()

    for field_name, field_info in fields.items():
        param_name = field_info.alias if field_info.alias else field_name

        if param_name not in sig_params:
            raise ValueError(
                f"`model` field `{field_name}` (param name `{param_name}`) "
                f"has no corresponding function parameter."
            )

        param_names.add(param_name)
        param = sig_params[param_name]
        func_has_default = param.default != inspect.Parameter.empty

        if func_has_default and param.default != field_info.default:
            model_default = (
                "no default"
                if field_info.default is PydanticUndefined
                else repr(field_info.default)
            )
            raise ValueError(
                f"Function parameter `{param_name}` has default `{param.default!r}`, "
                f"but model field `{field_name}` has {model_default}. "
                f"These must match in order to create a Tool."
            )

    # Check for function params without corresponding model fields
    extra_params = set(sig_params) - param_names
    if extra_params:
        raise ValueError(
            f"Function parameters {extra_params} have no corresponding model fields."
        )


def mcp_content_to_value(
    tool_name: str, content: "MCPContentBlock"
) -> str | ContentImageInline | ContentPDF:
    if content.type == "text":
        return content.text

    if content.type == "image":
        if content.mime_type not in (
            "image/png",
            "image/jpeg",
            "image/webp",
            "image/gif",
        ):
            raise ValueError(f"Unsupported image MIME type: {content.mime_type}")

        return ContentImageInline(
            data=content.data,
            image_content_type=content.mime_type,
        )

    if content.type == "resource":
        from mcp.types import TextResourceContents

        resource = content.resource
        if isinstance(resource, TextResourceContents):
            blob = resource.text.encode("utf-8")
        else:
            blob = resource.blob.encode("utf-8")

        mime_type = resource.mime_type
        if mime_type == "application/pdf":
            return ContentPDF(data=blob, filename=f"{tool_name}-result.pdf")
        if isinstance(resource, TextResourceContents):
            return content.model_dump_json(by_alias=True, exclude_none=True)
        raise ValueError(f"Unsupported resource MIME type: {mime_type}")

    if content.type == "resource_link":
        return content.model_dump_json(by_alias=True, exclude_none=True)

    raise RuntimeError(f"Unexpected content type: {content.type}")


def mcp_tool_input_schema_to_param_schema(
    input_schema: dict[str, Any],
) -> dict[str, object]:
    params = rm_param_titles(input_schema)

    if "additionalProperties" not in params:
        params["additionalProperties"] = False

    return params


def rm_param_titles(
    params: dict[str, object],
) -> dict[str, object]:
    """
    Remove title fields from JSON Schema.

    Pydantic includes titles at model/field level, but they're not needed
    and just add noise to the schema.
    """
    if "title" in params:
        del params["title"]

    if "properties" in params and isinstance(params["properties"], dict):
        for prop in params["properties"].values():
            if isinstance(prop, dict):
                rm_param_titles(prop)

    return params
