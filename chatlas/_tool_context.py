from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator, Sequence

from ._content import ContentToolRequest
from ._turn import Turn

tool_context_var: ContextVar["ToolContext"] = ContextVar("chatlas_tool_context")


@dataclass(frozen=True)
class ToolContext:
    """
    The context available to a tool while it's being called.

    An instance of this class is returned by `tool_context()`. It's read-only
    -- if a tool needs to share mutable state with other tools or with the
    calling code, give it a shared object (e.g. a class instance, or a
    variable captured in a closure) when you define it.

    Parameters
    ----------
    request
        The tool request that triggered this call.
    turns
        The conversation history up to and including the assistant turn that
        issued `request` (including the system prompt, if any, as the first
        turn). Sibling tool results from the same turn aren't included yet,
        since they're only added to the conversation once every tool request
        in the turn has been handled.
    """

    request: ContentToolRequest
    turns: Sequence[Turn]


def tool_context() -> ToolContext:
    """
    Access the context of the tool call currently in flight.

    Call this from inside a tool function to see which
    [](`~chatlas.ContentToolRequest`) triggered the call, and the conversation
    history that led up to it, without needing the `Chat` object passed in as
    an argument.

    This works the same way for synchronous, `async`, and generator tools: a
    `contextvars.ContextVar` keeps its value across `await` points within the
    same task, so (unlike some other languages' dynamic-scoping mechanisms)
    there's no need to capture the context before the first `await`.

    Returns
    -------
    ToolContext
        The context of the currently-running tool call.

    Raises
    ------
    RuntimeError
        If called outside of a tool invocation made by a `Chat`. Use
        `with_tool_context()` to supply a context when testing a tool
        function on its own.

    Examples
    --------
    ```python
    from chatlas import tool_context


    def current_request_id() -> str:
        "Report the id of the tool request currently being handled."
        return tool_context().request.id
    ```
    """
    try:
        return tool_context_var.get()
    except LookupError:
        raise RuntimeError(
            "tool_context() must be called from inside a tool that's currently "
            "being invoked by a Chat. Use with_tool_context() to supply a "
            "context when testing a tool function on its own."
        ) from None


@contextmanager
def with_tool_context(context: ToolContext) -> Iterator[ToolContext]:
    """
    Temporarily make a tool context available.

    This is mainly useful for testing a tool function that calls
    `tool_context()` outside of a live `Chat`.

    Parameters
    ----------
    context
        The context to make available to `tool_context()` for the duration of
        the `with` block.

    Examples
    --------
    ```python
    from chatlas import ContentToolRequest, ToolContext, tool_context, with_tool_context


    def current_request_id() -> str:
        return tool_context().request.id


    request = ContentToolRequest(id="abc", name="current_request_id", arguments={})
    with with_tool_context(ToolContext(request=request, turns=[])):
        assert current_request_id() == "abc"
    ```
    """
    token = tool_context_var.set(context)
    try:
        yield context
    finally:
        tool_context_var.reset(token)
