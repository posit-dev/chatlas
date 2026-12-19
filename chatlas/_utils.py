from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import functools
import inspect
import os
import re
from typing import (
    Any,
    AsyncIterable,
    Awaitable,
    Callable,
    Coroutine,
    Generic,
    Iterable,
    TypeVar,
    cast,
)

import httpx
import httpx2

from ._typing_extensions import ParamSpec, TypedDict, TypeGuard


class AnyTypeDict(TypedDict, total=False):
    pass


HTTPClientKwargs = TypeVar("HTTPClientKwargs", bound=AnyTypeDict)


def split_http_client_kwargs(
    kwargs: HTTPClientKwargs,
) -> tuple[HTTPClientKwargs, HTTPClientKwargs]:
    """Split kwargs, removing incompatible http_client for sync/async."""
    sync_kwargs = kwargs.copy()
    async_kwargs = kwargs.copy()

    http_client = kwargs.get("http_client")
    if isinstance(http_client, (httpx.AsyncClient, httpx2.AsyncClient)):
        sync_kwargs.pop("http_client")
    elif isinstance(http_client, (httpx.Client, httpx2.Client)):
        async_kwargs.pop("http_client")

    return sync_kwargs, async_kwargs


# --------------------------------------------------------------------
# wrap_async() and is_async_callable() was copied from shiny/_utils.py
# --------------------------------------------------------------------

R = TypeVar("R")  # Return type
P = ParamSpec("P")


def wrap_async(
    fn: Callable[P, R] | Callable[P, Awaitable[R]],
) -> Callable[P, Awaitable[R]]:
    """
    Given a synchronous function that returns R, return an async function that wraps the
    original function. If the input function is already async, then return it unchanged.
    """

    if is_async_callable(fn):
        return fn

    fn = cast(Callable[P, R], fn)

    @functools.wraps(fn)
    async def fn_async(*args: P.args, **kwargs: P.kwargs) -> R:
        return fn(*args, **kwargs)

    return fn_async


def is_async_callable(
    obj: Callable[P, R] | Callable[P, Awaitable[R]],
) -> TypeGuard[Callable[P, Awaitable[R]]]:
    """
    Determine if an object is an async function.

    This is a more general version of `inspect.iscoroutinefunction()`, which only works
    on functions. This function works on any object that has a `__call__` method, such
    as a class instance.

    Returns
    -------
    :
        Returns True if `obj` is an `async def` function, or if it's an object with a
        `__call__` method which is an `async def` function.
    """
    if inspect.iscoroutinefunction(obj):
        return True
    if hasattr(obj, "__call__"):  # noqa: B004
        if inspect.iscoroutinefunction(obj.__call__):  # type: ignore
            return True

    return False


def wrap_async_iterable(x: Iterable[Any] | AsyncIterable[Any]) -> AsyncIterable[Any]:
    """
    Given any iterable, return an async iterable. The async iterable will yield the
    values of the original iterable, but will also yield control to the event loop
    after each value. This is useful when you want to interleave processing with other
    tasks, or when you want to simulate an async iterable from a regular iterable.
    """

    if isinstance(x, AsyncIterable):
        return x

    if not isinstance(x, Iterable):
        raise TypeError("wrap_async_iterable requires an Iterable object.")

    return MakeIterableAsync(x)


class MakeIterableAsync:
    def __init__(self, iterable: Iterable[Any]):
        self.iterable = iterable

    def __aiter__(self):
        self.iterator = iter(self.iterable)
        return self

    async def __anext__(self):
        try:
            value = next(self.iterator)
            await asyncio.sleep(0)  # Yield control to the event loop
            return value
        except StopIteration:
            raise StopAsyncIteration


T = TypeVar("T")


def drop_none(x: dict[str, T | None]) -> dict[str, T]:
    return {k: v for k, v in x.items() if v is not None}


# https://docs.pytest.org/en/latest/example/simple.html#pytest-current-test-environment-variable
def is_testing():
    return os.environ.get("PYTEST_CURRENT_TEST", None) is not None


class MISSING_TYPE:
    """
    A singleton representing a missing value.
    """

    pass


MISSING = MISSING_TYPE()


def default_if_missing(value: T | None | MISSING_TYPE, default: T) -> T | None:
    """
    Resolve an option, keeping `None` distinct from "not passed".

    For use where `None` is itself meaningful (e.g. it turns a bound off), so it
    can't double as the "use the default" signal.
    """
    if isinstance(value, MISSING_TYPE):
        return default
    return value


# --------------------------------------------------------------------
# html_escape was copied from htmltools/_utils.py
# --------------------------------------------------------------------


HTML_ESCAPE_TABLE = {
    "&": "&amp;",
    ">": "&gt;",
    "<": "&lt;",
}

HTML_ATTRS_ESCAPE_TABLE = {
    **HTML_ESCAPE_TABLE,
    '"': "&quot;",
    "'": "&apos;",
    "\r": "&#13;",
    "\n": "&#10;",
}


def truncate_lines(text: str, max_lines: int) -> str:
    """
    Cap `text` at `max_lines`, noting how many lines were dropped.

    A terminal can't scroll inside a region the way a browser can, so the count is
    what stands in for a scrollbar: it tells you the output was cut and by how much.
    """
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    n_dropped = len(lines) - max_lines
    plural = "" if n_dropped == 1 else "s"
    return "\n".join([*lines[:max_lines], f"# … {n_dropped} more line{plural}"])


def format_bytes(n: int) -> str:
    """
    A byte count at human scale: `512 B`, `5.4 KB`, `219 KB`, `3.0 MB`.

    Three significant figures below 10 units and none above, so the width stays
    roughly constant in a label that sits next to other fields.
    """
    if n < 1024:
        return f"{n} B"
    size = float(n)
    for unit in ("KB", "MB", "GB", "TB"):
        size /= 1024.0
        if size < 1024 or unit == "TB":
            if size < 10:
                rounded = round(size, 1)
                return (
                    f"{rounded:.0f} {unit}"
                    if rounded >= 10
                    else f"{rounded:.1f} {unit}"
                )
            rounded = round(size)
            if rounded < 1024 or unit == "TB":
                return f"{rounded:.0f} {unit}"
    raise AssertionError("unreachable")


def html_escape(text: str, attr: bool = True) -> str:
    table = HTML_ATTRS_ESCAPE_TABLE if attr else HTML_ESCAPE_TABLE
    if not re.search("|".join(table), text):
        return text
    for key, value in table.items():
        text = text.replace(key, value)
    return text


def lone_exception(err: Exception) -> Exception:
    """
    The exception inside an exception group that holds just one (as anyio's
    task groups raise, e.g. from the `mcp` package's transports), else `err`.
    """
    inner = getattr(err, "exceptions", None)
    if isinstance(inner, tuple) and len(inner) == 1 and isinstance(inner[0], Exception):
        return lone_exception(inner[0])
    return err


def run_coro_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine to completion from synchronous code.

    Inside an already-running event loop (e.g. a Jupyter notebook cell), the
    coroutine runs on a worker thread's own loop, and the caller blocks until
    it's done.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    # copy_context() so contextvars (e.g. the active OTel span) carry over
    ctx = contextvars.copy_context()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(ctx.run, asyncio.run, coro).result()
    finally:
        # Don't wait on the worker if the caller was interrupted (e.g. Ctrl+C)
        pool.shutdown(wait=False)


class BlockingCall(Generic[T]):
    """
    A synchronous callable that blocks on an async function.

    Async callers can await `.async_fn` directly instead, so they don't block
    their event loop.
    """

    def __init__(self, async_fn: Callable[..., Coroutine[Any, Any, T]]):
        self.async_fn = async_fn

    def __call__(self, *args: Any, **kwargs: Any) -> T:
        return run_coro_sync(self.async_fn(*args, **kwargs))
