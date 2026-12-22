from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import functools
import inspect
import os
import re
import threading
import time
import weakref
from contextlib import AbstractAsyncContextManager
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

    from anyio.from_thread import start_blocking_portal

    with start_blocking_portal() as portal:
        return portal.call(lambda: coro)


class BlockingCall(Generic[T]):
    """
    A synchronous callable that blocks on an async function (on `loop`, if
    given). Async callers can await `.call_async()` instead.
    """

    def __init__(
        self,
        async_fn: Callable[..., Coroutine[Any, Any, T]],
        loop: LoopThread | None = None,
    ):
        self.async_fn = async_fn
        self.loop = loop

    def __call__(self, *args: Any, **kwargs: Any) -> T:
        if self.loop is not None:
            return self.loop.run(self.async_fn(*args, **kwargs))
        return run_coro_sync(self.async_fn(*args, **kwargs))

    async def call_async(self, *args: Any, **kwargs: Any) -> T:
        if self.loop is not None:
            return await self.loop.run_async(self.async_fn(*args, **kwargs))
        return await self.async_fn(*args, **kwargs)


class LoopThread:
    """
    An event loop running on its own daemon thread.

    Mainly for a held MCP session, which only works on the loop that opened it.
    """

    def __init__(self, name: str) -> None:
        # Only installed with the `mcp` extra
        from anyio.from_thread import start_blocking_portal

        self.name = name
        self._closed = False
        self._lock = threading.Lock()
        self._release: Callable[[], None] | None = None
        self._portal_cm = start_blocking_portal()
        self._portal = self._portal_cm.__enter__()
        self._loop = self._portal.call(asyncio.get_running_loop)
        self._portal.call(threading.current_thread).name = name
        open_loop_threads.add(self)

    def run(self, coro: Coroutine[Any, Any, T]) -> T:
        future = self._submit(coro)
        try:
            return future.result()
        except (Exception, concurrent.futures.CancelledError):
            if self._closed:
                raise self._closed_error() from None
            raise
        except BaseException:
            # e.g. Ctrl+C while waiting: don't leave the call running
            future.cancel()
            raise

    async def run_async(self, coro: Coroutine[Any, Any, T]) -> T:
        future = self._submit(coro)
        try:
            return await asyncio.wrap_future(future)
        except Exception:
            if self._closed:
                raise self._closed_error() from None
            raise
        except asyncio.CancelledError:
            # Cancelled by close(), not by our caller
            if self._closed and future.cancelled():
                raise self._closed_error() from None
            raise

    def hold(self, cm: AbstractAsyncContextManager[T]) -> concurrent.futures.Future[T]:
        """
        Enter `cm` on the loop, and exit it (in the same task) on `.close()`.

        The result is a future for the entered value.
        """
        entered: concurrent.futures.Future[T] = concurrent.futures.Future()
        # So that a cancelled waiter can't cancel it out from under the task
        entered.set_running_or_notify_cancel()

        async def enter_and_wait() -> None:
            release = asyncio.Event()
            try:
                async with cm as value:
                    self._release = release.set
                    entered.set_result(value)
                    await release.wait()
            except BaseException as err:
                if not entered.done():
                    entered.set_exception(err)
                raise

        self._held = self._submit(enter_and_wait())
        return entered

    def close(self, timeout: float = 5.0) -> None:
        """Exit what's held, cancel everything else, then stop the loop."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        open_loop_threads.discard(self)

        try:
            if self._release is not None:
                self._portal.call(self._release)
                concurrent.futures.wait([self._held], timeout)
        finally:
            try:
                self._portal.call(self._portal.stop, True)
                self._portal_cm.__exit__(None, None, None)
            except BaseException:
                # e.g. Ctrl+C: finish cleaning up first, since there's no second try.
                # Before Python 3.13, a thread whose join() was interrupted can't be
                # joined again, so wait on the loop instead.
                deadline = time.monotonic() + timeout
                while not self._loop.is_closed() and time.monotonic() < deadline:
                    time.sleep(0.01)
                raise

    def __deepcopy__(self, memo: dict[int, Any]) -> LoopThread:
        return self

    def _submit(self, coro: Coroutine[Any, Any, T]) -> concurrent.futures.Future[T]:
        with self._lock:
            if self._closed:
                coro.close()
                raise self._closed_error()
            return self._portal.start_task_soon(lambda: coro)

    def _closed_error(self) -> RuntimeError:
        return RuntimeError(f"{self.name} is closed")


open_loop_threads: weakref.WeakSet[LoopThread] = weakref.WeakSet()


@atexit.register
def close_open_loop_threads() -> None:
    # The default timeout outlasts the mcp stdio client's 2s wait for a server
    # to exit on its own, so a slow server still gets terminated
    for loop_thread in list(open_loop_threads):
        loop_thread.close()
