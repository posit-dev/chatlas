import inspect
from collections import OrderedDict
from typing import Any, Callable

from ._utils import is_async_callable


class CallbackManager:
    def __init__(self) -> None:
        self._callbacks: dict[str, Callable[..., Any]] = OrderedDict()
        self._id: int = 1

    def add(self, callback: Callable[..., Any]) -> Callable[[], None]:
        callback_id = self._next_id()
        self._callbacks[callback_id] = callback

        def _rm_callback() -> None:
            self._callbacks.pop(callback_id, None)

        return _rm_callback

    def invoke(self, *args: Any, **kwargs: Any) -> None:
        if not self._callbacks:
            return

        # Invoke in reverse insertion order
        for callback_id in reversed(list(self._callbacks.keys())):
            callback = self._callbacks[callback_id]
            if is_async_callable(callback):
                raise RuntimeError(
                    "Can't use async callbacks with `.chat()`/`.stream()`."
                    "Async callbacks can only be used with `.chat_async()`/`.stream_async()`."
                )
            result = callback(*args, **kwargs)
            # Catch a callback that isn't itself `async def` (so the check
            # above didn't catch it), but that returns an awaitable anyway
            # (e.g. a lambda wrapping an async call) -- there's no event
            # loop here to await it on, so it would otherwise be silently
            # dropped.
            if inspect.isawaitable(result):
                # Close it before raising rather than leaving it dangling,
                # which would otherwise surface as an unrelated "coroutine
                # was never awaited" warning alongside this error.
                close = getattr(result, "close", None)
                if callable(close):
                    close()
                raise RuntimeError(
                    "Can't use async callbacks with `.chat()`/`.stream()`."
                    "Async callbacks can only be used with `.chat_async()`/`.stream_async()`."
                )

    async def invoke_async(self, *args: Any, **kwargs: Any) -> None:
        if not self._callbacks:
            return

        # Invoke in reverse insertion order
        for callback_id in reversed(list(self._callbacks.keys())):
            callback = self._callbacks[callback_id]
            result = callback(*args, **kwargs)
            # `is_async_callable()` only recognizes `async def` callables.
            # A plain callable that itself returns an awaitable (e.g. a
            # lambda wrapping an async call) wouldn't be detected there, so
            # await any awaitable result rather than silently dropping it.
            if inspect.isawaitable(result):
                await result

    def count(self) -> int:
        return len(self._callbacks)

    def get_callbacks(self) -> list[Callable[..., Any]]:
        return list(self._callbacks.values())

    def _next_id(self) -> str:
        current_id = self._id
        self._id += 1
        return str(current_id)
