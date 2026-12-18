import time

import pytest
from chatlas._callbacks import CallbackManager


def test_callbacks_lifo_order():
    callbacks = CallbackManager()
    res1: dict[str, object] | None = None
    res2: dict[str, object] | None = None

    def cb1(value):
        nonlocal res1
        res1 = {"value": value, "time": time.time()}

    def cb2(*args):
        nonlocal res2
        res2 = {"value": args, "time": time.time()}

    callbacks.add(cb1)
    callbacks.add(cb2)

    assert callbacks.count() == 2

    # Callbacks don't return a value
    assert callbacks.invoke({"x": 1, "y": 2}) is None

    # Callbacks receive expected arguments
    assert res1 is not None
    assert res2 is not None
    assert res1["value"] == {"x": 1, "y": 2}
    assert res2["value"] == ({"x": 1, "y": 2},)

    # Callbacks are invoked in reverse order
    assert res1["time"] > res2["time"]


def test_add_callback_removal():
    callbacks = CallbackManager()
    res1: float | None = None
    res2: float | None = None

    def cb1():
        nonlocal res1
        res1 = time.time()

    def cb2():
        nonlocal res2
        res2 = time.time()

    rm_cb1 = callbacks.add(cb1)
    callbacks.add(cb2)

    assert callbacks.count() == 2
    callbacks.invoke()

    # Unregistering a callback
    assert res1 is not None
    assert res2 is not None
    res1_first = res1
    res2_first = res2
    rm_cb1()
    assert callbacks.count() == 1
    callbacks.invoke()
    assert res1 == res1_first  # first callback result hasn't changed
    assert res2 is not None
    assert res2 > res2_first  # second callback was evaluated

    # Unregistering callbacks are idempotent
    cb_list = callbacks.get_callbacks()
    rm_cb1()  # should not raise an error
    # Callback list hasn't changed
    assert callbacks.get_callbacks() == cb_list


def test_invoke_rejects_callback_returning_an_awaitable(recwarn):
    callbacks = CallbackManager()

    async def do_work():
        pass

    # Not `async def` itself, so `is_async_callable()` doesn't catch it, but
    # there's no event loop here to run the coroutine it returns.
    callbacks.add(lambda: do_work())  # noqa: PLW0108

    with pytest.raises(RuntimeError, match="Can't use async callbacks"):
        callbacks.invoke()

    # The rejected coroutine is closed rather than left dangling, so this
    # doesn't also raise an unrelated "coroutine was never awaited" warning.
    assert len(recwarn) == 0


@pytest.mark.asyncio
async def test_invoke_async_awaits_coroutine_returned_by_sync_callback():
    callbacks = CallbackManager()
    ran = False

    async def do_work():
        nonlocal ran
        ran = True

    # A plain (non-`async def`) callback that returns a coroutine -- e.g. a
    # lambda wrapping an async call -- isn't itself detected as async, but
    # its returned coroutine should still be awaited rather than silently
    # dropped.
    callbacks.add(lambda: do_work())  # noqa: PLW0108

    await callbacks.invoke_async()

    assert ran is True
