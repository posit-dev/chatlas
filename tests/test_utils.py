import contextvars
import threading

import pytest

from chatlas._utils import BlockingCall, run_coro_sync

var: contextvars.ContextVar[str] = contextvars.ContextVar("var", default="unset")


async def _forty_two():
    return 42


async def _read_var():
    return var.get()


async def _thread_name():
    return threading.current_thread().name


def test_run_coro_sync_outside_loop():
    assert run_coro_sync(_forty_two()) == 42


@pytest.mark.asyncio
async def test_run_coro_sync_inside_loop():
    # e.g. a sync call from a Jupyter notebook cell, which runs inside a loop
    assert run_coro_sync(_forty_two()) == 42


@pytest.mark.asyncio
async def test_run_coro_sync_inside_loop_keeps_contextvars():
    token = var.set("set")
    try:
        assert run_coro_sync(_read_var()) == "set"
    finally:
        var.reset(token)


@pytest.mark.asyncio
async def test_run_coro_sync_inside_loop_propagates_errors():
    async def boom():
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        run_coro_sync(boom())


def test_blocking_call_runs_async_fn():
    call = BlockingCall(_forty_two)
    assert call() == 42
    assert call.async_fn is _forty_two
