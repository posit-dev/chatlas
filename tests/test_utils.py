import asyncio
import contextvars
import copy
import os
import signal
import threading
import time

import pytest
from chatlas._utils import BlockingCall, LoopThread, run_coro_sync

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


def test_run_coro_sync_interrupt_inside_loop_cancels_the_coroutine():
    cleaned_up = threading.Event()

    async def call():
        try:
            await asyncio.sleep(10)
        finally:
            await asyncio.sleep(0.1)
            cleaned_up.set()

    async def cell():
        threading.Timer(0.2, os.kill, (os.getpid(), signal.SIGINT)).start()
        with pytest.raises(KeyboardInterrupt):
            run_coro_sync(call())

    # Not asyncio.run(), whose own SIGINT handler gets in the way (Jupyter's
    # loop doesn't have one)
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(cell())
    finally:
        loop.close()
    assert cleaned_up.is_set()


def test_blocking_call_runs_async_fn():
    call = BlockingCall(_forty_two)
    assert call() == 42
    assert call.async_fn is _forty_two


def test_loop_thread_runs_on_its_own_thread():
    lt = LoopThread("test loop")
    try:
        assert lt.run(_thread_name()) == "test loop"
    finally:
        lt.close()


@pytest.mark.asyncio
async def test_loop_thread_run_async_does_not_block_caller_loop():
    lt = LoopThread("test loop")
    ticks = 0

    async def heartbeat():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.05)
            ticks += 1

    hb = asyncio.create_task(heartbeat())
    try:
        await lt.run_async(asyncio.sleep(0.3))
        assert ticks >= 3
    finally:
        hb.cancel()
        lt.close()


def test_loop_thread_run_keeps_contextvars():
    lt = LoopThread("test loop")
    token = var.set("set")
    try:
        assert lt.run(_read_var()) == "set"
    finally:
        var.reset(token)
        lt.close()


@pytest.mark.asyncio
async def test_loop_thread_run_async_keeps_contextvars():
    lt = LoopThread("test loop")
    token = var.set("set")
    try:
        assert await lt.run_async(_read_var()) == "set"
    finally:
        var.reset(token)
        lt.close()


def _sleep_until_cancelled(cancelled: threading.Event):
    async def sleeper():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    return sleeper()


@pytest.mark.asyncio
async def test_loop_thread_caller_cancellation_cancels_remote():
    lt = LoopThread("test loop")
    cancelled = threading.Event()
    try:
        task = asyncio.create_task(lt.run_async(_sleep_until_cancelled(cancelled)))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await asyncio.to_thread(cancelled.wait, 1)
    finally:
        lt.close()


def test_loop_thread_interrupt_cancels_remote():
    lt = LoopThread("test loop")
    cancelled = threading.Event()
    try:
        threading.Timer(0.2, os.kill, (os.getpid(), signal.SIGINT)).start()
        with pytest.raises(KeyboardInterrupt):
            lt.run(_sleep_until_cancelled(cancelled))
        assert cancelled.wait(1)
    finally:
        lt.close()


def test_loop_thread_interrupted_close_finishes_cleanup():
    lt = LoopThread("test loop")
    cleaned_up = threading.Event()

    async def slow_cleanup():
        try:
            await asyncio.sleep(10)
        finally:
            await asyncio.sleep(0.5)
            cleaned_up.set()

    t = threading.Thread(
        target=lambda: pytest.raises(RuntimeError, lt.run, slow_cleanup()),
        daemon=True,
    )
    t.start()
    time.sleep(0.2)
    threading.Timer(0.1, os.kill, (os.getpid(), signal.SIGINT)).start()
    with pytest.raises(KeyboardInterrupt):
        lt.close()
    assert cleaned_up.is_set()
    t.join(3)
    assert not t.is_alive()


def test_loop_thread_close_timeout_fails_in_flight_run():
    lt = LoopThread("test loop")
    errors: list[BaseException] = []

    async def slow_cleanup():
        try:
            await asyncio.sleep(10)
        finally:
            await asyncio.sleep(10)

    def worker():
        try:
            lt.run(slow_cleanup())
        except BaseException as e:
            errors.append(e)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    time.sleep(0.2)
    lt.close(timeout=0.2)
    t.join(3)
    assert not t.is_alive()
    assert "test loop is closed" in str(errors[0])


def test_loop_thread_close_lets_tasks_use_their_children_to_clean_up():
    # e.g. an MCP session sends its goodbye through the transport's own tasks
    lt = LoopThread("test loop")
    replies: list[str] = []

    async def parent():
        ask = asyncio.Event()
        reply: asyncio.Future[str] = asyncio.get_running_loop().create_future()

        async def child():
            await ask.wait()
            reply.set_result("goodbye")

        task = asyncio.create_task(child())
        try:
            await asyncio.sleep(10)
        finally:
            ask.set()
            replies.append(await asyncio.wait_for(reply, 1))
            await task

    t = threading.Thread(target=lambda: pytest.raises(RuntimeError, lt.run, parent()))
    t.start()
    time.sleep(0.2)
    lt.close()
    t.join(3)
    assert replies == ["goodbye"]


def test_loop_thread_close_fails_in_flight_run():
    lt = LoopThread("test loop")
    errors: list[BaseException] = []

    def worker():
        try:
            lt.run(asyncio.sleep(10))
        except BaseException as e:
            errors.append(e)

    t = threading.Thread(target=worker)
    t.start()
    time.sleep(0.2)
    lt.close()
    t.join(3)
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "test loop is closed" in str(errors[0])


@pytest.mark.asyncio
async def test_loop_thread_close_fails_in_flight_run_async():
    lt = LoopThread("test loop")
    task = asyncio.create_task(lt.run_async(asyncio.sleep(10)))
    await asyncio.sleep(0.2)
    await asyncio.to_thread(lt.close)
    with pytest.raises(RuntimeError, match="test loop is closed"):
        await task


def test_loop_thread_close_is_idempotent_and_rejects_new_work():
    lt = LoopThread("test loop")
    lt.close()
    lt.close()
    assert lt.closed
    with pytest.raises(RuntimeError, match="test loop is closed"):
        lt.run(_forty_two())


def test_loop_thread_deepcopy_is_identity():
    lt = LoopThread("test loop")
    try:
        assert copy.deepcopy(lt) is lt
    finally:
        lt.close()


def test_blocking_call_with_loop_runs_on_loop_thread():
    lt = LoopThread("held")
    try:
        assert BlockingCall(_thread_name, loop=lt)() == "held"
    finally:
        lt.close()


@pytest.mark.asyncio
async def test_blocking_call_async_with_loop_runs_on_loop_thread():
    lt = LoopThread("held")
    try:
        assert await BlockingCall(_thread_name, loop=lt).call_async() == "held"
    finally:
        lt.close()


@pytest.mark.asyncio
async def test_blocking_call_async_without_loop_awaits_directly():
    name = threading.current_thread().name
    assert await BlockingCall(_thread_name).call_async() == name
