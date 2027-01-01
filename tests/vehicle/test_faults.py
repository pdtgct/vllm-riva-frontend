"""The owner registry, the two supervision tasks and fault escalation."""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace

import grpc
import pytest
from support.fake_session import Block, Raise, Return, failed, refused
from support.riva import config_request, recognize, recognize_request

# ------------------------------------------------------------- registry


# @spec ING-EP-106
async def test_registry_records_persist_until_unregistered() -> None:
    from vllm_riva_frontend.admission import OwnerKind
    from vllm_riva_frontend.lifecycle import OwnerRegistry

    registry = OwnerRegistry()
    task = asyncio.ensure_future(asyncio.sleep(0))
    record = registry.register(OwnerKind.file_route, task)
    await task
    assert record in registry.records.values(), (
        "a finished task keeps its record"
    )
    continuation = asyncio.ensure_future(asyncio.Event().wait())
    registry.attach_continuation(record, continuation)
    assert record.continuation is continuation
    assert record in registry.records.values(), "kept under its continuation"
    continuation.cancel()
    await asyncio.wait({continuation})
    registry.unregister(record)
    assert record not in registry.records.values()


# @spec ING-EP-106, ING-ADM-013
async def test_one_stream_owner_is_registered_for_the_stream_lifetime(
    started, fake_factory, clock, helpers
) -> None:
    from vllm_riva_frontend.admission import OwnerKind

    plugin, _ = started
    run, lease = await helpers.stream_with_lease(plugin, fake_factory, clock)
    records = list(plugin.registry.records.values())
    assert [r.kind for r in records] == [OwnerKind.stream]
    block = Block()
    lease.script("release", block)
    run.requests.close()
    await helpers.settle_until(clock, lambda: block.entered.is_set())
    assert len(plugin.registry.records) == 1, "kept until the last cleanup step"
    assert plugin.ingress.count == 1
    block.release()
    await helpers.settle_until(clock, lambda: run.done)
    assert not plugin.registry.records
    assert plugin.ingress.count == 0


# @spec ING-EP-106
async def test_one_registered_owner_per_admitted_surface_and_no_other_tasks(
    started, test_app, fake_factory, fake_transcription, clock, helpers
) -> None:
    from support.asgi import asgi_http
    from support.realtime import RealtimeClient

    from vllm_riva_frontend.admission import OwnerKind

    plugin, _ = started
    supervisors = {plugin.fault_collector, plugin.listener_monitor}
    baseline = asyncio.all_tasks()
    run, _lease = await helpers.stream_with_lease(plugin, fake_factory, clock)
    client = RealtimeClient(test_app, clock)
    await client.open_session(helpers.realtime_update()["session"])
    block = Block()
    fake_transcription.script(block)
    body, headers = helpers.file_request_body()
    request = asyncio.ensure_future(
        asgi_http(
            test_app, "POST", helpers.file_route(), headers=headers, body=body
        )
    )
    await helpers.settle_until(clock, lambda: fake_transcription.calls != [])
    kinds = sorted(r.kind for r in plugin.registry.records.values())
    assert kinds == sorted(
        [OwnerKind.stream, OwnerKind.realtime, OwnerKind.file_route]
    )
    test_tasks = {run.task, client.ws.task, request}
    # Tasks running the frontend's or the fakes' code; the ASGI framework's
    # and core's own tasks are not the plugin's.
    new = {
        task
        for task in asyncio.all_tasks() - baseline - test_tasks
        if any(
            part in _code_file(task)
            for part in ("vllm_riva_frontend", "/tests/support/")
        )
    }
    allowed = (
        helpers.frontend_tasks(plugin)
        | fake_factory.owned_tasks()
        | supervisors
    )
    assert new <= allowed, f"tasks outside the registry: {new - allowed}"
    block.release()
    await asyncio.wait_for(request, 5.0)
    await client.disconnect()
    run.requests.close()
    await helpers.settle_until(clock, lambda: run.done)


def _code_file(task: asyncio.Task) -> str:
    """The source file of the coroutine ``task`` runs, or ``""``."""
    code = getattr(task.get_coro(), "cr_code", None)
    return "" if code is None else code.co_filename


# @spec ING-EP-106
async def test_recognize_registers_one_recognize_owner(
    started, fake_transcription, clock, helpers
) -> None:
    from support.audio import pcm16_bytes, pcm16_sine

    from vllm_riva_frontend.admission import OwnerKind

    plugin, _ = started
    block = Block()
    fake_transcription.script(block)
    call = asyncio.ensure_future(
        recognize(
            plugin.servicer, recognize_request(pcm16_bytes(pcm16_sine(0.5)))
        )
    )
    await helpers.settle_until(clock, lambda: fake_transcription.calls != [])
    kinds = [r.kind for r in plugin.registry.records.values()]
    assert kinds == [OwnerKind.recognize]
    block.release()
    await asyncio.wait_for(call, 5.0)
    await helpers.settle_until(clock, lambda: not plugin.registry.records)


# @spec ING-EP-106
async def test_file_route_registers_one_file_route_owner(
    started, test_app, fake_transcription, clock, helpers
) -> None:
    from support.asgi import asgi_http

    from vllm_riva_frontend.admission import OwnerKind

    plugin, _ = started
    block = Block()
    fake_transcription.script(block)
    body, headers = helpers.file_request_body()
    request = asyncio.ensure_future(
        asgi_http(
            test_app,
            "POST",
            helpers.file_route(),
            headers=headers,
            body=body,
        )
    )
    await helpers.settle_until(clock, lambda: fake_transcription.calls != [])
    kinds = [r.kind for r in plugin.registry.records.values()]
    assert kinds == [OwnerKind.file_route]
    block.release()
    response = await asyncio.wait_for(request, 5.0)
    assert response.status == 200
    await helpers.settle_until(clock, lambda: not plugin.registry.records)


# @spec ING-EP-106
async def test_realtime_session_registers_one_realtime_owner(
    started, test_app, fake_factory, clock, helpers
) -> None:
    from support.realtime import RealtimeClient

    from vllm_riva_frontend.admission import OwnerKind

    plugin, _ = started
    client = RealtimeClient(test_app, clock)
    assert await client.connect()
    await helpers.settle_until(clock, lambda: bool(plugin.registry.records))
    kinds = [r.kind for r in plugin.registry.records.values()]
    assert kinds == [OwnerKind.realtime]
    await client.disconnect()
    await helpers.settle_until(clock, lambda: not plugin.registry.records)


# ---------------------------------------------------------- fault collector


# @spec ING-EP-067
async def test_collector_drains_the_factory_every_second(
    started, fake_factory, clock
) -> None:
    plugin, _ = started
    first = len(fake_factory.drains)
    times = []
    for _ in range(3):
        await clock.advance(1.0)
        times.append(clock.monotonic())
    collected = fake_factory.drains[first:]
    assert len(collected) == 3
    for value, now in zip(collected, times, strict=True):
        assert value <= now, "an immediate deadline"
        assert value >= now - 1.0


# @spec ING-EP-067, ING-EP-111
async def test_collected_fault_is_recorded_and_escalated(
    started, fake_factory, clock, helpers
) -> None:
    plugin, state = started
    fake_factory.faults.append(RuntimeError("orphan retirement failed"))
    await clock.advance(1.0)
    await helpers.settle_until(clock, lambda: plugin.fault is not None)
    assert plugin.ready(state) is False
    assert state.request_shutdown.calls == 1


# @spec ING-EP-067
async def test_collector_drains_every_second_serialized(
    started, fake_factory, clock, helpers
) -> None:
    plugin, state = started
    block = Block()
    fake_factory.script("drain", block)
    await clock.advance(1.0)
    await helpers.settle_until(clock, lambda: block.entered.is_set())
    in_flight = len(fake_factory.drains)
    task = helpers.begin_drain(plugin, state, 4)
    await clock.settle(20)
    assert len(fake_factory.drains) == in_flight, (
        "the shutdown's factory drain waits for the collector's call"
    )
    block.release()
    await helpers.drive(clock, task)
    assert fake_factory.max_concurrent_drains == 1
    assert len(fake_factory.drains) > in_flight
    helpers.factory_settlement(fake_factory)


# @spec ING-EP-100
@pytest.mark.parametrize("ending", ["drain", "stop"])
async def test_drain_and_stop_end_collector_without_cancel(
    started, fake_factory, clock, helpers, ending
) -> None:
    plugin, state = started
    collector = plugin.fault_collector
    fault = RuntimeError("collected while ending")
    # A collection call in progress when the collector is told to end.
    block = Block(then=Return([fault]))
    fake_factory.script("drain", block)
    await clock.advance(1.0)
    await helpers.settle_until(clock, lambda: block.entered.is_set())
    if ending == "drain":
        task = helpers.begin_drain(plugin, state, 4)
    else:
        task = asyncio.ensure_future(plugin.stop(state))
    await clock.settle(20)
    assert not collector.done(), "the call in progress is not cut short"
    block.release()
    await helpers.drive(clock, task)
    assert collector.done()
    assert not collector.cancelled(), "ended by its signal"
    assert plugin.fault is fault, "its faults are recorded"


class _CancelCountingTask(asyncio.tasks._PyTask):  # type: ignore[name-defined]
    """A task that counts the calls to its ``cancel``."""

    def __init__(self, coro, *, loop) -> None:
        super().__init__(coro, loop=loop)
        self.cancels = 0

    def cancel(self, msg=None) -> bool:
        self.cancels += 1
        return super().cancel(msg)


# @spec ING-EP-100, ING-EP-067
@pytest.mark.parametrize("when", ["between_calls", "during_a_call"])
async def test_collector_ends_by_its_signal_and_is_never_cancelled(
    clock, when
) -> None:
    """``request_stop`` ends the collector without cancelling its task.

    Between two calls the period's wait ends on the signal; during a call
    the call completes and its faults are recorded, then the collector ends.
    """
    from vllm_riva_frontend.lifecycle import FaultCollector

    fault = RuntimeError("collected while stopping")
    entered, release = asyncio.Event(), asyncio.Event()
    calls: list[float] = []

    class Factory:
        async def drain(self, deadline):
            calls.append(deadline)
            entered.set()
            await release.wait()
            return [fault]

    recorded: list[BaseException] = []
    collector = FaultCollector(Factory(), 1.0, recorded.append, clock=clock)
    task = _CancelCountingTask(collector.run(), loop=asyncio.get_running_loop())
    await clock.settle()
    if when == "during_a_call":
        await clock.advance(1.0)
        await asyncio.wait_for(entered.wait(), 2)
    collector.request_stop()
    await clock.settle()
    if when == "during_a_call":
        assert not task.done(), "the call in progress was cut short"
        release.set()
    await asyncio.wait_for(task, 2)
    assert task.cancels == 0, "the collector was cancelled"
    assert not task.cancelled()
    assert clock.sleepers == 0, "the period's timer outlived the collector"
    if when == "during_a_call":
        assert recorded == [fault]
    else:
        assert calls == [] and recorded == []


# @spec ING-EP-100
async def test_rolled_back_start_cancels_the_collector(
    initialized, monkeypatch
) -> None:
    import vllm_riva_frontend.lifecycle as lifecycle

    plugin, state = initialized

    class Boom:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("monitor failed")

    monkeypatch.setattr(lifecycle, "ListenerMonitor", Boom)
    with pytest.raises(RuntimeError, match="monitor failed"):
        await plugin.start(state)
    assert plugin.fault_collector is not None
    assert plugin.fault_collector.cancelled()


# --------------------------------------------------------- listener monitor


# @spec ING-EP-016, ING-EP-111
async def test_unexpected_listener_exit_is_a_fault(started, helpers) -> None:
    plugin, state = started
    await plugin.server.stop(None)
    await helpers.until(lambda: plugin.fault is not None)
    assert plugin.ready(state) is False
    assert state.request_shutdown.calls == 1


# @spec ING-EP-016
async def test_listener_exit_caused_by_drain_or_stop_is_not_a_fault(
    started, clock, helpers
) -> None:
    plugin, state = started
    await helpers.drive(clock, helpers.begin_drain(plugin, state, 20))
    await asyncio.sleep(0.02)
    assert plugin.fault is None
    await helpers.drive(clock, plugin.stop(state))
    await asyncio.sleep(0.02)
    assert plugin.fault is None
    assert state.request_shutdown.calls == 0


# ------------------------------------------------------------- escalation


# @spec ING-EP-111
async def test_engine_dead_on_the_stream_path_escalates(
    started, fake_factory, clock, helpers
) -> None:
    plugin, state = started
    run, lease = await helpers.stream_with_lease(plugin, fake_factory, clock)
    lease.script("feed", Raise(failed("engine_dead")))
    run.requests.push(helpers.audio_message())
    await helpers.settle_until(clock, lambda: run.done)
    run.assert_status(grpc.StatusCode.UNAVAILABLE, "service_unavailable")
    assert plugin.fault is not None
    assert plugin.ready(state) is False
    assert state.request_shutdown.calls == 1


# @spec ING-EP-111
async def test_engine_dead_open_refusal_escalates(
    started, fake_factory, clock, helpers
) -> None:
    plugin, state = started
    fake_factory.script("open", Raise(failed("engine_dead")))
    run = helpers.stream(
        plugin, plugin.clock, config_request(), helpers.audio_message()
    )
    await helpers.settle_until(clock, lambda: run.done)
    assert state.request_shutdown.calls == 1
    assert plugin.ready(state) is False


# @spec ING-EP-101
@pytest.mark.parametrize(
    "reason", ["rejected_input", "expired", "abnormal_end"]
)
async def test_other_lease_failures_do_not_escalate(
    started, fake_factory, clock, helpers, reason
) -> None:
    plugin, state = started
    run, lease = await helpers.stream_with_lease(plugin, fake_factory, clock)
    lease.script("feed", Raise(failed(reason)))
    run.requests.push(helpers.audio_message())
    await helpers.settle_until(clock, lambda: run.done)
    assert state.request_shutdown.calls == 0
    assert plugin.fault is None
    assert plugin.ready(state) is True


# @spec ING-EP-044
async def test_cleanup_bound_expiry_is_not_an_escalation_trigger(
    started, fake_factory, clock, helpers
) -> None:
    plugin, state = started
    run, lease = await helpers.stream_with_lease(plugin, fake_factory, clock)
    lease.script("release", Block())
    run.context.cancel()
    await helpers.settle_until(clock, lambda: "release" in lease.names())
    await clock.advance(plugin.config.session_cleanup_timeout + 1)
    await helpers.settle_until(clock, lambda: run.done)
    assert state.request_shutdown.calls == 0
    assert plugin.fault is None
    assert plugin.ready(state) is True


# @spec ING-EP-045
async def test_engine_death_on_the_file_path_is_not_escalated(
    started, test_app, fake_transcription, clock, helpers
) -> None:
    from support.asgi import asgi_http
    from vllm.v1.engine.exceptions import EngineDeadError

    plugin, state = started
    fake_transcription.script(Raise(EngineDeadError()))
    body, headers = helpers.file_request_body()
    response = await asgi_http(
        test_app, "POST", helpers.file_route(), headers=headers, body=body
    )
    assert response.status is not None and response.status >= 500
    with contextlib.suppress(AssertionError):
        await helpers.settle_until(
            clock, lambda: plugin.fault is not None, rounds=20
        )
    assert plugin.fault is None
    assert state.request_shutdown.calls == 0


# ----------------------------------------------------- death of the engine


async def _file_call(app, plugin, surface, helpers):
    """Send one file; return its HTTP or gRPC status and its details."""
    from support.asgi import asgi_http
    from support.audio import pcm16_bytes, pcm16_sine

    if surface == "route":
        body, headers = helpers.file_request_body()
        response = await asgi_http(
            app, "POST", helpers.file_route(), headers=headers, body=body
        )
        return response.status, response.body.decode()
    outcome = await recognize(
        plugin.servicer, recognize_request(pcm16_bytes(pcm16_sine(0.5)))
    )
    return outcome.status, outcome.details


# @spec ING-EP-120
async def test_the_engine_watch_reports_a_death_once(clock) -> None:
    from vllm_riva_frontend.engine_exit import EngineExit, EngineWatch

    errored, deaths = False, []
    watch = EngineWatch(lambda: errored, lambda: deaths.append(1), clock)
    registry = SimpleNamespace(engine_watch=watch)
    watch.start()
    call = EngineExit(registry, clock)
    assert call.pending == {watch.gone} and call.clip(None) is None
    await clock.advance(1.0)
    assert not watch.gone.done()
    errored = True
    await clock.advance(1.0)
    assert watch.gone.done() and deaths == [1]
    assert call.pending == set() and not call.expired
    assert call.clip(None) == call.deadline == clock.monotonic() + 1.0
    assert call.clip(clock.monotonic() + 0.5) == clock.monotonic() + 0.5
    await clock.advance(1.0)
    assert call.expired and watch.dead() and deaths == [1]
    assert EngineExit(SimpleNamespace(), clock).pending == set()


# @spec ING-EP-120
async def test_an_ended_engine_watch_asks_no_more(clock) -> None:
    from vllm_riva_frontend.engine_exit import EngineWatch

    asked: list[int] = []
    watch = EngineWatch(lambda: bool(asked.append(1)), list, clock)
    watch.start()
    watch.stop()
    await clock.advance(5.0)
    assert asked == [1] and not watch.dead() and asked == [1]


# @spec ING-EP-120, ING-EP-065, ING-EP-045
async def test_engine_death_closes_admission_and_requests_no_shutdown(
    started, clock
) -> None:
    """No request has to arrive: the watch's timer finds the death."""
    plugin, state = started
    plugin.engine_client.die()
    await clock.advance(1.0)
    assert plugin.admission_open is False
    assert plugin.fault is not None
    assert plugin.ready(state) is False
    assert state.request_shutdown.calls == 0, "core's watchdog ends the server"


# @spec ING-EP-120, ING-ADM-018
@pytest.mark.parametrize("surface", ["route", "recognize", "stream"])
async def test_an_arrival_is_refused_as_soon_as_the_engine_is_dead(
    surface,
    started,
    test_app,
    fake_factory,
    fake_transcription,
    clock,
    helpers,
) -> None:
    """The clock does not move: no timer has run."""
    plugin, _ = started
    plugin.engine_client.die()
    if surface == "stream":
        run = helpers.stream(plugin, plugin.clock, config_request())
        await helpers.settle_until(clock, lambda: run.done)
        run.assert_status(grpc.StatusCode.UNAVAILABLE, "service_unavailable")
    else:
        status, details = await _file_call(test_app, plugin, surface, helpers)
        assert status in (503, grpc.StatusCode.UNAVAILABLE)
        assert "service_unavailable: " in details
    assert fake_transcription.calls == [] and fake_factory.leases == []
    assert plugin.fault is not None


# @spec ING-EP-120
async def test_an_engine_that_core_stopped_is_not_a_fault(
    started, clock
) -> None:
    """At a zero drain budget core stops the engine and calls no drain."""
    plugin, state = started
    state.draining = True
    plugin.engine_client.die()
    await clock.advance(1.0)
    await clock.advance(1.0)
    assert plugin.fault is None


# @spec ING-EP-120, ING-EP-093
@pytest.mark.parametrize("surface", ["route", "recognize", "stream"])
async def test_a_call_on_an_engine_that_core_stopped_ends_before_stop(
    surface, started, test_app, fake_transcription, fake_factory, clock, helpers
) -> None:
    """Zero drain budget: the HTTP server waits for its requests first.

    Core calls ``stop`` only after that wait, so the call must end without it.
    """
    plugin, state = started
    block = Block()
    if surface == "stream":
        fake_factory.script("open", block)
        run = helpers.stream(plugin, plugin.clock, config_request())
    else:
        fake_transcription.script(block)
        call = asyncio.ensure_future(
            _file_call(test_app, plugin, surface, helpers)
        )
    await helpers.settle_until(clock, block.entered.is_set)
    state.draining = True
    plugin.engine_client.die()
    for _ in range(4):
        await clock.advance(1.0)
    if surface == "stream":
        await helpers.settle_until(clock, lambda: run.done)
        run.assert_status(grpc.StatusCode.UNAVAILABLE, "service_unavailable")
    else:
        status, details = await asyncio.wait_for(call, 5.0)
        assert status in (503, grpc.StatusCode.UNAVAILABLE)
        assert "service_unavailable: the engine is dead" in details
    await helpers.settle_until(clock, lambda: not plugin.registry.records)
    assert plugin.file_gate.in_flight == 0
    assert plugin.fault is None


# @spec ING-EP-120, ING-EP-093
async def test_stop_ends_what_an_engine_that_core_stopped_left_waiting(
    started, fake_transcription, clock, helpers
) -> None:
    """Zero drain budget: no abort can end the call, so ``stop`` cancels it."""
    from support.audio import pcm16_bytes, pcm16_sine

    plugin, state = started
    block = Block()
    fake_transcription.script(block)
    call = asyncio.ensure_future(
        recognize(
            plugin.servicer, recognize_request(pcm16_bytes(pcm16_sine(0.5)))
        )
    )
    await helpers.settle_until(clock, block.entered.is_set)
    state.draining = True
    plugin.engine_client.die()
    await helpers.drive(clock, plugin.stop(state))
    context = (await asyncio.gather(call, return_exceptions=True))[0]
    assert context is not None
    assert not plugin.registry.records and plugin.ingress.count == 0
    assert plugin.file_gate.in_flight == 0
    assert plugin.fault is None


# @spec ING-EP-120, ING-FILE-053
@pytest.mark.parametrize(
    "frontend_options", [{"max_concurrent_files": 1}], indirect=True
)
async def test_a_file_that_waits_for_its_place_is_refused_at_the_death(
    started, test_app, fake_transcription, clock, helpers
) -> None:
    """The place it waits for is held by a call the dead engine left."""
    plugin, _ = started
    block = Block(delay_cancel=True)
    fake_transcription.script(block)
    first = asyncio.ensure_future(
        _file_call(test_app, plugin, "route", helpers)
    )
    await helpers.settle_until(clock, block.entered.is_set)
    second = asyncio.ensure_future(
        _file_call(test_app, plugin, "recognize", helpers)
    )
    await helpers.settle_until(clock, lambda: plugin.file_gate.waiting == 1)
    plugin.engine_client.die()
    await clock.advance(1.0)
    status, details = await asyncio.wait_for(second, 5.0)
    assert status is grpc.StatusCode.UNAVAILABLE
    assert "service_unavailable: the engine is dead" in details
    assert len(fake_transcription.calls) == 1
    await clock.advance(1.0)
    assert (await asyncio.wait_for(first, 5.0))[0] == 503
    assert plugin.file_gate.in_flight == 1, "held until the call has ended"
    block.release()
    await clock.advance(1.0)
    await helpers.settle_until(clock, lambda: not plugin.registry.records)
    assert plugin.file_gate.in_flight == 0


# @spec ING-EP-120, ING-FILE-053
@pytest.mark.parametrize(
    "frontend_options", [{"max_concurrent_files": 1}], indirect=True
)
async def test_a_place_freed_before_the_death_is_seen_starts_no_call(
    started, test_app, fake_transcription, clock, helpers
) -> None:
    """The engine dies and the first call ends before the timer asks."""
    plugin, _ = started
    block = Block()
    fake_transcription.script(block)
    first = asyncio.ensure_future(
        _file_call(test_app, plugin, "recognize", helpers)
    )
    await helpers.settle_until(clock, block.entered.is_set)
    second = asyncio.ensure_future(
        _file_call(test_app, plugin, "route", helpers)
    )
    await helpers.settle_until(clock, lambda: plugin.file_gate.waiting == 1)
    plugin.engine_client.die()
    block.release()
    await asyncio.wait_for(first, 5.0)
    status, details = await asyncio.wait_for(second, 5.0)
    assert status == 503
    assert "service_unavailable: the engine is dead" in details
    assert len(fake_transcription.calls) == 1
    assert plugin.file_gate.in_flight == 0


# @spec ING-EP-120, ING-FILE-078
@pytest.mark.parametrize(
    ("surface", "status"),
    [("route", 504), ("recognize", grpc.StatusCode.DEADLINE_EXCEEDED)],
)
async def test_an_answer_already_decided_does_not_wait_for_a_dead_engine(
    surface, status, started, test_app, fake_transcription, clock, helpers
) -> None:
    """The call times out, the engine dies, and the call resists its end."""
    plugin, _ = started
    block = Block(delay_cancel=True)
    fake_transcription.script(block)
    call = asyncio.ensure_future(_file_call(test_app, plugin, surface, helpers))
    await helpers.settle_until(clock, block.entered.is_set)
    await clock.advance(plugin.config.file_execution_timeout)
    plugin.engine_client.die()
    try:
        await clock.advance(1.0)
        assert plugin.registry.engine_watch.dead() and not call.done()
        await clock.advance(1.0)
        await clock.settle()
        assert call.done() and call.result()[0] == status
        assert plugin.file_gate.in_flight == 1, "held until the call has ended"
    finally:
        block.release()
    await clock.advance(1.0)
    await helpers.settle_until(clock, lambda: not plugin.registry.records)
    assert plugin.file_gate.in_flight == 0


# @spec ING-EP-120, ING-FILE-068
async def test_an_abort_that_the_death_leaves_waiting_holds_no_permit(
    started, fake_transcription, monkeypatch, clock, helpers
) -> None:
    from support.audio import pcm16_bytes, pcm16_sine

    plugin, _ = started
    block, aborting = Block(), asyncio.Event()
    fake_transcription.script(block)

    async def abort(request_id: str) -> None:
        aborting.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(plugin.engine_client, "abort", abort)
    call = asyncio.ensure_future(
        recognize(
            plugin.servicer, recognize_request(pcm16_bytes(pcm16_sine(0.5)))
        )
    )
    await helpers.settle_until(clock, block.entered.is_set)
    call.cancel()
    await helpers.settle_until(clock, aborting.is_set)
    plugin.engine_client.die()
    await clock.advance(1.0)
    await clock.advance(1.0)
    await helpers.settle_until(clock, lambda: not plugin.registry.records)
    assert plugin.file_gate.in_flight == 0
    await asyncio.wait({call})


# @spec ING-EP-120, ING-EP-067
async def test_a_collection_in_progress_does_not_hide_the_death(
    started, fake_factory, monkeypatch, clock
) -> None:
    plugin, _ = started
    entered, release = asyncio.Event(), asyncio.Event()

    async def drain(deadline: float) -> list[BaseException]:
        entered.set()
        await release.wait()
        return []

    with monkeypatch.context() as patch:
        patch.setattr(fake_factory, "drain", drain)
        await clock.advance(1.0)
        assert entered.is_set()
        plugin.engine_client.die()
        await clock.advance(1.0)
        assert plugin.fault is not None and not plugin.admission_open
        release.set()
        await clock.settle()


# @spec ING-EP-120, ING-FILE-077
@pytest.mark.parametrize("delay_cancel", [False, True])
@pytest.mark.parametrize("surface", ["route", "recognize"])
async def test_a_file_call_the_dead_engine_will_not_end_is_answered_503(
    surface,
    delay_cancel,
    started,
    test_app,
    fake_transcription,
    clock,
    helpers,
) -> None:
    plugin, state = started
    # Core never ends the call; with ``delay_cancel`` its cancellation is slow.
    block = Block(delay_cancel=delay_cancel)
    fake_transcription.script(block)
    call = asyncio.ensure_future(_file_call(test_app, plugin, surface, helpers))
    await helpers.settle_until(clock, block.entered.is_set)
    plugin.engine_client.die()
    await clock.advance(1.0)
    assert not call.done(), "core gets a period to deliver what it received"
    await clock.advance(1.0)
    status, details = await asyncio.wait_for(call, 5.0)
    assert status in (503, grpc.StatusCode.UNAVAILABLE)
    assert "service_unavailable: the engine is dead" in details
    if delay_cancel:
        assert plugin.ingress.count == 1, "held until the call has ended"
        block.release()
        await clock.advance(1.0)
    await helpers.settle_until(clock, lambda: not plugin.registry.records)
    assert plugin.ingress.count == 0
    assert plugin.engine_client.aborted == [], "no engine is left to abort at"
    assert state.request_shutdown.calls == 0


# @spec ING-EP-120, ING-FILE-077
async def test_an_event_pull_the_dead_engine_will_not_end_is_ended(
    started, test_app, fake_transcription, clock, helpers
) -> None:
    """Core submits an event stream's request at the first pull."""
    from support.asgi import asgi_http
    from support.fake_transcription import EventStream

    plugin, _ = started
    block = Block()
    events = EventStream(["data: never\n\n"], blocks={0: block})
    fake_transcription.script(Return(events))
    body, headers = helpers.file_request_body(stream="true")
    call = asyncio.ensure_future(
        asgi_http(
            test_app, "POST", helpers.file_route(), headers=headers, body=body
        )
    )
    await helpers.settle_until(clock, block.entered.is_set)
    plugin.engine_client.die()
    await clock.advance(1.0)
    await clock.advance(1.0)
    response = await asyncio.wait_for(call, 5.0)
    assert response.status == 200, "the headers had left"
    text = response.body.decode()
    assert "service_unavailable: the engine is dead" in text
    assert text.endswith("data: [DONE]\n\n")
    await helpers.settle_until(clock, lambda: not plugin.registry.records)


# @spec ING-EP-120
async def test_a_file_result_received_before_the_death_is_delivered(
    started, test_app, fake_transcription, clock, helpers
) -> None:
    """Core can hold the rest of a result: pulls after the death count."""
    from support.asgi import asgi_http
    from support.fake_transcription import EventStream

    plugin, _ = started
    block = Block()
    sent = ["data: one\n\n", "data: two\n\n", "data: [DONE]\n\n"]
    fake_transcription.script(Return(EventStream(sent, blocks={0: block})))
    body, headers = helpers.file_request_body(stream="true")
    call = asyncio.ensure_future(
        asgi_http(
            test_app, "POST", helpers.file_route(), headers=headers, body=body
        )
    )
    await helpers.settle_until(clock, block.entered.is_set)
    plugin.engine_client.die()
    await clock.advance(1.0)
    assert plugin.fault is not None
    block.release()
    response = await asyncio.wait_for(call, 5.0)
    assert response.body.decode() == "".join(sent)


# @spec ING-EP-120, ING-FILE-035
async def test_an_event_pull_that_raises_engine_dead_ends_with_503(
    started, test_app, fake_transcription, helpers
) -> None:
    from support.asgi import asgi_http
    from support.fake_transcription import EventStream
    from vllm.v1.engine.exceptions import EngineDeadError

    block = Block(then=Raise(EngineDeadError()))
    fake_transcription.script(
        Return(EventStream(["data: never\n\n"], blocks={0: block}))
    )
    block.release()
    body, headers = helpers.file_request_body(stream="true")
    response = await asgi_http(
        test_app, "POST", helpers.file_route(), headers=headers, body=body
    )
    text = response.body.decode()
    assert "service_unavailable: the engine is dead" in text
    assert '"code": 503' in text and text.count("[DONE]") == 1


# @spec ING-EP-120
@pytest.mark.parametrize("surface", ["route", "recognize"])
async def test_a_file_call_that_core_cancels_at_the_death_is_answered_503(
    surface, started, test_app, fake_transcription, helpers
) -> None:
    """Closing core's sockets cancels what waits on them."""
    plugin, _ = started
    block = Block(then=Raise(asyncio.CancelledError()))
    fake_transcription.script(block)
    call = asyncio.ensure_future(_file_call(test_app, plugin, surface, helpers))
    await helpers.until(block.entered.is_set)
    plugin.engine_client.die()
    block.release()
    status, details = await asyncio.wait_for(call, 5.0)
    assert status in (503, grpc.StatusCode.UNAVAILABLE)
    assert "service_unavailable: the engine is dead" in details


# @spec ING-EP-120, ING-FILE-077
async def test_cleanup_of_an_aborted_file_ends_when_the_engine_is_gone(
    started, fake_transcription, clock, helpers
) -> None:
    """The client left first, so the cleanup already retries its abort."""
    from support.audio import pcm16_bytes, pcm16_sine

    plugin, _ = started
    block = Block()
    fake_transcription.script(block)
    call = asyncio.ensure_future(
        recognize(
            plugin.servicer, recognize_request(pcm16_bytes(pcm16_sine(0.5)))
        )
    )
    await helpers.settle_until(clock, block.entered.is_set)
    call.cancel()
    await helpers.settle_until(clock, lambda: plugin.engine_client.aborted)
    assert plugin.registry.records
    plugin.engine_client.die()
    await clock.advance(1.0)
    await clock.advance(1.0)
    await helpers.settle_until(clock, lambda: not plugin.registry.records)
    assert plugin.ingress.count == 0
    await asyncio.wait({call})


# @spec ING-EP-120
@pytest.mark.parametrize("call", ["open", "feed"])
async def test_a_stream_call_the_dead_engine_will_not_end_is_unavailable(
    call, started, fake_factory, clock, helpers
) -> None:
    plugin, state = started
    block = Block()
    if call == "open":
        fake_factory.script("open", block)
        run = helpers.stream(
            plugin, plugin.clock, config_request(), helpers.audio_message()
        )
    else:
        run, lease = await helpers.stream_with_lease(
            plugin, fake_factory, clock
        )
        lease.script("feed", block)
        run.requests.push(helpers.audio_message())
    await helpers.settle_until(clock, block.entered.is_set)
    plugin.engine_client.die()
    await clock.advance(1.0)
    assert not run.done
    await clock.advance(1.0)
    await helpers.settle_until(clock, lambda: run.done)
    run.assert_status(grpc.StatusCode.UNAVAILABLE, "service_unavailable")
    assert state.request_shutdown.calls == 0


# @spec ING-EP-120
@pytest.mark.parametrize("name", ["abort", "release"])
async def test_a_stream_cleanup_call_does_not_wait_for_the_dead_engine(
    name, started, fake_factory, clock, helpers
) -> None:
    plugin, _ = started
    run, lease = await helpers.stream_with_lease(plugin, fake_factory, clock)
    block = Block()
    lease.script(name, block)
    run.requests.close()  # a client that half-closes finalizes, then releases
    if name == "abort":
        lease.script("flush", Raise(failed("engine_dead")))
    await helpers.settle_until(clock, block.entered.is_set)
    plugin.engine_client.die()
    await clock.advance(1.0)
    await clock.advance(1.0)
    await helpers.settle_until(clock, lambda: run.done)
    run.assert_status(grpc.StatusCode.UNAVAILABLE, "service_unavailable")


# @spec ING-EP-111
async def test_fault_closes_admission_before_request_shutdown_and_leaves_health(
    started, fake_factory, test_app, clock, helpers
) -> None:
    from grpc_health.v1 import health_pb2, health_pb2_grpc
    from support.grpc_harness import aio_channel
    from support.state import RecordingShutdown

    from vllm_riva_frontend.admission import OwnerKind
    from vllm_riva_frontend.grpc import RIVA_SERVICE_NAME

    plugin, state = started
    run, lease = await helpers.stream_with_lease(plugin, fake_factory, clock)

    def observe():
        admitted = plugin.ingress.try_admit(OwnerKind.stream)
        if admitted is not None:
            admitted.release()
        gate = plugin.file_gate
        return {
            "admission_open": plugin.admission_open,
            "admits_stream": admitted is not None,
            "gate_closed": gate is None or gate.closed,
            "ready": plugin.ready(state),
            "draining": getattr(state, "draining", False),
        }

    state.request_shutdown = RecordingShutdown(on_call=observe)
    fake_factory.faults.append(RuntimeError("retained cleanup fault"))
    await clock.advance(1.0)
    await helpers.settle_until(clock, lambda: state.request_shutdown.calls)
    assert state.request_shutdown.observations == [
        {
            "admission_open": False,
            "admits_stream": False,
            "gate_closed": True,
            "ready": False,
            "draining": False,
        }
    ], "admission closes before the shutdown request"
    assert getattr(state, "draining", False) is False
    async with aio_channel(plugin.config.grpc_bind) as channel:
        stub = health_pb2_grpc.HealthStub(channel)
        for service in ("", RIVA_SERVICE_NAME):
            reply = await stub.Check(
                health_pb2.HealthCheckRequest(service=service), timeout=2.0
            )
            assert reply.status == health_pb2.HealthCheckResponse.SERVING, (
                "a fault leaves health as start left it"
            )
    # The admitted stream keeps its own path.
    run.requests.close()
    await helpers.settle_until(clock, lambda: run.done)
    assert run.status is grpc.StatusCode.OK
    assert lease.names()[-3:] == ["flush", "finish", "release"]


# @spec ING-EP-101
async def test_ordinary_refusal_and_generation_failure_do_not_escalate(
    started, fake_factory, clock, helpers
) -> None:
    plugin, state = started
    fake_factory.script("open", Raise(refused("capacity")))
    refused_run = helpers.stream(
        plugin, plugin.clock, config_request(), helpers.audio_message()
    )
    await helpers.settle_until(clock, lambda: refused_run.done)
    assert refused_run.status is grpc.StatusCode.RESOURCE_EXHAUSTED
    run, lease = await helpers.stream_with_lease(plugin, fake_factory, clock)
    lease.fail_generation(failed("abnormal_end"))
    run.requests.push(helpers.audio_message())
    await helpers.settle_until(clock, lambda: run.done)
    for _ in range(3):
        await clock.advance(1.0)  # the collector runs
    collected = await fake_factory.drain(clock.monotonic())
    assert collected == [], "nothing retained"
    assert plugin.fault is None
    assert state.request_shutdown.calls == 0
    assert plugin.ready(state) is True
