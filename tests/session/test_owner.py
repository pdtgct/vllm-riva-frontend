"""The stream owner, driven directly: states, finalization and cleanup order.

``StreamOwner`` is built from the layout's constructor arguments over the
shared ``FakeSessionFactory``; the fake lease (``strict=True``) raises on
overlapping calls and on calls its state does not allow, so a wrong order
shows up as a failure of the call itself.
"""

from __future__ import annotations

import asyncio
import contextlib

import numpy as np
import pytest
from support.clock import settle
from support.fake_session import Block, Raise, Return, failed

SAMPLES = np.zeros(1600, dtype=np.float32)


async def _open(owner, locale: str = "en-US"):
    return await owner.open(locale=locale)


def _lease(fake_factory):
    assert len(fake_factory.leases) == 1
    return fake_factory.leases[0]


# @spec ING-CORE-011, ING-LIFE-063
async def test_owner_registers_then_enters_configured_when_open_returns(
    make_owner, owner_parts, fake_factory
):
    owner = make_owner()
    assert owner.state == "awaiting_configuration"
    assert len(owner_parts["registry"].records) == 1

    await _open(owner)

    assert owner.state == "configured"
    assert owner.lease_state == "open"
    assert owner.calls == []
    assert fake_factory.names("lease:0") == []


# @spec ING-EP-078, ING-CORE-014, ING-ERR-010
async def test_a_factory_whose_open_requires_a_cadence_ends_the_stream_internal(
    make_owner,
):
    # A model plugin release whose ``open`` still requires a cadence: the
    # locale-only call raises TypeError, and the stream ends ``internal``.
    from vllm_riva_frontend.errors import FrontendError

    async def legacy_open(*, cadence: str, locale: str):
        raise AssertionError("never reached")

    owner = make_owner(lease_opener=legacy_open)
    with pytest.raises(FrontendError) as ended:
        await _open(owner)
    assert ended.value.code == "internal"
    assert owner.cause is not None and owner.cause.code == "internal"


# @spec ING-ERR-010, ING-LIFE-056
async def test_a_lease_call_that_raises_as_it_is_called_fails_the_call(
    make_owner, fake_factory, monkeypatch
):
    # A raise while the call's arguments bind, before any coroutine
    # exists, is the call's failure: ``internal``, then abort and release.
    from vllm_riva_frontend.errors import FrontendError

    owner = make_owner()
    await _open(owner)
    lease = _lease(fake_factory)

    def feed(*args, **kwargs):
        raise TypeError("feed() got an unexpected keyword argument")

    monkeypatch.setattr(lease, "feed", feed)
    with pytest.raises(FrontendError) as info:
        await owner.feed(SAMPLES)

    assert info.value.code == "internal"
    assert owner.cause is not None and owner.cause.code == "internal"
    assert lease.names()[-2:] == ["abort", "release"]
    assert owner.lease_state == "released"


# @spec ING-LIFE-036
async def test_a_call_cancelled_before_its_first_step_never_calls_the_factory(
    make_owner,
):
    import warnings

    entered: list[str] = []

    async def opener(*, locale: str):
        entered.append(locale)
        raise AssertionError("never reached")

    owner = make_owner(lease_opener=opener)
    opening = asyncio.create_task(_open(owner))
    await asyncio.sleep(0)
    call = owner._call
    assert call is not None and not call.done()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        call.cancel()
        with contextlib.suppress(BaseException):
            await opening
        await settle()

    assert entered == []
    assert owner._call is None


# @spec ING-LIFE-017, ING-LIFE-025, ING-LIFE-063
async def test_finalize_flushes_finishes_releases_and_returns_flush_report(
    make_owner, owner_parts, fake_factory
):
    owner = make_owner()
    await _open(owner)
    lease = _lease(fake_factory)
    lease.script("feed", Return(["partial"]))
    await owner.feed(SAMPLES)
    lease.script("flush", Return("the final transcript"))

    report = await owner.finalize()

    assert report.text == "the final transcript"
    assert report.reason == "terminal"
    assert lease.names() == ["feed", "flush", "finish", "release"]
    assert owner.calls == lease.names()
    assert lease.names().count("finish") == 1
    assert owner.lease_state == "released"
    assert owner.state == "terminal"
    assert owner.cause is None
    assert len(owner_parts["registry"].records) == 0


# @spec ING-LIFE-003, ING-LIFE-017
async def test_zero_audio_finalization_still_flushes(make_owner, fake_factory):
    owner = make_owner()
    await _open(owner)
    lease = _lease(fake_factory)
    lease.script("flush", Return(""))

    assert (await owner.finalize()).text == ""
    names = [n for n in lease.names() if n != "feed"]
    assert names == ["flush", "finish", "release"]
    assert sum(lease.accepted) == 0


# @spec ING-LIFE-017, ING-LIFE-026
@pytest.mark.parametrize("returned", [None, b"bytes", ["list"], 7])
async def test_a_non_string_flush_result_is_a_failed_flush(
    make_owner, fake_factory, returned
):
    from vllm_riva_frontend.errors import FrontendError

    owner = make_owner()
    await _open(owner)
    lease = _lease(fake_factory)
    lease.script("flush", Return(returned))

    with pytest.raises(FrontendError) as info:
        await owner.finalize()

    # The call returned, so the lease is flushed: it accepts neither
    # ``finish`` (the flush failed) nor ``abort`` (ING-LIFE-027), and the
    # strict fake would raise on either. Cleanup is ``release`` only.
    assert info.value.code == "internal"
    assert lease.names() == ["flush", "release"]
    assert owner.cause is not None and owner.cause.code == "internal"
    assert owner.lease_state == "released"


# @spec ING-LIFE-026, ING-LIFE-056
async def test_a_failed_flush_takes_abort_then_release_and_never_finish(
    make_owner, fake_factory
):
    from vllm_riva_frontend.errors import FrontendError

    owner = make_owner()
    await _open(owner)
    lease = _lease(fake_factory)
    lease.script("flush", Raise(failed("abnormal_end")))

    with pytest.raises(FrontendError):
        await owner.finalize()

    assert lease.names() == ["flush", "abort", "release"]
    assert owner.cause.code == "internal"
    assert owner.lease_state == "released"


# @spec ING-LIFE-027, ING-LIFE-020
async def test_finish_failure_after_flush_goes_to_release_only(
    make_owner, fake_factory
):
    from vllm_riva_frontend.errors import FrontendError

    owner = make_owner()
    await _open(owner)
    lease = _lease(fake_factory)
    lease.script("finish", Raise(failed("abnormal_end")))

    with pytest.raises(FrontendError) as info:
        await owner.finalize()

    assert lease.names() == ["flush", "finish", "release"]
    assert "abort" not in lease.names()
    assert info.value.code == "internal"


# @spec ING-LIFE-027
async def test_cancelled_finish_after_flush_goes_to_release_only(
    make_owner, fake_factory
):
    owner = make_owner()
    await _open(owner)
    lease = _lease(fake_factory)
    block = Block()
    lease.script("finish", block)

    task = asyncio.create_task(owner.finalize())
    await block.entered.wait()
    task.cancel()
    with contextlib.suppress(BaseException):
        await task

    assert lease.names() == ["flush", "finish", "release"]
    assert "abort" not in lease.names()


# @spec ING-LIFE-020
async def test_release_failure_on_the_normal_path_is_no_final(
    make_owner, fake_factory
):
    from vllm_riva_frontend.errors import FrontendError

    owner = make_owner()
    await _open(owner)
    lease = _lease(fake_factory)
    lease.script("release", Raise(failed("state")))

    with pytest.raises(FrontendError) as info:
        await owner.finalize()

    assert info.value.code == "internal"
    assert owner.lease_state != "released"


# @spec ING-LIFE-026, ING-LIFE-056
async def test_an_abnormal_cause_from_open_takes_abort_then_release(
    make_owner, fake_factory, cause
):
    owner = make_owner()
    await _open(owner)
    lease = _lease(fake_factory)
    await owner.feed(SAMPLES)

    await owner.fail(cause("idle_timeout", "idle"))
    await owner.fail(cause("internal", "engine"))

    assert lease.names() == ["feed", "abort", "release"]
    assert owner.cause.code == "idle_timeout"
    assert owner.state == "terminal"


# @spec ING-LIFE-026, ING-LIFE-027
async def test_an_abnormal_cause_after_flush_takes_release_only(
    make_owner, fake_factory, cause
):
    owner = make_owner()
    await _open(owner)
    lease = _lease(fake_factory)
    block = Block()
    lease.script("finish", block)
    task = asyncio.create_task(owner.finalize())
    await block.entered.wait()

    await owner.fail(cause("internal", "transport"))
    with contextlib.suppress(BaseException):
        await task

    assert "abort" not in lease.names()
    assert lease.names()[-1] == "release"


# @spec ING-LIFE-035, ING-LIFE-063
async def test_an_abnormal_cause_cancels_and_settles_the_call_before_cleanup(
    make_owner, fake_factory, cause
):
    owner = make_owner()
    await _open(owner)
    lease = _lease(fake_factory)
    block = Block()
    lease.script("feed", block)
    feed = asyncio.create_task(owner.feed(SAMPLES))
    await block.entered.wait()

    await owner.fail(cause("idle_timeout", "idle"))
    with contextlib.suppress(BaseException):
        await feed

    # The strict fake raises on overlap, so a released lease proves the
    # abort started only after the cancelled feed settled.
    assert lease.names() == ["feed", "abort", "release"]
    assert lease.state == "released"
    assert feed.done()


# @spec ING-LIFE-036
async def test_a_cause_while_open_is_pending_cancels_open_and_calls_nothing(
    make_owner, fake_factory, cause
):
    from vllm_riva_frontend.errors import FrontendError

    owner = make_owner()
    block = Block()
    fake_factory.script("open", block)
    opening = asyncio.create_task(_open(owner))
    await block.entered.wait()

    await owner.fail(cause("configuration_timeout", "preconfiguration"))
    with contextlib.suppress(BaseException):
        await opening
    block.release()
    await asyncio.sleep(0)

    # The interrupted ``open`` raises the selected cause in its caller.
    assert isinstance(opening.exception(), FrontendError)
    assert opening.exception().code == "configuration_timeout"
    assert [
        c for c in fake_factory.calls if c.target.startswith("lease:")
    ] == []
    assert fake_factory.leases == []
    assert owner.cause.code == "configuration_timeout"


# @spec ING-LIFE-028
async def test_a_failure_after_finish_settles_does_not_turn_into_abort(
    make_owner, fake_factory, cause
):
    from vllm_riva_frontend.errors import FrontendError

    owner = make_owner()
    await _open(owner)
    lease = _lease(fake_factory)
    block = Block()
    lease.script("release", block)
    finalizing = asyncio.create_task(owner.finalize())
    await block.entered.wait()

    # ``fail`` returns after cleanup, and the cleanup here is the running
    # ``release``: it neither cancels that call nor returns before it ends.
    failing = asyncio.create_task(owner.fail(cause("internal", "transport")))
    try:
        await settle()
        assert not failing.done(), "fail returned before release ended"
        assert not finalizing.done()
    finally:
        block.release()
    done, _ = await asyncio.wait({failing, finalizing}, timeout=2)
    assert done == {failing, finalizing}, "fail or finalize did not return"

    assert failing.exception() is None
    assert lease.names() == ["flush", "finish", "release"]
    assert lease.state == "released"
    assert fake_factory.handed_over == []
    assert owner.lease_state == "released"
    # The cause is recorded and suppresses the final: ``finalize`` raises it
    # instead of returning the transcript.
    assert owner.cause is not None and owner.cause.code == "internal"
    assert isinstance(finalizing.exception(), FrontendError)
    assert finalizing.exception().code == "internal"


# ------------------------------------- bounded cancellation settlement
#
# A call that delays its cancellation (``Block(delay_cancel=True)``) must not
# hold the stream's answer past the cleanup bound (``session_cleanup_timeout``
# 30 s, fixed when cleanup begins; the time remaining to ``D`` instead when
# cleanup begins during a drain's graceful work, ING-LIFE-059). Past it the
# owner answers with the selected cause; the record's continuation keeps the
# record, waits for the call before any other lease call and runs the rest of
# the cleanup.

CLEANUP_BUDGET = 30.0


async def _stubborn_feed(make_owner, fake_factory, cause):
    """An owner whose ``feed`` delays its cancellation, then ``fail``."""
    owner = make_owner()
    await _open(owner)
    lease = _lease(fake_factory)
    block = Block(delay_cancel=True)
    lease.script("feed", block)
    feed = asyncio.create_task(owner.feed(SAMPLES))
    await block.entered.wait()
    failing = asyncio.create_task(owner.fail(cause("idle_timeout", "idle")))
    return owner, lease, block, feed, failing


async def _finish(block, *tasks) -> None:
    """Let a stubborn call settle and the test's tasks end."""
    block.release()
    await settle()
    for task in tasks:
        with contextlib.suppress(BaseException):
            await asyncio.wait_for(task, 2)


# @spec ING-LIFE-035, ING-LIFE-059, ING-LIFE-062
async def test_a_call_delaying_cancellation_is_answered_at_the_cleanup_bound(
    make_owner, fake_factory, cause, clock
):
    from vllm_riva_frontend.errors import FrontendError

    owner, _, block, feed, failing = await _stubborn_feed(
        make_owner, fake_factory, cause
    )
    try:
        await clock.advance(CLEANUP_BUDGET - 0.1)
        assert block.cancellations >= 1, "the owner never cancelled the call"
        assert not failing.done() and not feed.done()

        await clock.advance(0.2)
        assert failing.done(), "fail waited past the cleanup bound"
        assert failing.exception() is None
        # The interrupted ``feed`` raises the one selected cause.
        assert feed.done()
        assert isinstance(feed.exception(), FrontendError)
        assert feed.exception().code == "idle_timeout"
        assert owner.state == "terminal"
        assert owner.cause.code == "idle_timeout"
    finally:
        await _finish(block, feed, failing)


# @spec ING-LIFE-035
async def test_no_lease_call_starts_while_a_cancelled_call_is_unsettled(
    make_owner, fake_factory, cause, clock
):
    owner, lease, block, feed, failing = await _stubborn_feed(
        make_owner, fake_factory, cause
    )
    try:
        await clock.advance(CLEANUP_BUDGET + 0.1)
        assert failing.done()
        assert lease.names() == ["feed"], "abort overlapped the feed"
        assert lease.running == "feed"
    finally:
        await _finish(block, feed, failing)

    # Settled late, the feed is followed by the rest of the cleanup, in
    # order; the strict fake raises on any overlap.
    assert lease.names() == ["feed", "abort", "release"]
    assert owner.cleanup_errors == []
    assert lease.state == "released"


# @spec ING-LIFE-060, ING-LIFE-035
async def test_an_expired_abort_delaying_its_cancellation_defers_release(
    make_owner, owner_parts, fake_factory, clock
):
    owner = make_owner()
    await _open(owner)
    lease = _lease(fake_factory)
    lease.script("feed", Raise(failed("expired")))
    abort = Block(delay_cancel=True)
    lease.script("abort", abort)
    feed = asyncio.create_task(owner.feed(SAMPLES))
    await abort.entered.wait()
    try:
        await clock.advance(CLEANUP_BUDGET + 0.1)
        assert feed.done(), "the stream was not answered at the bound"
        assert abort.cancellations >= 1
        assert lease.names() == ["feed", "abort"], "release overlapped abort"
        assert len(owner_parts["registry"].records) == 1
    finally:
        await _finish(abort, feed)

    assert lease.names() == ["feed", "abort", "release"]
    assert owner.cleanup_errors == []
    assert len(owner_parts["registry"].records) == 0


# @spec ING-LIFE-035, ING-LIFE-063, ING-EP-106
async def test_the_record_stays_under_its_continuation_until_cleanup_ends(
    make_owner, owner_parts, fake_factory, cause, clock
):
    registry = owner_parts["registry"]
    owner, lease, block, feed, failing = await _stubborn_feed(
        make_owner, fake_factory, cause
    )
    (record,) = registry.records.values()
    try:
        await clock.advance(CLEANUP_BUDGET + 0.1)
        assert failing.done()
        assert list(registry.records.values()) == [record]
        assert record.continuation is not None
        assert not record.continuation.done()
        assert not registry.settled()
        assert record.continuation in registry.pending()
    finally:
        await _finish(block, feed, failing)

    assert record.continuation.done()
    assert len(registry.records) == 0
    assert lease.names()[-1] == "release"


# @spec ING-LIFE-064, ING-EP-079, ING-CORE-032, ING-LIFE-035
async def test_a_torn_down_plugin_still_cleans_up_by_lease_state(
    make_owner, owner_parts, fake_factory, cause, clock
):
    registry = owner_parts["registry"]
    owner, lease, block, feed, failing = await _stubborn_feed(
        make_owner, fake_factory, cause
    )
    (record,) = registry.records.values()
    try:
        await clock.advance(CLEANUP_BUDGET + 0.1)
        continuation = record.continuation
        assert continuation is not None and not continuation.done()

        # The plugin is torn down (``stop``) while the continuation waits for
        # the unsettled call; ``stop`` awaits continuations, it does not
        # replace their cleanup with the lease's ``teardown()``.
        registry.torn_down = True
        await settle()
        assert not continuation.done()
        assert lease.names() == ["feed"]
    finally:
        await _finish(block, feed, failing)

    # The late settlement is followed by the cleanup the lease state allows.
    assert continuation.done() and not continuation.cancelled()
    assert lease.names() == ["feed", "abort", "release"]
    assert "teardown" not in lease.names()
    assert lease.teardown_calls == 0
    assert len(registry.records) == 0


# @spec ING-LIFE-059, ING-LIFE-062, ING-LIFE-035, ING-LIFE-053
async def test_settling_a_call_cancelled_at_d_takes_the_cleanup_timeout(
    make_owner, fake_factory, clock
):
    from vllm_riva_frontend.errors import FrontendError
    from vllm_riva_frontend.lifecycle import ShutdownTrigger

    owner = make_owner()
    await _open(owner)
    lease = _lease(fake_factory)
    block = Block(delay_cancel=True)
    lease.script("feed", block)
    feed = asyncio.create_task(owner.feed(SAMPLES))
    await block.entered.wait()
    owner.observe_shutdown(ShutdownTrigger(clock.monotonic() + 3))
    try:
        await clock.advance(2.9)
        assert not feed.done()
        # At ``D`` the feed is cancelled. Its settlement is terminal cleanup
        # that begins after ``D``: it runs under ``session_cleanup_timeout``
        # from that start, not clipped to the time remaining to ``D`` (none).
        await clock.advance(0.2)
        assert block.cancellations >= 1, "D did not cancel the feed"
        assert not feed.done(), "the settlement was clipped to D"
        await clock.advance(CLEANUP_BUDGET - 0.4)
        assert not feed.done(), "the cleanup bound ended early"

        await clock.advance(0.4)
        assert feed.done(), "the cleanup bound did not end the wait"
        assert isinstance(feed.exception(), FrontendError)
        assert feed.exception().code == "service_unavailable"
        assert lease.names() == ["feed"]
    finally:
        await _finish(block, feed)
